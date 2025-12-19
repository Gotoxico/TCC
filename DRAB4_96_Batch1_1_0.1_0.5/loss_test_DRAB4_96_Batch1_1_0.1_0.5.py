import os
import numpy as np
import torch
import csv
import h5py

def mrae(pred, gt, eps=1e-6):
    return torch.mean(torch.abs(pred - gt) / (gt + eps))

def rmse(pred, gt):
    return torch.sqrt(torch.mean((pred - gt) ** 2))

def sam(pred, gt, eps=1e-6):
    """
    pred, gt: (C, H, W)
    """
    C, H, W = pred.shape

    p = pred.reshape(C, -1)
    g = gt.reshape(C, -1)

    dot = torch.sum(p * g, dim=0)
    p_norm = torch.linalg.norm(p, dim=0) + eps
    g_norm = torch.linalg.norm(g, dim=0) + eps

    cos_sim = dot / (p_norm * g_norm + eps)
    cos_sim = torch.clamp(cos_sim, -1 + eps, 1 - eps)

    return torch.mean(torch.acos(cos_sim))


def load_cube(mat_path, key='cube'):
    with h5py.File(mat_path, 'r') as f:
        cube = np.array(f[key])  

    return torch.from_numpy(cube).float()


def evaluate_folders(recon_dir, gt_dir, output_csv):
    recon_files = sorted([f for f in os.listdir(recon_dir) if f.endswith('.mat')])

    mrae_list = []
    rmse_list = []
    sam_list = []

    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'MRAE', 'RMSE', 'SAM(rad)', 'SAM(deg)'])

        for fname in recon_files:
            recon_path = os.path.join(recon_dir, fname)
            gt_path = os.path.join(gt_dir, fname)

            if not os.path.exists(gt_path):
                print(f'[WARNING] Missing GT for {fname}')
                continue

            recon = load_cube(recon_path)
            gt = load_cube(gt_path)

            assert recon.shape == gt.shape, f'Shape mismatch: {fname}'

            mrae_val = mrae(recon, gt).item()
            rmse_val = rmse(recon, gt).item()
            sam_val = sam(recon, gt).item()

            mrae_list.append(mrae_val)
            rmse_list.append(rmse_val)
            sam_list.append(sam_val)

            writer.writerow([
                fname,
                mrae_val,
                rmse_val,
                sam_val,
                np.degrees(sam_val)
            ])

            print(f'{fname}: MRAE={mrae_val:.4f}, RMSE={rmse_val:.4f}, SAM={sam_val:.4f} rad')

        # === médias ===
        mean_mrae = np.mean(mrae_list)
        mean_rmse = np.mean(rmse_list)
        mean_sam = np.mean(sam_list)

        writer.writerow([])
        writer.writerow([
            'MEAN',
            mean_mrae,
            mean_rmse,
            mean_sam,
            np.degrees(mean_sam)
        ])

        print('\n=== Final Means ===')
        print(f'MRAE: {mean_mrae:.6f}')
        print(f'RMSE: {mean_rmse:.6f}')
        print(f'SAM : {mean_sam:.6f} rad ({np.degrees(mean_sam):.2f} deg)')



if __name__ == '__main__':
    recon_dir = 'AWAN_RealWorld_Adaptation_224_Channels/test/DRAB4_96_Batch1_1_0.1_0.5/Results_DRAB4_96_Batch1_1_0.1_0.5/'
    gt_dir = './DatasetCube/test/'
    output_csv = 'AWAN_RealWorld_Adaptation_224_Channels/test/DRAB4_96_Batch1_1_0.1_0.5/loss_test_DRAB4_96_Batch1_1_0.1_0.5.csv'

    evaluate_folders(recon_dir, gt_dir, output_csv)

