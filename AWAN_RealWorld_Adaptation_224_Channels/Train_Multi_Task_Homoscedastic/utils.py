from __future__ import division

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import numpy as np
import os
import hdf5storage

class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def initialize_logger(file_dir):
    logger = logging.getLogger()
    fhandler = logging.FileHandler(filename=file_dir, mode='a')
    formatter = logging.Formatter('%(asctime)s - %(message)s',"%Y-%m-%d %H:%M:%S")
    fhandler.setFormatter(formatter)
    logger.addHandler(fhandler)
    logger.setLevel(logging.INFO)
    return logger


def save_checkpoint(model_path, epoch, iteration, model, optimizer):
    state = {
            'epoch': epoch,
            'iter': iteration,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            }
    
    torch.save(state, os.path.join(model_path, 'net_%depoch.pth' % epoch))


def save_matv73(mat_name, var_name, var):
    hdf5storage.savemat(mat_name, {var_name: var}, format='7.3', store_python_metadata=True)


def record_loss(loss_csv,epoch, iteration, epoch_time, lr, train_loss, train_mrae, train_rmse, train_sam, train_rgb, val_loss, val_mrae, val_rmse, val_sam, val_rgb):
    """ Record many results."""
    loss_csv.write('{},{},{},{},{},{},{},{},{},{},{},{},{}\n'.format(epoch, iteration, epoch_time, lr, train_loss, train_mrae, train_rmse, train_sam, train_rgb, val_loss, val_mrae, val_rmse, val_sam, val_rgb))
    loss_csv.flush()    
    loss_csv.close

# Had to change from separate loss functions, one for val and other for train, due to train`s one taking into account the reconstruction of RGB image using CIE 1964 as SRF (Spectral Response Function). So changed it to take into account MRAE (Mean Relative Absolute Error), RMSE (Root Mean Squared Error) and SAM (Spectral Angle Mapper)
"""
class Loss_train(nn.Module):
    def __init__(self):
        super(Loss_train, self).__init__()

    def forward(self, outputs, label):
        error = torch.abs(outputs - label) / label
        # error = torch.abs(outputs - label)
        rrmse = torch.mean(error.view(-1))
        return rrmse

class Loss_valid(nn.Module):
    def __init__(self):
        super(Loss_valid, self).__init__()

    def forward(self, outputs, label):
        error = torch.abs(outputs - label) / label
        # error = torch.abs(outputs - label)
        rrmse = torch.mean(error.view(-1))
        return rrmse


class LossTrainCSS(nn.Module):
    def __init__(self):
        super(LossTrainCSS, self).__init__()
        self.model_hs2rgb = nn.Conv2d(31, 3, 1, bias=False)
        filtersPath = './cie_1964_w_gain.npz'
        cie_matrix = np.load(filtersPath)['filters']
        cie_matrix = torch.from_numpy(np.transpose(cie_matrix, [1, 0])).unsqueeze(-1).unsqueeze(-1).float()
        self.model_hs2rgb.weight.data = cie_matrix

    def forward(self, outputs, label, rgb_label):
        rrmse = self.mrae_loss(outputs, label)
        # hs2rgb
        with torch.no_grad():
            rgb_tensor = self.model_hs2rgb(outputs)
            rgb_tensor = rgb_tensor / 255
            rgb_tensor = torch.clamp(rgb_tensor, 0, 1) * 255
            # rgb_tensor = torch.tensor(rgb_tensor, dtype=torch.uint8)
            rgb_tensor = torch.tensor(rgb_tensor).byte().float()
            rgb_tensor = rgb_tensor / 255
        rrmse_rgb = self.rgb_mrae_loss(rgb_tensor, rgb_label)
        return rrmse, rrmse_rgb

    def mrae_loss(self, outputs, label):
        error = torch.abs(outputs - label) / label
        mrae = torch.mean(error.view(-1))
        return mrae

    def rgb_mrae_loss(self, outputs, label):
        error = torch.abs(outputs - label)
        mrae = torch.mean(error.view(-1))
        return mrae
"""    

class HyperSpectral_to_RGB(nn.Module):
    def __init__(self, n_bands=224):
        super().__init__()
        self.conv = nn.Conv2d(n_bands, 3, kernel_size=1, bias=False)

    def forward(self, x):
        return self.conv(x)

class SpectralLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, gt):
        loss_mrae = self.mrae(pred, gt)
        loss_rmse = self.rmse(pred, gt)
        loss_sam  = self.sam(pred, gt)
        return loss_mrae, loss_rmse, loss_sam

    # MRAE: mean(|p - g| / g)
    def mrae(self, pred, gt):
        eps = 1e-6
        relative_error = torch.abs(pred - gt) / (gt + eps)
        return torch.mean(relative_error)

    # RMSE
    def rmse(self, pred, gt):
        return torch.sqrt(torch.mean((pred - gt) ** 2))

    # SAM: spectral angle mapper
    def sam(self, pred, gt):
        eps = 1e-6
        B, C, H, W = pred.shape

        p = pred.reshape(B, C, -1)       # (B, 224, H, W)
        g = gt.reshape(B, C, -1)         # (B, 224, H, W)

        dot = torch.sum(p * g, dim=1)    # (B, H, W)
        p_norm = torch.linalg.norm(p, dim=1) + eps
        g_norm = torch.linalg.norm(g, dim=1) + eps

        cos_sim = dot / (p_norm * g_norm + eps)
        cos_sim = torch.clamp(cos_sim, -1 + eps, 1 - eps)

        sam_map = torch.acos(cos_sim)    # radians
        return torch.mean(sam_map)
    


# To learn the best coeficients for each loss, it penalizes the ones with high variance and favours the ones with low variance
# Uses formula e^-variance * loss + variance . It is equivalent to the original paper's and theoretical (1 / (2 * std^2)) * loss + log std^2, as the paper says to avoid division by 0 it has to substitute log std^2 for variance, then it becomes (1/2) * e^-variance + (1/2) * variance, but here i just multiplied by 2.   
class HomoscedasticMultiTaskLoss(nn.Module):
    def __init__(self, num_tasks):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, losses):
        total_loss = 0
        for i, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])
            total_loss += precision * loss + self.log_vars[i]
        return total_loss


