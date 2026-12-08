import os
import h5py
import numpy as np
from PIL import Image
import tifffile as tiff

"""For both rgb and hsi images had to normalize to interval between 0 and 1. RGB is a common practice, but HSI is an accepted one, due to spectralwaste ones being intensity instead of object reflectance, which would already be between 0-1. The divisors for normalization are the max values for int8 and int16"""

BASE_PATH = "spectralwaste_segmentation/spectralwaste_segmentation"
#BASE_PATH = "/mnt/d/spectralwaste_segmentation_unlabeled"

HSI_ROOT = os.path.join(BASE_PATH, "hyper")
RGB_ROOT = os.path.join(BASE_PATH, "rgb")

OUTPUT_ROOT = "./DatasetCube_Unlabeled"

# SPLITS = ["train", "val", "test"]
SPLITS = ["unlabeled"]

def load_rgb(path):
    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0 # Normalizing with max value int8 to interval 0-1

    # return C x H x W shape (3, H, W)
    return np.transpose(arr, (2, 0, 1))


def load_hsi(path):
    cube = tiff.imread(path).astype(np.float32) / 65535.0 # Normalizing with max value int16 to interval 0-1

    # Case A: (H, W, Bands)
    if cube.ndim == 3 and cube.shape[2] == 224:
        cube = np.transpose(cube, (2, 0, 1))  # -> (Bands, H, W)

    # Case B: (H, Bands, W)
    elif cube.ndim == 3 and cube.shape[1] == 224:
        cube = np.transpose(cube, (1, 0, 2))  # -> (Bands, H, W)

    # Case C: (Bands, H, W) 
    elif cube.ndim == 3 and cube.shape[0] == 224:
        pass

    else:
        raise ValueError(f"Unexpected HSI cube shape: {cube.shape}")

    if cube.shape[0] != 224:
        raise ValueError(f"HSI does not have 224 bands after normalization: {cube.shape}")

    return cube


def create_mat(hsi_path, rgb_path, out_path):
    cube = load_hsi(hsi_path)
    rgb  = load_rgb(rgb_path)

    if rgb.shape[1] != cube.shape[1] or rgb.shape[2] != cube.shape[2]:
        raise ValueError(f"RGB and HSI spatial shapes differ:\nRGB {rgb.shape}, HSI {cube.shape}")

    with h5py.File(out_path, 'w') as f:
        f.create_dataset("cube", data=cube)    # (224, H, W)
        f.create_dataset("rgb", data=rgb)      # (3, H, W)

    print(f"[OK] saved: {out_path}")


def process_split(split_name):
    hsi_folder = os.path.join(HSI_ROOT, split_name)
    rgb_folder = os.path.join(RGB_ROOT, split_name)
    output_folder = os.path.join(OUTPUT_ROOT, split_name)

    if not os.path.isdir(hsi_folder):
        print(f"[SKIP] No HSI folder for '{split_name}'.")
        return

    os.makedirs(output_folder, exist_ok=True)

    hsi_files = sorted([f for f in os.listdir(hsi_folder) if f.endswith(".tiff")])

    for filename in hsi_files:
        name = os.path.splitext(filename)[0]

        hsi_file = os.path.join(hsi_folder, filename)

        rgb_path = None
        for ext in [".png"]:
            candidate = os.path.join(rgb_folder, name + ext)
            if os.path.exists(candidate):
                rgb_path = candidate
                break

        if rgb_path is None:
            print(f"[WARN] No RGB for {name}")
            continue

        out_file = os.path.join(output_folder, name + ".mat")
        create_mat(hsi_file, rgb_path, out_file)



if __name__ == '__main__':
    print("Converting dataset...\n")

    for split in SPLITS:
        print(f"\n=== Processing split: {split} ===")
        process_split(split)

    print("\nDONE.")
