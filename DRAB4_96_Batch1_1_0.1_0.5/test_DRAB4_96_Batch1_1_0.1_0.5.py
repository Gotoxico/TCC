import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(ROOT_DIR)

import glob
import torch
import h5py
import numpy as np
from utils.AWAN import AWAN



os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

model_path = "./RealWorldResults_DRAB4_96_Batch1_1_0.1_0.5/net_93epoch_best.pth"
input_dir = "./DatasetCube/test/"
output_dir = "AWAN_RealWorld_Adaptation_224_Channels/test/Results_DRAB4_96_Batch1_1_0.1_0.5/"
rgb_key = "rgb"
output_key = "cube"

os.makedirs(output_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------- MODEL --------------------
model = AWAN(3, 224, 96, 4)

checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint["state_dict"])
model = model.to(device)
model.eval()

print("Model loaded successfully")

mat_files = sorted(glob.glob(os.path.join(input_dir, "*.mat")))

with torch.no_grad():
    for mat_path in mat_files:
        name = os.path.basename(mat_path)

        # Load RGB
        with h5py.File(mat_path, "r") as f:
            rgb = np.array(f[rgb_key]).astype(np.float32)  # (3, H, W)

        # To tensor
        rgb = torch.from_numpy(rgb).unsqueeze(0).to(device)  # (1, 3, H, W)

        # Forward
        output = model(rgb)  # (1, 224, H, W)
        output = output.squeeze(0).cpu().numpy()

        # Save result
        save_path = os.path.join(output_dir, name)
        with h5py.File(save_path, "w") as f:
            f.create_dataset(output_key, data=output, dtype="float32")

        print(f"[OK] Processed {name}")

print("Inference completed.")
