import os
import shutil
import random

# SOURCE_DIR = "./DatasetCube/train"     
SOURCE_DIR = "/mnt/d/DatasetCube_Unlabeled_split/train"
TARGET_BASE = "/mnt/d/DatasetCube_Unlabeled_split_4/"        

NUM_SPLITS = 4                   
SPLIT_NAMES = [f"Train{i+1}" for i in range(NUM_SPLITS)]

def main():
    files = [f for f in os.listdir(SOURCE_DIR) if f.endswith(".mat")]
    if not files:
        print("No .mat files found in SOURCE_DIR.")
        return

    print(f"Found {len(files)} .mat files.")

    random.shuffle(files)

    split_size = len(files) // NUM_SPLITS

    for name in SPLIT_NAMES:
        os.makedirs(os.path.join(TARGET_BASE, name), exist_ok=True)

    idx = 0
    for i, name in enumerate(SPLIT_NAMES):
        start = i * split_size
        end = (i+1) * split_size if i < NUM_SPLITS - 1 else len(files)

        subset = files[start:end]

        print(f"{name}: {len(subset)} files")

        out_dir = os.path.join(TARGET_BASE, name)
        for fname in subset:
            shutil.move(
                os.path.join(SOURCE_DIR, fname),
                os.path.join(out_dir, fname)
            )

    print("Done splitting dataset into Train1–Train4.")

if __name__ == "__main__":
    main()
