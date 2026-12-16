import os
import shutil
import kagglehub

from config import DATASET_RAW_DIR, KAGGLE_DATASET

# Download dataset
path = kagglehub.dataset_download(KAGGLE_DATASET)
print("Downloaded at:", path)

if not DATASET_RAW_DIR.exists():
    shutil.copytree(path, DATASET_RAW_DIR)
    print(f"Dataset copied to {DATASET_RAW_DIR}")
else:
    print(f"{DATASET_RAW_DIR} already exists")
