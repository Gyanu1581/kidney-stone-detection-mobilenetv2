from pathlib import Path
import shutil
import kagglehub

from config import DATASET_RAW_DIR, KAGGLE_DATASET


def reset_dataset():
    # 1. Delete the existing dataset_raw folder
    if DATASET_RAW_DIR.exists():
        print(f"🗑️  Deleting existing '{DATASET_RAW_DIR}' folder...")
        shutil.rmtree(DATASET_RAW_DIR)
        print("✅  Deletion complete.")

    # 2. Download a fresh copy from Kaggle
    print("\n⏳ Downloading fresh dataset from Kaggle...")
    cache_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    print(f"✅  Download complete. Cached at: {cache_path}")

    # 3. Locate the "Original" folder inside the downloaded cache
    # Handling potential naming variations from the Kaggle uploader
    clean_source = None
    for folder_name in ("Original_Dataset", "Original Dataset"):
        candidate = cache_path / folder_name
        if candidate.is_dir():
            clean_source = candidate
            break

    if clean_source is None:
        print("⚠️ Could not find the specific 'Original' folder. Copying the entire root.")
        shutil.copytree(cache_path, DATASET_RAW_DIR)
    else:
        dest_dir = DATASET_RAW_DIR / "Original_Dataset"
        print(f"\n📦 Extracting clean images to '{dest_dir}'...")
        shutil.copytree(clean_source, dest_dir)

    folders = [p.name for p in DATASET_RAW_DIR.iterdir()]
    print(f"✅  Data reset complete! '{DATASET_RAW_DIR}' now contains: {folders}")


if __name__ == "__main__":
    reset_dataset()
