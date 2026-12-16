from config import find_dataset_dir


def main():
    try:
        data_dir = find_dataset_dir()
    except FileNotFoundError as exc:
        print(f"❌ {exc}")
        return

    print(f"\n🔍 Looking inside: {data_dir}")
    for folder_path in sorted(data_dir.iterdir()):
        if folder_path.is_dir():
            file_count = sum(1 for item in folder_path.iterdir() if item.is_file())
            print(f"📁 Found folder '{folder_path.name}' with {file_count} images.")


if __name__ == "__main__":
    main()
