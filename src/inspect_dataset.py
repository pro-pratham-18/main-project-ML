import os
from pathlib import Path

dataset_path = Path("dataset")

image_extensions = [".jpg", ".jpeg", ".png"]

print("Checking Alzheimer's MRI Dataset...\n")

if not dataset_path.exists():
    print("Dataset folder not found!")
    exit()

for folder in sorted(dataset_path.rglob("*")):

    if folder.is_dir():

        images = [
            file for file in folder.iterdir()
            if file.is_file() and file.suffix.lower() in image_extensions
        ]

        if images:
            print(f"{folder}: {len(images)} images")

print("\nDataset inspection completed!")