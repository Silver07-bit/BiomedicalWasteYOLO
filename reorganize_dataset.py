import os
import shutil
import glob

# 1. Define your paths (Adjust these to match your exact directory names if needed)
source_dir = "./archive (7)/Pharmaceutical and Biomedical Waste (PBW)"
output_dir = "./yolo_dataset"

# 2. Define the sub-splits your dataset currently uses
splits = ['train', 'test']

# Create the new YOLO destination directories
for split in splits:
    # If your dataset uses 'test', we will map it to 'val' for YOLO standard naming
    yolo_split = 'val' if split == 'test' else 'train'
    os.makedirs(os.path.join(output_dir, yolo_split), exist_ok=True)

print("Processing and flattening categories...")

# 3. Loop through each of the 12 category folders
for category in os.listdir(source_dir):
    category_path = os.path.join(source_dir, category)

    # Ensure we are looking at a folder, not a system file
    if os.path.isdir(category_path):
        print(f"Organizing: {category}")

        for split in splits:
            split_path = os.path.join(category_path, split)
            yolo_split = 'val' if split == 'test' else 'train'
            dest_folder = os.path.join(output_dir, yolo_split)

            if os.path.exists(split_path):
                # Find all images inside this specific train/test folder
                # (Handles common extensions: jpg, jpeg, png)
                images = []
                for ext in ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG'):
                    images.extend(glob.glob(os.path.join(split_path, ext)))

                # Copy and rename each image into the consolidated YOLO folder
                for img_path in images:
                    img_name = os.path.basename(img_path)
                    # Unique name format: ClassName_OriginalName.jpg
                    new_img_name = f"{category.replace(' ', '_')}_{img_name}"

                    shutil.copy(img_path, os.path.join(dest_folder, new_img_name))

print(f"\nDone! Your flattened dataset is ready at: {os.path.abspath(output_dir)}")