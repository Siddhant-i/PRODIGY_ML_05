import os
import shutil
import random

imagesizeclass= 300
value_split = 0.2
folder_source = "food101_raw/food-101/images"
database =  "dataset"

food_class = ["pizza","hamburger","sushi","fried_rice","ice_cream","chicken_wings","pancakes","waffles"," samosa", "bibimbap","pasta","donuts"]

def select_and_copy_images():
    print("Starting to copy images...\n")
    if not os.path.exists(folder_source):
        print(f"ERROR: Source folder not found: {folder_source}")
        print("Please run download_dataset.py first OR change SOURCE_FOLDER variable")
        print("to point to where your food101 images are stored.")
        return

    random.seed(42)
    for food_class in food_class:
        src_class_path = os.path.join(folder_source, food_class)

        if not os.path.exists(src_class_path):
            print(f"skipping {food_class} - not found in source folder")
            continue
        all_files = []
        for f in os.listdir(src_class_path):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                all_files.append(f)

        random.shuffle(all_files)
        chosen = all_files[:food_class]
        num_val   = int(len(chosen) * value_split)
        num_train = len(chosen) - num_val

        val_files   = chosen[:num_val]
        train_files = chosen[num_val:]
        train_dest = os.path.join(database,"train", food_class)
        val_dest   = os.path.join(database,"val",food_class)

        os.makedirs(train_dest, exist_ok=True)
        os.makedirs(val_dest, exist_ok=True)

        for filename in train_files:
            full_src = os.path.join(src_class_path, filename)
            full_dst = os.path.join(train_dest, filename)
            shutil.copy2(full_src, full_dst)

        for filename in val_files:
            full_src = os.path.join(src_class_path, filename)
            full_dst = os.path.join(val_dest, filename)
            shutil.copy2(full_src, full_dst)

        print(f"  {food_class:20s} -> train: {num_train}   val: {num_val}")

    print(f"\nDone! All images copied to '{database}' folder")
    print(f"Train folder:{folder_source}/train/")
    print(f"Val folder: {database}/val/")

if __name__ == "__main__":
    print("="*50)
    print("  IMAGE SELECTOR FOR FOOD DATASET")
    print("="*50)
    select_and_copy_images()