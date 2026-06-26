
import os
import shutil
import random
import zipfile

Imagesperclass = 300
Selected_Classes =  ["pizza","hamburger","sushi","fried_rice","ice_cream","chicken_wings","pancakes","waffles","samosa","bibimbap","pasta","donuts"]

food = " food101_raw "
data_set = "dataset "

def downloadFromKaggle():
    print("Downloading Food-101 dataset from Kaggle...")
    print("Make sure you have kaggle.json in ~/.kaggle/ folder")
    print("Get it from: https://www.kaggle.com/settings -> API -> Create New Token\n")

    result = os.system("kaggle datasets download -d dansbecker/food-101 --unzip -p " + food)

    if result != 0:
        print("\nERROR: Download failed!")
        print("Please do these steps manually:")
        print("1. Go to https://www.kaggle.com/settings")
        print("2. Click API section -> Create New Token")
        print("3. It downloads kaggle.json file")
        print("4. Put that file in C:/Users/YourName/.kaggle/ (windows)")
        print("   OR  ~/.kaggle/ (linux/mac)")
        print("5. Run this script again\n")
        return False

    print("Download done!")
    return True

def CopySelectedImages():
    print("\nNow copying selected food images to dataset folder...")

    possible_paths = [
        os.path.join(food, "food-101", "images"),
        os.path.join(food, "images"),
        os.path.join(food, "food101", "images"),
    ]

    images_root = None
    for p in possible_paths:
        if os.path.exists(p):
            images_root = p
            break

    if images_root is None:
        print("Cant find images folder! Looking in:", food)
        # show whats there
        for item in os.listdir(food):
            print("  found:", item)
        return

    print("Found images at:", images_root)

    ClassNameMap = {
        "pizza": "pizza",
        "hamburger": "hamburger",
        "sushi": "sushi",
        "fried_rice": "fried_rice",
        "ice_cream": "ice_cream",
        "chicken_wings": "chicken_wings",
        "pancakes": "pancakes",
        "waffles": "waffles",
        "samosa": "samosa",
        "bibimbap": "bibimbap",
        "pasta": "pasta", 
        "donuts": "donuts" }

    random.seed(42) 
    for myName, datasetName in ClassNameMap.items():
        class_folder = os.path.join(images_root, datasetName)

        if not os.path.exists(class_folder):
            print(f"  WARNING: {datasetName} not found in dataset, skipping...")
            continue

        all_imgs = os.listdir(class_folder)
        all_imgs = [f for f in all_imgs if f.endswith(".jpg") or f.endswith(".jpeg") or f.endswith(".png")]

        random.shuffle(all_imgs)
        selected = all_imgs[:Imagesperclass]

        split_point = int(len(selected) * 0.8)
        train_imgs = selected[:split_point]
        val_imgs   = selected[split_point:]

        train_dir = os.path.join(data_set, "train", myName)
        val_dir   = os.path.join(data_set, "val",   myName)
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir,   exist_ok=True)

        for img in train_imgs:
            src = os.path.join(class_folder, img)
            dst = os.path.join(train_dir, img)
            shutil.copy(src, dst)
        for img in val_imgs:
            src = os.path.join(class_folder, img)
            dst = os.path.join(val_dir, img)
            shutil.copy(img, dst)

        print(f"  {myName}: train={len(train_imgs)}  val={len(val_imgs)}")
    print("\nAll done! Dataset is ready in:", data_set)
def main():
    print("="*55)
    print("   FOOD-101 DATASET DOWNLOADER")
    print("="*55)

    if os.path.exists(data_set) and len(os.listdir(os.path.join(data_set,"train","pizza") if os.path.exists(os.path.join(data_set,"train","pizza")) else data_set)) > 0:
        print("Dataset folder already exists! Skipping download.")
        print("Delete the 'dataset' folder if you want to re-download.\n")
        return
    success = downloadFromKaggle()
    if success:
        CopySelectedImages()
    else:
        print("Download failed. Fix the error above and try again.")

if __name__ == "__main__":
    main()