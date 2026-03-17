import os
import random
import shutil

# -----------------------------
# PATHS (EDIT IF NEEDED)
# -----------------------------
SOURCE_DIR = "/home/roshan/Desktop/Machine Test /car img"     # <--- Change this to your valid source folder
OUTPUT_DIR = "/home/roshan/Desktop/Machine Test /dataset"      # <--- Change this to where you want the split folders saved

TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
TEST_RATIO = 0.1

IMG_EXTENSIONS = (".jpg", ".png", ".jpeg")

# -----------------------------
# CREATE OUTPUT FOLDERS
# -----------------------------
for split in ["train", "valid", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, split, "labels"), exist_ok=True)

# -----------------------------
# COLLECT IMAGE FILES
# -----------------------------
images = [f for f in os.listdir(SOURCE_DIR) if f.lower().endswith(IMG_EXTENSIONS)]
random.shuffle(images)

total = len(images)
train_end = int(total * TRAIN_RATIO)
val_end = train_end + int(total * VAL_RATIO)

train_imgs = images[:train_end]
val_imgs = images[train_end:val_end]
test_imgs = images[val_end:]

# -----------------------------
# FUNCTION TO MOVE FILES
# -----------------------------
def move_files(file_list, split_name):
    for img in file_list:
        label = img.rsplit(".", 1)[0] + ".txt"

        src_img = os.path.join(SOURCE_DIR, img)
        src_lbl = os.path.join(SOURCE_DIR, label)

        dst_img = os.path.join(OUTPUT_DIR, split_name, "images", img)
        dst_lbl = os.path.join(OUTPUT_DIR, split_name, "labels", label)

        if os.path.exists(src_lbl):
            shutil.copy(src_img, dst_img)
            shutil.copy(src_lbl, dst_lbl)
        else:
            print(f"⚠️ Label missing for {img}")

# -----------------------------
# SPLIT DATA
# -----------------------------
move_files(train_imgs, "train")
move_files(val_imgs, "valid")
move_files(test_imgs, "test")

# -----------------------------
# SUMMARY
# -----------------------------
print("✅ Data split completed")
print(f"Train images: {len(train_imgs)}")
print(f"Valid images: {len(val_imgs)}")
print(f"Test images: {len(test_imgs)}")

