import os
import random
import shutil

random.seed(42)

source_dir = "dataset/classification"
output_dir = "dataset_split"

train_ratio = 0.7
val_ratio = 0.15

classes = ["cancer", "normal"]

for c in classes:

    os.makedirs(f"{output_dir}/train/{c}", exist_ok=True)
    os.makedirs(f"{output_dir}/val/{c}", exist_ok=True)
    os.makedirs(f"{output_dir}/test/{c}", exist_ok=True)

    files = os.listdir(f"{source_dir}/{c}")
    random.shuffle(files)

    train_end = int(train_ratio * len(files))
    val_end = int((train_ratio + val_ratio) * len(files))

    train_files = files[:train_end]
    val_files = files[train_end:val_end]
    test_files = files[val_end:]

    for f in train_files:
        shutil.copy(f"{source_dir}/{c}/{f}", f"{output_dir}/train/{c}/{f}")

    for f in val_files:
        shutil.copy(f"{source_dir}/{c}/{f}", f"{output_dir}/val/{c}/{f}")

    for f in test_files:
        shutil.copy(f"{source_dir}/{c}/{f}", f"{output_dir}/test/{c}/{f}")

print("Dataset split complete")