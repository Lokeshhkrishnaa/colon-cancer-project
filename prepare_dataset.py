import os
import shutil

source_root = "dataset/hyperkvasir/labeled-images"
target_root = "dataset/classification"

os.makedirs(os.path.join(target_root, "cancer"), exist_ok=True)
os.makedirs(os.path.join(target_root, "normal"), exist_ok=True)

cancer_count = 0
normal_count = 0

print("Scanning dataset...")

for root, dirs, files in os.walk(source_root):

    path_lower = root.lower()

    if "polyps" in path_lower:
        print("Found cancer folder:", root)

        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                src = os.path.join(root, file)
                dst = os.path.join(target_root, "cancer", file)

                shutil.copy(src, dst)
                cancer_count += 1

    if "anatomical-landmarks" in path_lower or "quality-of-mucosal-views" in path_lower:
        print("Found normal folder:", root)

        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                src = os.path.join(root, file)
                dst = os.path.join(target_root, "normal", file)

                shutil.copy(src, dst)
                normal_count += 1


print("\nDataset preparation complete!")
print("Cancer images copied:", cancer_count)
print("Normal images copied:", normal_count)