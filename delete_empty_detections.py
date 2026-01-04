import os

#  Automatically find the latest YOLO detection folder
base_dir = "runs/detect"
if not os.path.exists(base_dir):
    print(" No detection folder found! Please run detect_objects.py first.")
    exit()

predict_folders = [f for f in os.listdir(base_dir) if f.startswith("predict")]
if not predict_folders:
    print(" No predict folders found! Please run detect_objects.py first.")
    exit()

# Sort by most recent
predict_folders.sort(key=lambda f: os.path.getmtime(os.path.join(base_dir, f)), reverse=True)
predict_folder = os.path.join(base_dir, predict_folders[0])
print(f" Using latest detection folder: {predict_folder}")

labels_folder = os.path.join(predict_folder, "labels")

# Check for labels folder
if not os.path.exists(labels_folder):
    print(" No labels folder found. YOLO may not have saved label files.")
    print("Still checking images, but will skip empty label logic.")
    exit()

deleted = 0
for label_file in os.listdir(labels_folder):
    label_path = os.path.join(labels_folder, label_file)

    if os.path.getsize(label_path) == 0:  # Empty .txt means no detections
        img_name = os.path.splitext(label_file)[0]
        for ext in [".jpg", ".png", ".jpeg"]:
            img_path = os.path.join(predict_folder, img_name + ext)
            if os.path.exists(img_path):
                os.remove(img_path)
                deleted += 1
                break

print(f" Deleted {deleted} images with no detections.")
