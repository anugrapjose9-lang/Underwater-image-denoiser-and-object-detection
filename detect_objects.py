from ultralytics import YOLO
import os

#  Step 1: Make sure denoised images exist
input_dir = "outputs/denoised"
if not os.path.exists(input_dir) or len(os.listdir(input_dir)) == 0:
    print(" No denoised images found. Run test_denoise.py first.")
    exit()

#  Step 2: Load YOLOv8 model
print(" Loading YOLOv8 model (yolov8n.pt)...")
model = YOLO("underwater_yolov8.pt")


#  Step 3: Run detection
print(" Running object detection on denoised images...")
results = model.predict(source=input_dir, save=True, save_txt=True, conf=0.25)

#  Step 4: Show where results are saved
print(" Detection completed.")
print(f" Results saved to: {results[0].save_dir}")
