import os
import torch
from ultralytics import YOLO
from models.denoise_model import DenoiseAutoencoder
from utils.dataset import PairedUnderwaterDataset
from torchvision import transforms
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np

# --- CONFIG ---
noisy_dir = "dataset/noisy"
clean_dir = "dataset/clean"  # optional
denoiser_path = "models/denoiser_final.pth"
yolo_model_path = "yolov8n.pt"
denoised_dir = "outputs/denoised_final"

# --- 1️ DENOISE PHASE ---
os.makedirs(denoised_dir, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading denoiser model...")
model = DenoiseAutoencoder().to(device)
model.load_state_dict(torch.load(denoiser_path, map_location=device))
model.eval()

transform = transforms.Compose([transforms.ToTensor()])
print(" Denoising images...")

for fname in os.listdir(noisy_dir):
    if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
        continue
    img_path = os.path.join(noisy_dir, fname)
    img = Image.open(img_path).convert("RGB")
    inp = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(inp).squeeze().cpu().permute(1, 2, 0).numpy()
    out_img = (out * 255).astype(np.uint8)
    Image.fromarray(out_img).save(os.path.join(denoised_dir, fname))

print(" Denoising complete. Results in:", denoised_dir)

# --- 2️ YOLO DETECTION PHASE ---
print(" Running YOLO detection...")
yolo = YOLO(yolo_model_path)
results = yolo.predict(source=denoised_dir, save=True, save_txt=True, conf=0.25)

print(" Detection completed.")
print(f" Results saved to: {results[0].save_dir}")
