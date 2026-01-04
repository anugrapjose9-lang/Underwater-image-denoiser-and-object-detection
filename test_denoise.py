import os
import torch
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from utils.dataset import PairedUnderwaterDataset
from models.denoise_model import DenoiseAutoencoder
from tqdm import tqdm


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" Using device: {device}")


model_path = os.path.join("models", "denoiser_final.pth")
if not os.path.exists(model_path):
    print(" Model not found! Please train it first using train_denoise.py.")
    exit()

model = DenoiseAutoencoder().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print(f" Loaded model from {model_path}")


noisy_dir = "dataset/noisy"
dataset = PairedUnderwaterDataset(noisy_dir)
loader = DataLoader(dataset, batch_size=1, shuffle=False)


os.makedirs("outputs/denoised", exist_ok=True)


print(" Starting denoising...")
for i, (noisy, _) in enumerate(tqdm(loader)):
    noisy = noisy.to(device)
    with torch.no_grad():
        denoised = model(noisy)

    output_path = f"outputs/denoised/img_{i+1}.png"
    save_image(denoised, output_path)

print(" All images denoised and saved in outputs/denoised/")
