import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from utils.dataset import PairedUnderwaterDataset
from models.denoise_model import DenoiseAutoencoder
from tqdm import tqdm  # shows nice loading bar


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" Using device: {device}")


noisy_dir = "dataset/noisy"
clean_dir = None  # optional: "dataset/clean" if you have clean images


dataset = PairedUnderwaterDataset(noisy_dir, clean_dir)
if len(dataset) == 0:
    print(" No images found in dataset/noisy/. Please add .jpg or .png images.")
    exit()

loader = DataLoader(dataset, batch_size=4, shuffle=True)
print(f" Loaded {len(dataset)} images for training")

#  Step 4: Initialize model, loss, and optimizer
model = DenoiseAutoencoder().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

#  Step 5: Training parameters
num_epochs = 10
os.makedirs("models", exist_ok=True)

#  Step 6: Training loop
print(" Starting training...")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    
    for noisy, clean in tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        noisy, clean = noisy.to(device), clean.to(device)

        # Forward
        outputs = model(noisy)
        loss = criterion(outputs, clean)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(loader)
    print(f"📉 Epoch [{epoch+1}/{num_epochs}] - Loss: {avg_loss:.6f}")

# Step 7: Save the model
model_path = os.path.join("models", "denoiser_final.pth")
torch.save(model.state_dict(), model_path)
print(f" Model saved at: {model_path}")
