# utils/dataset.py
import os
from PIL import Image, ImageFilter
import random
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class PairedUnderwaterDataset(Dataset):
    """
    Loads noisy and clean image pairs for training.
    If clean_dir is None, synthetic noise will be added automatically.
    """

    def __init__(self, noisy_dir, clean_dir=None, img_size=(256,256), augment=False):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.img_paths = sorted([os.path.join(noisy_dir, f) for f in os.listdir(noisy_dir)
                                 if f.lower().endswith(('.png','.jpg','.jpeg'))])
        self.img_size = img_size
        self.augment = augment

        self.transform = T.Compose([
            T.Resize(img_size),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.img_paths)

    def _add_synthetic_noise(self, pil_img):
        import numpy as np
        arr = (np.array(pil_img).astype('float32') / 255.0)
        sigma = random.uniform(0.02, 0.08)
        noise = np.random.normal(0, sigma, arr.shape).astype('float32')
        arr = arr + noise
        arr = (np.clip(arr, 0.0, 1.0) * 255).astype('uint8')
        noisy = Image.fromarray(arr)
        if random.random() < 0.4:
            noisy = noisy.filter(ImageFilter.GaussianBlur(radius=random.uniform(0,1.5)))
        return noisy

    def __getitem__(self, idx):
        noisy_path = self.img_paths[idx]
        noisy_pil = Image.open(noisy_path).convert('RGB')

        if self.clean_dir:
            basename = os.path.basename(noisy_path)
            clean_path = os.path.join(self.clean_dir, basename)
            if os.path.exists(clean_path):
                clean_pil = Image.open(clean_path).convert('RGB')
            else:
                clean_pil = noisy_pil.copy()
        else:
            clean_pil = noisy_pil.copy()

        if not self.clean_dir:
            target_pil = noisy_pil.copy()
            noisy_pil = self._add_synthetic_noise(target_pil)
        else:
            target_pil = clean_pil

        noisy_tensor = self.transform(noisy_pil)
        target_tensor = self.transform(target_pil)
        return noisy_tensor, target_tensor
