import torch.nn as nn
class IdentityDenoiser(nn.Module):
    def forward(self, x):
        return x
