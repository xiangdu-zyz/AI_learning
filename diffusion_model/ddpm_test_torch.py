"""
Quick smoke-test: train DDPM on CIFAR-10.
CIFAR-10 is 32×32 RGB — a classic benchmark for diffusion models.
It downloads automatically to ./data on first run (~170 MB).

Usage:
    python ddpm_test_torch.py
"""
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from ddpm_torch import Unet, GaussianDiffusion, Trainer

# ── model ──────────────────────────────────────────────────────────────────────
# dim=64 is a good starting point; scale up dim_mults for more capacity.
model = Unet(
    dim=64,
    dim_mults=(1, 2, 4, 8),
    channels=3,            # CIFAR-10 is RGB
)

diffusion = GaussianDiffusion(
    model,
    image_size=32,          # CIFAR-10 native resolution
    timesteps=1000,         # training diffusion steps
    sampling_timesteps=250, # DDIM sub-steps for faster inference
    loss_type='l1',
    beta_schedule='cosine',
)

# ── dataset ────────────────────────────────────────────────────────────────────
# ToTensor normalises to [0,1]; GaussianDiffusion.forward() shifts to [-1,1].
dataset = datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ]),
)
dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
)

# ── trainer ────────────────────────────────────────────────────────────────────
trainer = Trainer(
    diffusion,
    dataloader,
    train_lr=8e-5,
    train_num_steps=100000,         # 10k steps ~ 30 min on a single GPU for a quick test
    gradient_accumulate_every=2,   # effective batch = 32 × 2 = 64
    ema_decay=0.995,
    save_and_sample_every=1000,    # save checkpoint + generate sample grid every 1k steps
    num_samples=16,                # 4×4 sample grid
    results_folder='./results',
    amp=torch.cuda.is_available(), # fp16 on GPU for speed
)

trainer.train()
