"""
DDPM — PyTorch implementation.
Reference: https://github.com/lucidrains/denoising-diffusion-pytorch
"""
import os
import math
import random
import functools
import numpy as np
from pathlib import Path
from itertools import cycle
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torchvision import datasets, transforms, utils as vutils

from ema_torch import EMA


# ─── utilities ────────────────────────────────────────────────────────────────

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

def identity(t, *args, **kwargs):
    return t

def has_int_square_root(n):
    return (math.sqrt(n) ** 2) == n

def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr

def normalize_to_neg_one_to_one(img):
    return img * 2 - 1

def unnormalize_to_zero_to_one(t):
    return (t + 1) * 0.5

def extract(a, t, x_shape):
    """Index schedule tensor `a` at timesteps `t`, reshape for broadcasting."""
    b = t.shape[0]
    out = a[t]                                          # (b,)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))  # (b,1,1,1)

def rearrange_heads(x, heads):
    """(b, heads*c, h, w) → (b, heads, c, h*w)"""
    b, hc, h, w = x.shape
    c = hc // heads
    return x.reshape(b, heads, c, h * w)


# ─── noise schedules ──────────────────────────────────────────────────────────

def linear_beta_schedule(timesteps):
    scale = 1000 / timesteps
    return torch.linspace(scale * 0.0001, scale * 0.02, timesteps, dtype=torch.float64)

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(0, 0.999)


# ─── network building blocks ──────────────────────────────────────────────────

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


def up_sample(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding=1),
    )

def down_sample(dim, dim_out=None):
    return nn.Conv2d(dim, default(dim_out, dim), 4, stride=2, padding=1)


class WeightStandardizedConv2d(nn.Conv2d):
    """Conv2d with weight standardization — stabilizes GroupNorm training."""
    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        w = self.weight
        mean = w.mean(dim=(1, 2, 3), keepdim=True)
        var  = w.var (dim=(1, 2, 3), keepdim=True, unbiased=False)
        w = (w - mean) * torch.rsqrt(var + eps)
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


class LayerNorm(nn.Module):
    """Channel-wise layer norm for (b, c, h, w) tensors."""
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        var  = x.var (dim=1, keepdim=True, unbiased=False)
        mean = x.mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + eps) * self.g


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = LayerNorm(dim)

    def forward(self, x):
        return self.fn(self.norm(x))


class SinusoidalPosEmb(nn.Module):
    """Encode scalar timestep t into a fixed sinusoidal embedding vector."""
    def __init__(self, dim):
        super().__init__()
        half = dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half) * -emb)
        self.register_buffer('emb', emb)

    def forward(self, x):
        # x: (b,)  →  (b, dim)
        emb = x.unsqueeze(1) * self.emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Block(nn.Module):
    """Conv → GroupNorm → optional scale/shift from time embedding → SiLU."""
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = WeightStandardizedConv2d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act  = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.norm(self.proj(x))
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        return self.act(x)


class ResnetBlock(nn.Module):
    """
    ResNet block conditioned on time embedding.
    time_emb → MLP → scale & shift injected into second conv.
    """
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out * 2),
        ) if exists(time_emb_dim) else None

        self.block1   = Block(dim,     dim_out, groups=groups)
        self.block2   = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb).unsqueeze(-1).unsqueeze(-1)
            scale_shift = time_emb.chunk(2, dim=1)

        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)


class LinearAttention(nn.Module):
    """
    Linear (O(n)) attention used in down/up-sample paths.
    context = k @ v^T  (aggregates global information in O(c²) not O(n²))
    out     = context^T @ q
    """
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        hidden = dim_head * heads

        self.to_qkv = nn.Conv2d(dim, hidden * 3, 1, bias=False)
        self.to_out = nn.Sequential(
            nn.Conv2d(hidden, dim, 1),
            LayerNorm(dim),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = [rearrange_heads(t, self.heads) for t in (q, k, v)]
        # q,k,v: (b, heads, dim_head, h*w)

        q = q.softmax(dim=-2) * self.scale   # normalize over channels
        k = k.softmax(dim=-1)                 # normalize over spatial
        v = v / (h * w)

        # context: (b, heads, dim_head, dim_head)
        context = torch.matmul(k, v.transpose(-2, -1))
        # out:     (b, heads, dim_head, h*w)
        out = torch.matmul(context.transpose(-2, -1), q)

        return self.to_out(out.reshape(b, -1, h, w))


class Attention(nn.Module):
    """Standard full self-attention used in the bottleneck."""
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        hidden = dim_head * heads

        self.to_qkv = nn.Conv2d(dim, hidden * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = [rearrange_heads(t, self.heads) for t in (q, k, v)]
        # q,k,v: (b, heads, dim_head, h*w)

        # sim: (b, heads, h*w, h*w)
        sim  = torch.matmul(q.transpose(-2, -1), k) * self.scale
        attn = sim.softmax(dim=-1)

        # out: (b, heads, h*w, dim_head) → (b, heads, dim_head, h*w)
        out = torch.matmul(attn, v.transpose(-2, -1)).transpose(-2, -1)
        return self.to_out(out.reshape(b, -1, h, w))


# ─── UNet ─────────────────────────────────────────────────────────────────────

class Unet(nn.Module):
    """
    UNet backbone for DDPM.
    Architecture: init_conv → downs (ResNet+LinearAttn+downsample)
                           → mid (ResNet+FullAttn+ResNet)
                           → ups  (ResNet+LinearAttn+upsample)
                           → final_conv
    Time embedding is injected into every ResNet block via scale+shift.
    """
    def __init__(
        self,
        dim,
        init_dim=None,
        out_dim=None,
        dim_mults=(1, 2, 4, 8),
        channels=3,
        self_condition=False,
        resnet_block_groups=8,
        learned_variance=False,
        learned_sinusoidal_dim=16,
    ):
        super().__init__()
        self.channels       = channels
        self.self_condition = self_condition
        input_channels = channels * (2 if self_condition else 1)

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(input_channels, init_dim, 7, padding=3)

        dims        = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out      = list(zip(dims[:-1], dims[1:]))
        block_klass = functools.partial(ResnetBlock, groups=resnet_block_groups)

        # time embedding: scalar t → fourier → MLP → (b, time_dim)
        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        num_resolutions = len(in_out)

        # encoder (down-sampling path)
        self.downs = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))),
                down_sample(dim_in, dim_out) if not is_last
                    else nn.Conv2d(dim_in, dim_out, 3, padding=1),
            ]))

        # bottleneck
        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.mid_attn   = Residual(PreNorm(mid_dim, Attention(mid_dim)))
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        # decoder (up-sampling path)
        self.ups = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)
            self.ups.append(nn.ModuleList([
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                Residual(PreNorm(dim_out, LinearAttention(dim_out))),
                up_sample(dim_out, dim_in) if not is_last
                    else nn.Conv2d(dim_out, dim_in, 3, padding=1),
            ]))

        default_out_dim = channels * (1 if not learned_variance else 2)
        self.out_dim = default(out_dim, default_out_dim)

        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim=time_dim)
        self.final_conv      = nn.Conv2d(dim, self.out_dim, 1)

    def forward(self, x, time, x_self_cond=None):
        if self.self_condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
            x = torch.cat((x_self_cond, x), dim=1)

        x = self.init_conv(x)
        r = x.clone()
        t = self.time_mlp(time)

        h = []
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t);   h.append(x)
            x = block2(x, t)
            x = attn(x);        h.append(x)
            x = downsample(x)

        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1);  x = block1(x, t)
            x = torch.cat((x, h.pop()), dim=1);  x = block2(x, t)
            x = attn(x)
            x = upsample(x)

        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, t)
        return self.final_conv(x)


# ─── Gaussian Diffusion ───────────────────────────────────────────────────────

class GaussianDiffusion(nn.Module):
    """
    Wraps the UNet with the forward/reverse diffusion math.

    Forward process  q(x_t | x_0):  x_t = √ᾱt·x₀ + √(1-ᾱt)·ε
    Reverse process  p(x_{t-1}|x_t): predicted by UNet, then re-parameterised
    """
    def __init__(
        self,
        model,
        *,
        image_size,
        timesteps=1000,
        sampling_timesteps=None,
        loss_type='l1',
        objective='pred_noise',
        beta_schedule='cosine',
        p2_loss_weight_gamma=0.,
        p2_loss_weight_k=1,
        ddim_sampling_eta=1.,
        auto_normalize=True,
    ):
        super().__init__()
        assert not (type(self) == GaussianDiffusion and model.channels != model.out_dim)

        self.model      = model
        self.channels   = model.channels
        self.self_condition = model.self_condition
        self.image_size = image_size
        self.objective  = objective

        assert objective in {'pred_noise', 'pred_x0', 'pred_v'}

        if beta_schedule == 'linear':
            betas = linear_beta_schedule(timesteps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f'unknown beta schedule: {beta_schedule}')

        alphas            = 1. - betas
        alphas_cumprod    = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.)

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.loss_type     = loss_type

        self.sampling_timesteps = default(sampling_timesteps, timesteps)
        assert self.sampling_timesteps <= timesteps
        self.is_ddim_sampling   = self.sampling_timesteps < timesteps
        self.ddim_sampling_eta  = ddim_sampling_eta

        # register as buffers so they move with .to(device) and are saved in state_dict
        def reg(name, val):
            self.register_buffer(name, val.float())

        reg('betas',                   betas)
        reg('alphas_cumprod',          alphas_cumprod)
        reg('alphas_cumprod_prev',     alphas_cumprod_prev)
        reg('sqrt_alphas_cumprod',     alphas_cumprod.sqrt())
        reg('sqrt_one_minus_alphas_cumprod', (1. - alphas_cumprod).sqrt())
        reg('log_one_minus_alphas_cumprod',  (1. - alphas_cumprod).log())
        reg('sqrt_recip_alphas_cumprod',     (1. / alphas_cumprod).sqrt())
        reg('sqrt_recipm1_alphas_cumprod',   (1. / alphas_cumprod - 1).sqrt())

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        reg('posterior_variance', posterior_variance)
        reg('posterior_log_variance_clipped', posterior_variance.clamp(min=1e-20).log())
        reg('posterior_mean_coef1', betas * alphas_cumprod_prev.sqrt() / (1. - alphas_cumprod))
        reg('posterior_mean_coef2', (1. - alphas_cumprod_prev) * alphas.sqrt() / (1. - alphas_cumprod))

        p2_loss_weight = (p2_loss_weight_k + alphas_cumprod / (1 - alphas_cumprod)) ** -p2_loss_weight_gamma
        reg('p2_loss_weight', p2_loss_weight)

        self.loss_fn = nn.L1Loss(reduction='none') if loss_type == 'l1' else nn.MSELoss(reduction='none')
        self.normalize   = normalize_to_neg_one_to_one if auto_normalize else identity
        self.unnormalize = unnormalize_to_zero_to_one  if auto_normalize else identity

    # ── schedule helpers ──────────────────────────────────────────────────────

    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod,   t, x_t.shape) * x_t -
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) /
             extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )

    def predict_v(self, x_start, t, noise):
        return (
            extract(self.sqrt_alphas_cumprod,          t, x_start.shape) * noise -
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * x_start
        )

    def predict_start_from_v(self, x_t, t, v):
        return (
            extract(self.sqrt_alphas_cumprod,           t, x_t.shape) * x_t -
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * v
        )

    def q_posterior(self, x_start, x_t, t):
        mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        var             = extract(self.posterior_variance,             t, x_t.shape)
        log_var_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return mean, var, log_var_clipped

    def q_sample(self, x_start, t, noise=None):
        """Forward process: add noise to x_start at level t."""
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            extract(self.sqrt_alphas_cumprod,           t, x_start.shape) * x_start +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    # ── reverse process ───────────────────────────────────────────────────────

    def model_predictions(self, x, t, x_self_cond=None, clip_x_start=False):
        model_output = self.model(x, t, x_self_cond)

        if self.objective == 'pred_noise':
            pred_noise = model_output
            x_start    = self.predict_start_from_noise(x, t, pred_noise)
        elif self.objective == 'pred_x0':
            x_start    = model_output
            pred_noise = self.predict_noise_from_start(x, t, x_start)
        elif self.objective == 'pred_v':
            v          = model_output
            x_start    = self.predict_start_from_v(x, t, v)
            pred_noise = self.predict_noise_from_start(x, t, x_start)

        if clip_x_start:
            x_start = x_start.clamp(-1., 1.)

        return pred_noise, x_start

    def p_mean_variance(self, x, t, x_self_cond=None, clip_denoised=True):
        _, x_start = self.model_predictions(x, t, x_self_cond)
        if clip_denoised:
            x_start = x_start.clamp(-1., 1.)
        model_mean, post_var, post_log_var = self.q_posterior(x_start, x, t)
        return model_mean, post_var, post_log_var, x_start

    @torch.no_grad()
    def p_sample(self, x, t: int, x_self_cond=None):
        b      = x.shape[0]
        t_tens = torch.full((b,), t, device=x.device, dtype=torch.long)
        model_mean, _, model_log_var, x_start = self.p_mean_variance(x, t_tens, x_self_cond)
        noise  = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        return model_mean + (0.5 * model_log_var).exp() * noise, x_start

    @torch.no_grad()
    def p_sample_loop(self, shape):
        device = self.betas.device
        img    = torch.randn(shape, device=device)
        x_start = None

        for t in tqdm(reversed(range(self.num_timesteps)), desc='DDPM sampling', total=self.num_timesteps):
            self_cond = x_start if self.self_condition else None
            img, x_start = self.p_sample(img, t, self_cond)

        return self.unnormalize(img)

    @torch.no_grad()
    def ddim_sample(self, shape, clip_denoise=True):
        device = self.betas.device
        batch  = shape[0]
        eta    = self.ddim_sampling_eta

        # build sub-sequence of timesteps
        times = torch.linspace(-1, self.num_timesteps - 1, self.sampling_timesteps + 1).long()
        times = list(reversed(times.tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))   # [(T-1, T-2), ..., (0, -1)]

        img     = torch.randn(shape, device=device)
        x_start = None

        for time, time_next in tqdm(time_pairs, desc='DDIM sampling'):
            t_cond    = torch.full((batch,), time, device=device, dtype=torch.long)
            self_cond = x_start if self.self_condition else None
            pred_noise, x_start = self.model_predictions(img, t_cond, self_cond, clip_x_start=clip_denoise)

            if time_next < 0:
                img = x_start
                continue

            alpha      = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c     = (1 - alpha_next - sigma ** 2).sqrt()

            img = x_start * alpha_next.sqrt() + c * pred_noise + sigma * torch.randn_like(img)

        return self.unnormalize(img)

    @torch.no_grad()
    def sample(self, batch_size=16):
        shape = (batch_size, self.channels, self.image_size, self.image_size)
        fn    = self.p_sample_loop if not self.is_ddim_sampling else self.ddim_sample
        return fn(shape)

    # ── training ──────────────────────────────────────────────────────────────

    def p_losses(self, x_start, t, noise, random_cond=False):
        x = self.q_sample(x_start, t, noise)

        # self-conditioning: 50% of the time, feed model's own x_start prediction back
        if self.self_condition:
            if random_cond:
                with torch.no_grad():
                    _, x_self_cond = self.model_predictions(x, t)
                x_self_cond = x_self_cond.detach()
            else:
                x_self_cond = torch.zeros_like(x)
        else:
            x_self_cond = torch.zeros_like(x)

        model_out = self.model(x, t, x_self_cond)

        if   self.objective == 'pred_noise': target = noise
        elif self.objective == 'pred_x0':   target = x_start
        elif self.objective == 'pred_v':    target = self.predict_v(x_start, t, noise)

        loss = self.loss_fn(model_out, target)
        loss = loss.reshape(loss.shape[0], -1)
        loss = (loss * extract(self.p2_loss_weight, t, loss.shape)).mean()
        return loss

    def forward(self, img, t, noise, random_cond=False):
        img = self.normalize(img)
        return self.p_losses(img, t, noise, random_cond)


# ─── Trainer ──────────────────────────────────────────────────────────────────

class Trainer:
    """
    Training loop for GaussianDiffusion.
    Supports AMP (torch.cuda.amp), gradient accumulation, and EMA.
    """
    def __init__(
        self,
        diffusion_model,
        folder_or_dataloader,
        *,
        train_batch_size=16,
        gradient_accumulate_every=1,
        augment_horizontal_flip=True,
        train_lr=1e-4,
        train_num_steps=100000,
        ema_update_every=10,
        ema_decay=0.995,
        adam_betas=(0.9, 0.99),
        save_and_sample_every=1000,
        num_samples=16,
        results_folder='./results',
        amp=False,
        device=None,
    ):
        assert has_int_square_root(num_samples), 'num_samples must have integer square root'

        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'Trainer device: {self.device}')

        self.model  = diffusion_model.to(self.device)
        self.ema    = EMA(self.model, beta=ema_decay, update_every=ema_update_every)

        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_num_steps    = train_num_steps
        self.save_and_sample_every = save_and_sample_every
        self.num_samples        = num_samples
        self.batch_size         = train_batch_size
        self.image_size         = diffusion_model.image_size
        self.results_folder     = Path(results_folder)
        self.results_folder.mkdir(exist_ok=True)

        if isinstance(folder_or_dataloader, (str, Path)):
            tf = [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
            ]
            if augment_horizontal_flip:
                tf.insert(0, transforms.RandomHorizontalFlip())
            dataset = datasets.ImageFolder(str(folder_or_dataloader), transform=transforms.Compose(tf))
            self.dataloader = DataLoader(dataset, batch_size=train_batch_size,
                                         shuffle=True, num_workers=4, pin_memory=True)
        else:
            self.dataloader = folder_or_dataloader

        self.opt    = Adam(self.model.parameters(), lr=train_lr, betas=adam_betas)
        self.scaler = GradScaler() if amp else None
        self.step   = 0

    def save(self, milestone):
        path = self.results_folder / f'model-{milestone}.pt'
        torch.save({
            'step':  self.step,
            'model': self.model.state_dict(),
            'ema':   self.ema.ema_model.state_dict(),
            'opt':   self.opt.state_dict(),
        }, path)
        print(f'Saved checkpoint → {path}')

    def load(self, path):
        data = torch.load(path, map_location=self.device)
        self.model.load_state_dict(data['model'])
        self.ema.ema_model.load_state_dict(data['ema'])
        self.opt.load_state_dict(data['opt'])
        self.step = data['step']

    def train(self):
        device       = self.device
        model        = self.model
        num_timesteps = model.num_timesteps
        self_condition = model.self_condition

        data_iter = cycle(self.dataloader)

        with tqdm(initial=self.step, total=self.train_num_steps) as pbar:
            while self.step < self.train_num_steps:
                total_loss = 0.

                for _ in range(self.gradient_accumulate_every):
                    data, *_ = next(data_iter)   # ignore class labels
                    data = data.to(device)
                    b    = data.shape[0]

                    t     = torch.randint(0, num_timesteps, (b,), device=device)
                    noise = torch.randn_like(data)
                    self_cond = random.random() < 0.5 if self_condition else False

                    with autocast(enabled=self.scaler is not None):
                        loss = model(data, t, noise, self_cond)
                        loss = loss / self.gradient_accumulate_every

                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    total_loss += loss.item()

                # gradient clipping + optimizer step
                if self.scaler is not None:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    self.scaler.step(self.opt)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    self.opt.step()

                self.opt.zero_grad()
                self.ema.update()

                self.step += 1
                pbar.set_description(f'loss: {total_loss:.4f}')
                pbar.update(1)

                if self.step % self.save_and_sample_every == 0:
                    self.ema.synchronize()
                    model.eval()
                    batches   = num_to_groups(self.num_samples, self.batch_size)
                    all_imgs  = torch.cat([self.model.sample(batch_size=n) for n in batches])
                    nrow      = int(math.sqrt(self.num_samples))
                    vutils.save_image(
                        all_imgs,
                        str(self.results_folder / f'sample-{self.step}.png'),
                        nrow=nrow,
                    )
                    self.ema.desynchronize()
                    model.train()
                    self.save(self.step)

        print('Training complete.')
