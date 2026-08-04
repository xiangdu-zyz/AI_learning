"""
Exponential Moving Average helper for the PyTorch DDPM implementation.
"""
from copy import deepcopy
import torch
import torch.nn as nn


def _clamp(value, min_value=None, max_value=None):
    if min_value is not None:
        value = max(value, min_value)
    if max_value is not None:
        value = min(value, max_value)
    return value


class EMA(nn.Module):
    """
    Exponential Moving Average of model parameters.
    Keeps a shadow copy (ema_model) that slowly tracks the online model.
    During inference, synchronize() swaps ema weights into the online model,
    then desynchronize() restores the original weights for training.
    """
    def __init__(
        self,
        model,
        beta=0.9999,
        update_after_step=100,
        update_every=10,
        inv_gamma=1.0,
        power=2 / 3,
        min_value=0.0,
    ):
        super().__init__()
        self.beta = beta
        self.online_model = model
        self.ema_model = deepcopy(model)
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

        self.update_every = update_every
        self.update_after_step = update_after_step
        self.inv_gamma = inv_gamma
        self.power = power
        self.min_value = min_value

        self.inited = False
        self.step = 0

    def get_current_decay(self):
        epoch = max(0, self.step - self.update_after_step - 1)
        value = 1 - (1 + epoch / self.inv_gamma) ** -self.power
        if epoch <= 0:
            return 0.
        return _clamp(value, min_value=self.min_value, max_value=self.beta)

    def update(self):
        self.step += 1
        if self.step % self.update_every != 0:
            return
        if self.step <= self.update_after_step:
            self._copy_to_ema()
            return
        if not self.inited:
            self._copy_to_ema()
            self.inited = True
            return
        self._update_moving_average()

    def _copy_to_ema(self):
        with torch.no_grad():
            for ema_p, online_p in zip(self.ema_model.parameters(), self.online_model.parameters()):
                ema_p.copy_(online_p)

    def _update_moving_average(self):
        decay = self.get_current_decay()
        with torch.no_grad():
            for ema_p, online_p in zip(self.ema_model.parameters(), self.online_model.parameters()):
                # lerp_: ema_p = ema_p + (1 - decay) * (online_p - ema_p)
                ema_p.lerp_(online_p, 1 - decay)

    def synchronize(self):
        """Swap EMA weights into online model for inference."""
        self._swap_buf = [p.clone() for p in self.online_model.parameters()]
        with torch.no_grad():
            for online_p, ema_p in zip(self.online_model.parameters(), self.ema_model.parameters()):
                online_p.copy_(ema_p)

    def desynchronize(self):
        """Restore original training weights after inference."""
        with torch.no_grad():
            for online_p, saved in zip(self.online_model.parameters(), self._swap_buf):
                online_p.copy_(saved)
        del self._swap_buf
