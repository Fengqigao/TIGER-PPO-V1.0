"""Evaluation-only CPU interpolation with independently reconstructed indices."""
from __future__ import annotations

import numpy as np
import torch


def numpy_interpolate(curves, progress):
    """Same linear interpolation as the research model; recompute legal indices."""
    if curves.device.type != 'cpu' or progress.device.type != 'cpu' or not torch.is_inference_mode_enabled():
        raise ValueError('Independent interpolation is restricted to CPU inference')
    values = curves.numpy()
    raw = progress.numpy()
    position = np.clip(raw, 0, 1) * (values.shape[-1] - 1)
    if not np.isfinite(position).all():
        raise FloatingPointError('Non-finite curve interpolation position')
    lower = np.floor(position).astype(np.int64)
    upper = np.minimum(lower + 1, values.shape[-1] - 1)
    if lower.min(initial=0) < 0 or upper.max(initial=0) >= values.shape[-1]:
        raise RuntimeError('Reconstructed curve indices out of bounds')
    fraction = position - lower.astype(position.dtype)
    a = np.take_along_axis(values, lower, axis=-1)
    b = np.take_along_axis(values, upper, axis=-1)
    return torch.from_numpy(a * (1 - fraction) + b * fraction)


def install_cpu_interpolation():
    from scheduler_modules import joint_model
    joint_model.interpolate = numpy_interpolate
