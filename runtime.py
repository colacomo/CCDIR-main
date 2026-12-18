import random
from pathlib import Path

import numpy as np
import torch

from SSIM_method import ssim

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def select_device(value):
    if value == 'auto':
        value = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(value)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is unavailable.')
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        torch.cuda.set_device(device)
    return device

def load_checkpoint(filename):
    filename = Path(filename)
    if not filename.is_file():
        raise FileNotFoundError('Checkpoint not found: {}'.format(filename))
    try:
        return torch.load(str(filename), map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(str(filename), map_location='cpu')

def load_model_state(model, checkpoint):
    state = checkpoint.get('state_dict', checkpoint)
    state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
    result = model.load_state_dict(state, strict=False)
    optional = ('SDCL.', 'MDCL.')
    missing = [k for k in result.missing_keys if not k.startswith(optional)]
    unexpected = [k for k in result.unexpected_keys if not k.startswith(optional)]
    if missing or unexpected:
        raise RuntimeError('Checkpoint does not match the selected model. Missing: {}; unexpected: {}'.format(missing, unexpected))

def image_metrics(output, target):
    mse = (output - target).square().mean()
    psnr = float('inf') if mse.item() == 0 else (-10 * torch.log10(mse)).item()
    similarity = ssim(output, target, val_range=1).item()
    numerator = torch.sum(output * target)
    denominator = torch.linalg.vector_norm(output) * torch.linalg.vector_norm(target)
    angle = torch.acos((numerator / denominator.clamp_min(1e-12)).clamp(-1, 1)).item()
    if denominator.item() == 0:
        angle = 0.0 if torch.equal(output, target) else float('nan')
    return {'PSNR': psnr, 'SSIM': similarity, 'SAM': angle}
