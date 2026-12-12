"""Reference pictures to model-space latents (the node's _reference_images / _stitch / _encode_image).

Ported from ArcAnima/SnapRef, comfyui_nodes/snapref/__init__.py (Apache-2.0).
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from backend.misc.image_resize import adaptive_resize

LATENT_SIDE = 16  # VAE downscale 8 x patch 2: latent sides are multiples of 16 pixels
PATCH_PIXELS = 1024 * 1024


def to_tensor(image: Image.Image) -> torch.Tensor:
    """PIL image -> [1, 3, H, W] float32 in [0, 1] on the CPU."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).movedim(-1, 0).unsqueeze(0)


def fit_megapixels(pixels: torch.Tensor, megapixels: float) -> torch.Tensor:
    """Shrunk (never enlarged) to megapixels with the aspect kept, sides multiples of 16."""
    height, width = pixels.shape[-2:]
    scale = min(1.0, (megapixels * PATCH_PIXELS / (width * height)) ** 0.5)
    size = (max(LATENT_SIDE, int(width * scale) // LATENT_SIDE * LATENT_SIDE), max(LATENT_SIDE, int(height * scale) // LATENT_SIDE * LATENT_SIDE))
    if size == (width, height):
        return pixels

    return adaptive_resize(pixels, *size, "lanczos", "disabled")


def stitch(parts: list) -> torch.Tensor:
    """Side by side at the first picture's height, on white."""
    height = parts[0].shape[-2]
    tiles = []
    for pixels in parts:
        width = max(1, round(pixels.shape[-1] * height / pixels.shape[-2]))
        tiles.append(adaptive_resize(pixels, width, height, "lanczos", "disabled"))

    return torch.cat(tiles, dim=-1)


def encode_latent(vae, pixels: torch.Tensor) -> torch.Tensor:
    """One reference picture [1, 3, H, W] in [0, 1] -> model-space latent [1, 16, 1, h, w] float32 on the CPU.
    The same two steps the WebUI uses for img2img init images (VAE.encode, then the VAE's process_in)."""
    latent = vae.encode(pixels.movedim(1, -1))
    latent = vae.first_stage_model.process_in(latent)
    if latent.ndim == 4:
        latent = latent.unsqueeze(2)

    return latent[:1].float().cpu()


def prepare(vae, images: list, weights: list, megapixels: float, layout: str) -> tuple:
    """The references to encode: pictures with a weight of 0 are dropped (no encoding cost). Returns the latents
    [1, 16, 1, h, w] and (weight, (width, height)) of each. With layout "stitch", several pictures become one
    reference side by side (as Image Stitch does); otherwise each is encoded on its own."""
    kept = [(pixels, float(weight)) for pixels, weight in zip(images, weights) if pixels is not None and weight > 0]
    if not kept:
        return [], []

    if len(kept) > 1 and layout == "stitch":  # one reference: as Image Stitch does, at weight 1
        kept = [(stitch([pixels for pixels, _ in kept]), 1.0)]

    latents, info = [], []
    for pixels, weight in kept:
        pixels = fit_megapixels(pixels, megapixels)
        latents.append(encode_latent(vae, pixels))
        info.append((weight, (pixels.shape[-1], pixels.shape[-2])))

    return latents, info
