"""
dataset.py — Synthetic lossless cover image generator.

Generates diverse synthetic images (gradient, noise, texture) using numpy
so the experiment is fully self-contained without external dataset downloads.
All images are uint8 [0, 255] and saved as lossless PNG.
"""

import os
import numpy as np
import cv2

from config import (
    RANDOM_SEED,
    NUM_COVER_IMAGES,
    IMAGE_SIZE,
    IMAGE_FORMAT,
    COVER_DIR,
)


# ─────────────────────────────────────────────────────────────────────────────
# Individual Image Type Generators
# ─────────────────────────────────────────────────────────────────────────────

def _make_gradient_image(rng: np.random.Generator, size: tuple[int, int]) -> np.ndarray:
    """Linear gradient in a random direction with randomized colour hues."""
    h, w = size
    angle = rng.uniform(0, 2 * np.pi)
    x_lin = np.linspace(0, 1, w)
    y_lin = np.linspace(0, 1, h)
    xv, yv = np.meshgrid(x_lin, y_lin)
    grad = np.clip(np.cos(angle) * xv + np.sin(angle) * yv, 0, 1)

    # Assign independent colour channel weights
    r_scale = rng.uniform(0.5, 1.0)
    g_scale = rng.uniform(0.5, 1.0)
    b_scale = rng.uniform(0.5, 1.0)

    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = grad * r_scale  # B channel (OpenCV BGR)
    img[:, :, 1] = grad * g_scale  # G channel
    img[:, :, 2] = grad * b_scale  # R channel
    return (img * 255).astype(np.uint8)


def _make_noise_image(rng: np.random.Generator, size: tuple[int, int]) -> np.ndarray:
    """Perlin-like layered noise via summed sinusoidal harmonics."""
    h, w = size
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)
    xv, yv = np.meshgrid(x, y)

    channels = []
    for _ in range(3):
        layer = np.zeros((h, w), dtype=np.float32)
        num_harmonics = rng.integers(3, 8)
        for k in range(1, num_harmonics + 1):
            freq_x = rng.uniform(2, 20) * k
            freq_y = rng.uniform(2, 20) * k
            phase = rng.uniform(0, 2 * np.pi)
            amplitude = 1.0 / k
            layer += amplitude * np.sin(2 * np.pi * freq_x * xv + 2 * np.pi * freq_y * yv + phase)
        # Normalise to [0, 1]
        layer = (layer - layer.min()) / (layer.max() - layer.min() + 1e-8)
        channels.append(layer)

    img = np.stack(channels, axis=2)
    return (img * 255).astype(np.uint8)


def _make_texture_image(rng: np.random.Generator, size: tuple[int, int]) -> np.ndarray:
    """Geometric texture: checker, stripe, and circular ring patterns."""
    h, w = size
    patterns = rng.integers(0, 3)  # 0=checker, 1=stripes, 2=rings

    if patterns == 0:
        # Checker board with random tile size
        tile = rng.integers(16, 64)
        grid = ((np.arange(h)[:, None] // tile) + (np.arange(w)[None, :] // tile)) % 2
        base = grid.astype(np.float32)
    elif patterns == 1:
        # Diagonal stripes
        freq = rng.uniform(0.02, 0.1)
        x = np.arange(w)[None, :]
        y = np.arange(h)[:, None]
        base = (np.sin(freq * (x + y)) + 1) / 2
    else:
        # Concentric rings from random centre
        cx = rng.uniform(0.2, 0.8) * w
        cy = rng.uniform(0.2, 0.8) * h
        x = np.arange(w)[None, :] - cx
        y = np.arange(h)[:, None] - cy
        radius = np.sqrt(x ** 2 + y ** 2)
        freq = rng.uniform(0.02, 0.08)
        base = (np.sin(freq * radius) + 1) / 2

    # Apply per-channel colour tint
    channels = []
    for _ in range(3):
        tint = rng.uniform(0.3, 1.0)
        channels.append((base * tint).astype(np.float32))

    img = np.stack(channels, axis=2)
    return (img * 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

_GENERATORS = [_make_gradient_image, _make_noise_image, _make_texture_image]


def generate_synthetic_images(
    n: int = NUM_COVER_IMAGES,
    size: tuple[int, int] = IMAGE_SIZE,
    seed: int = RANDOM_SEED,
    save: bool = True,
) -> list[np.ndarray]:
    """
    Generate *n* diverse synthetic cover images.

    Parameters
    ----------
    n    : Number of images to generate.
    size : (width, height) of each image.
    seed : RNG seed for full reproducibility.
    save : If True, write PNG files to COVER_DIR.

    Returns
    -------
    List of numpy arrays with shape (height, width, 3), dtype uint8.
    """
    rng = np.random.default_rng(seed)
    images: list[np.ndarray] = []
    hw = (size[1], size[0])   # numpy height-first convention

    print(f"\n{'='*60}")
    print(f"  DATASET: Generating {n} synthetic cover images  ({size[0]}×{size[1]} px)")
    print(f"{'='*60}")

    for i in range(n):
        gen_fn = _GENERATORS[i % len(_GENERATORS)]
        img = gen_fn(rng, hw)
        images.append(img)

        if save:
            kind = gen_fn.__name__.replace("_make_", "").replace("_image", "")
            filename = f"cover_{i:03d}_{kind}.{IMAGE_FORMAT}"
            path = os.path.join(COVER_DIR, filename)
            cv2.imwrite(path, img)

    print(f"  ✓ {n} images generated  →  {COVER_DIR}")
    return images


def generate_random_plaintext(size_bytes: int, seed: int | None = None) -> bytes:
    """
    Generate *size_bytes* of cryptographically-styled random bytes.
    Uses numpy rng for reproducibility when seed is provided.
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
        return bytes(rng.integers(0, 256, size=size_bytes, dtype=np.uint8).tolist())
    return os.urandom(size_bytes)


if __name__ == "__main__":
    imgs = generate_synthetic_images()
    print(f"Sample image shape: {imgs[0].shape}, dtype: {imgs[0].dtype}")
