"""
metrics.py — Image quality metrics for evaluating stego vs cover images.

Implements:
  • MSE   — Mean Squared Error
  • PSNR  — Peak Signal-to-Noise Ratio  (dB)
  • SSIM  — Structural Similarity Index (via scikit-image)

All functions accept uint8 BGR/RGB numpy arrays of shape (H, W, 3).
"""

import numpy as np
from skimage.metrics import structural_similarity as _ssim


# ─────────────────────────────────────────────────────────────────────────────
# MSE
# ─────────────────────────────────────────────────────────────────────────────

def compute_mse(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Mean Squared Error between two images.

    MSE = (1 / N) * Σ (img1[i] - img2[i])²

    Returns 0.0 if images are identical (which gives infinite PSNR).
    """
    assert img1.shape == img2.shape, "Images must have the same shape"
    diff = img1.astype(np.float64) - img2.astype(np.float64)
    return float(np.mean(diff ** 2))


# ─────────────────────────────────────────────────────────────────────────────
# PSNR
# ─────────────────────────────────────────────────────────────────────────────

def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Peak Signal-to-Noise Ratio in decibels.

    PSNR = 10 * log10(MAX² / MSE)
    MAX  = 255 for uint8 images.

    Returns float('inf') when MSE == 0 (identical images).
    """
    mse = compute_mse(img1, img2)
    if mse == 0.0:
        return float("inf")
    max_pixel = 255.0
    return float(10.0 * np.log10((max_pixel ** 2) / mse))


# ─────────────────────────────────────────────────────────────────────────────
# SSIM
# ─────────────────────────────────────────────────────────────────────────────

def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Structural Similarity Index (SSIM) using scikit-image.

    Operates on the full multichannel image (channel_axis=-1).
    Returns a value in [-1, 1] where 1 = identical.
    """
    assert img1.shape == img2.shape, "Images must have the same shape"
    img1_f = img1.astype(np.float64)
    img2_f = img2.astype(np.float64)
    score, _ = _ssim(
        img1_f, img2_f,
        data_range=255.0,
        channel_axis=-1,
        full=True,
    )
    return float(score)


# ─────────────────────────────────────────────────────────────────────────────
# Combined
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_metrics(cover: np.ndarray, stego: np.ndarray) -> dict[str, float]:
    """
    Compute MSE, PSNR, and SSIM in one call.

    Returns
    -------
    dict with keys: 'mse', 'psnr', 'ssim'
    """
    mse = compute_mse(cover, stego)
    psnr = compute_psnr(cover, stego) if mse > 0 else float("inf")
    ssim = compute_ssim(cover, stego)
    return {"mse": mse, "psnr": psnr, "ssim": ssim}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    cover = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    stego = cover.copy()
    # Simulate 1 LSB flip in ~10% of pixels
    mask = rng.random((512, 512, 3)) < 0.1
    stego[mask] = stego[mask] ^ 1

    m = compute_all_metrics(cover, stego)
    print(f"MSE={m['mse']:.4f}  PSNR={m['psnr']:.2f} dB  SSIM={m['ssim']:.6f}")
