"""
stego_layer.py — Sequential LSB steganography (embed & extract).

Protocol
--------
The payload bytes are prefixed with a 4-byte big-endian length header before
embedding so the extractor knows exactly how many bits to read:

    [ length_header (4 bytes) | nonce (12 bytes) | ciphertext (N bytes) | tag (16 bytes) ]

One bit is written into the LSB of each channel byte sequentially:
    pixel[0] B-channel LSB → bit 0
    pixel[0] G-channel LSB → bit 1
    pixel[0] R-channel LSB → bit 2
    pixel[1] B-channel LSB → bit 3
    ...

Capacity: floor(H × W × channels / 8) bytes total usable space.
"""

import time
import struct
import numpy as np
import cv2
import os

from config import (
    LSB_BITS,
    LENGTH_HEADER_BYTES,
    IMAGE_CHANNELS,
    STEGO_DIR,
    IMAGE_FORMAT,
)
from metrics import compute_all_metrics


# ─────────────────────────────────────────────────────────────────────────────
# Capacity Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_capacity_bytes(image: np.ndarray) -> int:
    """
    Maximum number of *data* bytes that can be hidden in *image*.
    The 4-byte length header is accounted for separately.
    """
    h, w, c = image.shape
    total_bits = h * w * c * LSB_BITS
    return (total_bits // 8) - LENGTH_HEADER_BYTES


# ─────────────────────────────────────────────────────────────────────────────
# Low-level Bit I/O
# ─────────────────────────────────────────────────────────────────────────────

def _bytes_to_bits(data: bytes) -> np.ndarray:
    """Convert bytes → 1-D uint8 array of 0/1 bits (MSB-first)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    bits = np.unpackbits(arr)   # MSB-first
    return bits


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    """Convert 1-D 0/1 array → bytes (MSB-first packing)."""
    # Pad to multiple of 8 if needed
    pad = (8 - len(bits) % 8) % 8
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    return np.packbits(bits).tobytes()


# ─────────────────────────────────────────────────────────────────────────────
# Embedding
# ─────────────────────────────────────────────────────────────────────────────

def lsb_embed(cover: np.ndarray, payload: bytes) -> np.ndarray | None:
    """
    Embed *payload* into *cover* using sequential 1-bit LSB substitution.

    Returns
    -------
    stego image (numpy array same shape/dtype as cover), or
    None if payload exceeds image capacity (capacity check failure).
    """
    capacity = get_capacity_bytes(cover)
    if len(payload) > capacity:
        return None  # Reject: insufficient capacity

    # Prepend 4-byte big-endian length header
    header = struct.pack(">I", len(payload))
    data = header + payload

    bits = _bytes_to_bits(data)
    stego = cover.copy()

    # Flatten to 1-D channel array for sequential indexing
    flat = stego.flatten()

    # Embed: clear LSB and write new bit
    flat[: len(bits)] = (flat[: len(bits)] & 0xFE) | bits
    stego = flat.reshape(cover.shape)

    return stego


# ─────────────────────────────────────────────────────────────────────────────
# Extraction
# ─────────────────────────────────────────────────────────────────────────────

def lsb_extract(stego: np.ndarray) -> bytes | None:
    """
    Extract the hidden payload from a stego image.

    Reads the 4-byte length header first, then extracts exactly that many
    payload bytes.  Returns None if the header encodes an impossible length.
    """
    flat = stego.flatten()
    total_pixels = len(flat)

    # --- Read length header (32 bits) ---
    header_bits_count = LENGTH_HEADER_BYTES * 8
    if total_pixels < header_bits_count:
        return None

    header_bits = flat[:header_bits_count] & 1
    header_bytes = _bits_to_bytes(header_bits)
    payload_len = struct.unpack(">I", header_bytes)[0]

    # Sanity check
    capacity = (total_pixels // 8) - LENGTH_HEADER_BYTES
    if payload_len > capacity or payload_len == 0:
        return None

    # --- Read payload bits ---
    payload_bits_count = payload_len * 8
    start = header_bits_count
    end = start + payload_bits_count
    if end > total_pixels:
        return None

    payload_bits = flat[start:end] & 1
    return _bits_to_bytes(payload_bits)[:payload_len]


# ─────────────────────────────────────────────────────────────────────────────
# Timed Embed + Extract + Metrics
# ─────────────────────────────────────────────────────────────────────────────

def embed_and_measure(
    cover: np.ndarray,
    payload: bytes,
    image_id: int,
    algorithm_name: str,
    payload_label: str,
    save: bool = True,
) -> dict | None:
    """
    Embed *payload* into *cover*, measure timing and image quality metrics.

    Returns
    -------
    dict with keys:
        image_id, algorithm, payload_size, feasible,
        embed_time_ms, extract_time_ms,
        mse, psnr, ssim,
        extraction_success
    or None if capacity is insufficient.
    """
    capacity = get_capacity_bytes(cover)
    feasible = len(payload) <= capacity

    if not feasible:
        return {
            "image_id": image_id,
            "algorithm": algorithm_name,
            "payload_label": payload_label,
            "payload_size": len(payload),
            "feasible": False,
            "embed_time_ms": None,
            "extract_time_ms": None,
            "mse": None,
            "psnr": None,
            "ssim": None,
            "extraction_success": False,
        }

    # --- Embedding ---
    t0 = time.perf_counter()
    stego = lsb_embed(cover, payload)
    embed_time = (time.perf_counter() - t0) * 1000  # ms

    if stego is None:
        return None   # Should not happen after feasibility check

    # --- Extraction ---
    t1 = time.perf_counter()
    extracted = lsb_extract(stego)
    extract_time = (time.perf_counter() - t1) * 1000  # ms

    extraction_ok = extracted == payload

    # --- Image quality ---
    q = compute_all_metrics(cover, stego)

    # --- Save stego image ---
    if save:
        fname = f"stego_{image_id:03d}_{algorithm_name.replace(' ', '_')}_{payload_label}.{IMAGE_FORMAT}"
        cv2.imwrite(os.path.join(STEGO_DIR, fname), stego)

    return {
        "image_id": image_id,
        "algorithm": algorithm_name,
        "payload_label": payload_label,
        "payload_size": len(payload),
        "feasible": True,
        "embed_time_ms": embed_time,
        "extract_time_ms": extract_time,
        "mse": q["mse"],
        "psnr": q["psnr"],
        "ssim": q["ssim"],
        "extraction_success": extraction_ok,
    }


if __name__ == "__main__":
    import numpy as np
    rng = np.random.default_rng(42)
    cover = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    payload = bytes(rng.integers(0, 256, 1024, dtype=np.uint8).tolist())

    print(f"Cover capacity: {get_capacity_bytes(cover)} bytes")
    stego = lsb_embed(cover, payload)
    assert stego is not None, "Embedding failed"
    extracted = lsb_extract(stego)
    print(f"Extraction match: {extracted == payload}")
    print(f"Payload size: {len(payload)} bytes")
