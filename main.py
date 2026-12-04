"""
main.py — Orchestrator for the AES-GCM vs ChaCha20-Poly1305 + LSB Steganography
          + ML Steganalysis research experiment.

Execution Flow
--------------
1.  Generate 50 synthetic cover images (512×512 PNG)
2.  For each payload size [1KB, 5KB, 10KB]:
    a. Benchmark AES-GCM and ChaCha20-Poly1305 (50 iterations each)
    b. Validate integrity of both algorithms
    c. Encrypt payload with both algorithms
    d. Embed encrypted payloads into all 50 cover images (LSB)
    e. Compute image quality metrics (MSE, PSNR, SSIM)
    f. Extract and decrypt — verify round-trip correctness
3.  Run ML steganalysis for each (algorithm × payload size):
    a. Build balanced dataset (50 cover + 50 stego)
    b. Extract ~54 statistical features per image
    c. Train RF and SVM with 5-fold CV
    d. Evaluate on 20% test split
4.  Save CSV reports + PNG plots + console summaries

Usage
-----
    python main.py

Environment
-----------
    Python ≥ 3.10
    See requirements.txt for library versions
"""

import sys
import time
import numpy as np

# Force UTF-8 output on Windows (avoids UnicodeEncodeError with cp1252)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Project modules ──────────────────────────────────────────────────────────
from config import (
    RANDOM_SEED,
    PAYLOAD_SIZES,
    CRYPTO_BENCHMARK_ITERATIONS,
    ALGORITHMS,
    ALGO_AES,
    ALGO_CHACHA,
    RESULTS_DIR,
)
from dataset import generate_synthetic_images, generate_random_plaintext
from crypto_layer import (
    generate_key,
    aes_gcm_encrypt,
    aes_gcm_decrypt,
    chacha20_encrypt,
    chacha20_decrypt,
    parse_payload,
    benchmark_crypto,
    validate_integrity,
)
from stego_layer import embed_and_measure, get_capacity_bytes
from steganalysis import run_steganalysis
from visualizer import generate_all_outputs


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _header(title: str) -> None:
    width = 68
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"{'=' * width}")


def _check_python_version() -> None:
    if sys.version_info < (3, 10):
        raise RuntimeError(
            f"Python 3.10+ required. Current: {sys.version_info.major}.{sys.version_info.minor}"
        )


def _encrypt_payload(algorithm: str, key: bytes, plaintext: bytes) -> bytes:
    """Encrypt plaintext and return assembled payload (nonce+ct+tag)."""
    if algorithm == ALGO_AES:
        result = aes_gcm_encrypt(key, plaintext)
    else:
        result = chacha20_encrypt(key, plaintext)
    return result.payload


def _decrypt_payload(algorithm: str, key: bytes, payload: bytes) -> bytes:
    """Parse assembled payload and decrypt it."""
    nonce, ciphertext, tag = parse_payload(payload)
    if algorithm == ALGO_AES:
        return aes_gcm_decrypt(key, nonce, ciphertext, tag)
    else:
        return chacha20_decrypt(key, nonce, ciphertext, tag)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1: Dataset
# ─────────────────────────────────────────────────────────────────────────────

def phase_dataset() -> list[np.ndarray]:
    _header("PHASE 1 — SYNTHETIC DATASET GENERATION")
    cover_images = generate_synthetic_images()

    # Report capacity of the smallest image (all are the same size here)
    cap = get_capacity_bytes(cover_images[0])
    print(f"  Cover image capacity: {cap} bytes  ({cap / 1024:.1f} KB)")
    return cover_images


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2: Cryptographic Benchmarks + Integrity Validation
# ─────────────────────────────────────────────────────────────────────────────

def phase_crypto(
    cover_images: list[np.ndarray],
) -> tuple[list[dict], dict[str, dict[str, dict]]]:
    """
    Returns
    -------
    benchmark_rows : list of dicts for CSV/plots
    payloads       : {payload_label: {algorithm: (key, encrypted_payload_bytes)}}
    """
    _header("PHASE 2 — CRYPTOGRAPHIC BENCHMARKS & INTEGRITY VALIDATION")

    # ── Integrity validation ──────────────────────────────────────────────
    print("\n  [Integrity Validation]")
    for algo in ALGORITHMS:
        ok = validate_integrity(algo)
        status = "PASS [OK]" if ok else "FAIL [ERROR]"
        print(f"    {algo}: {status}")
        assert ok, f"Integrity validation FAILED for {algo}"

    benchmark_rows: list[dict] = []
    payloads: dict[str, dict[str, dict]] = {}

    for pl_label, pl_bytes in PAYLOAD_SIZES.items():
        print(f"\n  [Payload: {pl_label} = {pl_bytes} bytes]")
        payloads[pl_label] = {}

        # Generate deterministic plaintext for reproducibility
        plaintext = generate_random_plaintext(pl_bytes, seed=RANDOM_SEED + hash(pl_label) % 1000)

        for algo in ALGORITHMS:
            # ── Benchmark ────────────────────────────────────────────────
            print(f"    Benchmarking {algo}  ({CRYPTO_BENCHMARK_ITERATIONS} iterations)…", end=" ", flush=True)
            bm = benchmark_crypto(algo, plaintext, n_iter=CRYPTO_BENCHMARK_ITERATIONS)
            print(f"enc={bm.mean_enc_ms:.3f}ms  dec={bm.mean_dec_ms:.3f}ms  "
                  f"thr={bm.throughput_enc_mbps:.2f} MB/s")

            benchmark_rows.append({
                "algorithm":          algo,
                "payload_label":      pl_label,
                "payload_size_bytes": pl_bytes,
                "iterations":         CRYPTO_BENCHMARK_ITERATIONS,
                "mean_enc_ms":        bm.mean_enc_ms,
                "std_enc_ms":         bm.std_enc_ms,
                "mean_dec_ms":        bm.mean_dec_ms,
                "std_dec_ms":         bm.std_dec_ms,
                "throughput_enc_mbps": bm.throughput_enc_mbps,
            })

            # ── Produce one encrypted payload for steganography ───────────
            key = generate_key()
            enc_payload = _encrypt_payload(algo, key, plaintext)
            payloads[pl_label][algo] = {
                "key": key,
                "plaintext": plaintext,
                "enc_payload": enc_payload,
                "payload_size": len(enc_payload),
            }
            print(f"    {algo} payload for embedding: {len(enc_payload)} bytes "
                  f"({len(enc_payload)/1024:.2f} KB)")

    return benchmark_rows, payloads


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3: LSB Steganography
# ─────────────────────────────────────────────────────────────────────────────

def phase_stego(
    cover_images: list[np.ndarray],
    payloads: dict[str, dict[str, dict]],
) -> tuple[list[dict], dict[str, dict[str, list[np.ndarray]]]]:
    """
    Returns
    -------
    stego_rows   : flat list of per-image metric dicts
    stego_images : {payload_label: {algorithm: [stego_img, ...]}}
    """
    _header("PHASE 3 — LSB STEGANOGRAPHY (EMBED + EXTRACT + QUALITY)")

    stego_rows: list[dict] = []
    stego_images: dict[str, dict[str, list]] = {}

    for pl_label, algo_data in payloads.items():
        print(f"\n  [Payload size: {pl_label}]")
        stego_images[pl_label] = {}

        for algo in ALGORITHMS:
            info        = algo_data[algo]
            enc_payload = info["enc_payload"]
            key         = info["key"]
            plaintext   = info["plaintext"]
            print(f"\n    {algo} → embedding {len(enc_payload)} bytes into "
                  f"{len(cover_images)} images…")

            imgs_stego: list[np.ndarray] = []
            success_count = 0
            infeasible_count = 0

            for i, cover in enumerate(cover_images):
                result = embed_and_measure(
                    cover, enc_payload, i, algo, pl_label, save=True
                )
                if result is None:
                    continue

                stego_rows.append(result)

                if not result["feasible"]:
                    infeasible_count += 1
                    continue

                # Reconstruct stego image for ML use
                from stego_layer import lsb_embed, lsb_extract
                stego = lsb_embed(cover, enc_payload)
                assert stego is not None
                imgs_stego.append(stego)

                # Verify round-trip decryption
                extracted = lsb_extract(stego)
                assert extracted == enc_payload, f"Extraction mismatch at image {i}"

                decrypted = _decrypt_payload(algo, key, extracted)
                assert decrypted == plaintext, f"Decryption mismatch at image {i}"

                success_count += 1

            stego_images[pl_label][algo] = imgs_stego
            psnr_vals = [r["psnr"] for r in stego_rows
                         if r["algorithm"] == algo and r["payload_label"] == pl_label
                         and r.get("psnr") is not None]
            ssim_vals = [r["ssim"] for r in stego_rows
                         if r["algorithm"] == algo and r["payload_label"] == pl_label
                         and r.get("ssim") is not None]

            print(f"    [OK] {success_count} successful  |  "
                  f"{infeasible_count} rejected (capacity)")
            if psnr_vals:
                print(f"    PSNR: {np.mean(psnr_vals):.2f} ± {np.std(psnr_vals):.2f} dB  "
                      f"| SSIM: {np.mean(ssim_vals):.6f} ± {np.std(ssim_vals):.6f}")
                if pl_label == "1KB":
                    assert np.mean(psnr_vals) > 50, \
                        f"PSNR assertion failed: {np.mean(psnr_vals):.2f} dB < 50 dB"
                    print(f"    [OK] PSNR > 50 dB assertion PASSED for {pl_label}")

    return stego_rows, stego_images


# ─────────────────────────────────────────────────────────────────────────────
# Phase 4: ML Steganalysis
# ─────────────────────────────────────────────────────────────────────────────

def phase_steganalysis(
    cover_images: list[np.ndarray],
    stego_images: dict[str, dict[str, list[np.ndarray]]],
) -> list[dict]:
    _header("PHASE 4 — MACHINE LEARNING STEGANALYSIS")

    all_results: list[dict] = []

    for pl_label in PAYLOAD_SIZES.keys():
        print(f"\n  ── Payload: {pl_label} ──")
        for algo in ALGORITHMS:
            stego_imgs = stego_images.get(pl_label, {}).get(algo, [])
            if len(stego_imgs) == 0:
                print(f"    [SKIP] No stego images for {algo} / {pl_label} -- skipping")
                continue

            # Balance dataset: take min(cover, stego) from each
            n = min(len(cover_images), len(stego_imgs))
            results = run_steganalysis(
                cover_images[:n],
                stego_imgs[:n],
                algorithm_name=algo,
                payload_label=pl_label,
            )
            all_results.extend(results)

    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    _check_python_version()
    t_start = time.perf_counter()

    sep = "#" * 68
    print(f"\n{sep}")
    print("  AES-GCM vs ChaCha20-Poly1305 | LSB Steganography | ML Steganalysis")
    print("  Research Experiment --- Python " +
          f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    print(sep)
    print(f"  Results directory: {RESULTS_DIR}")
    print(f"  Random seed: {RANDOM_SEED}")

    # ── Phase 1: Dataset ─────────────────────────────────────────────────────
    cover_images = phase_dataset()

    # ── Phase 2: Cryptography ────────────────────────────────────────────────
    benchmark_rows, payloads = phase_crypto(cover_images)

    # ── Phase 3: Steganography ───────────────────────────────────────────────
    stego_rows, stego_images = phase_stego(cover_images, payloads)

    # ── Phase 4: Steganalysis ────────────────────────────────────────────────
    steganalysis_results = phase_steganalysis(cover_images, stego_images)

    # ── Output Generation ────────────────────────────────────────────────────
    generate_all_outputs(benchmark_rows, stego_rows, steganalysis_results)

    elapsed = time.perf_counter() - t_start
    sep = "#" * 68
    print(f"\n{sep}")
    print(f"  [DONE] Experiment complete in {elapsed:.1f} seconds ({elapsed / 60:.1f} minutes)")
    print(f"  [OUT]  All results saved to: {RESULTS_DIR}")
    print(f"{sep}\n")


if __name__ == "__main__":
    main()
