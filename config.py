"""
config.py — Global constants and configuration for the research experiment.
AES-GCM vs ChaCha20-Poly1305 + LSB Steganography + ML Steganalysis
"""

import os

# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
RANDOM_SEED: int = 42

# ─────────────────────────────────────────────
# Cryptographic Parameters
# ─────────────────────────────────────────────
KEY_SIZE_BYTES: int = 32        # 256-bit key
NONCE_SIZE_BYTES: int = 12      # 96-bit nonce (standard for GCM & ChaCha20)
TAG_SIZE_BYTES: int = 16        # 128-bit authentication tag

# ─────────────────────────────────────────────
# Payload Sizes
# ─────────────────────────────────────────────
PAYLOAD_SIZES: dict[str, int] = {
    "1KB":  1 * 1024,       # 1024 bytes
    "5KB":  5 * 1024,       # 5120 bytes
    "10KB": 10 * 1024,      # 10240 bytes
}

# ─────────────────────────────────────────────
# Benchmark Parameters
# ─────────────────────────────────────────────
CRYPTO_BENCHMARK_ITERATIONS: int = 50

# ─────────────────────────────────────────────
# Image Parameters
# ─────────────────────────────────────────────
NUM_COVER_IMAGES: int = 200
IMAGE_SIZE: tuple[int, int] = (512, 512)   # width x height
IMAGE_CHANNELS: int = 3                    # RGB
IMAGE_FORMAT: str = "png"                  # lossless

# ─────────────────────────────────────────────
# LSB Steganography
# ─────────────────────────────────────────────
LSB_BITS: int = 1            # Number of LSBs to use per channel byte
LENGTH_HEADER_BYTES: int = 4  # 32-bit prefix storing payload byte count

# ─────────────────────────────────────────────
# Machine Learning
# ─────────────────────────────────────────────
ML_TEST_SIZE: float = 0.20
ML_CV_FOLDS: int = 5
RF_N_ESTIMATORS: int = 100
SVM_C: float = 10.0
SVM_KERNEL: str = "rbf"
SVM_GAMMA: str = "scale"

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR: str = os.path.join(BASE_DIR, "results")
COVER_DIR: str = os.path.join(RESULTS_DIR, "cover_images")
STEGO_DIR: str = os.path.join(RESULTS_DIR, "stego_images")
PLOTS_DIR: str = os.path.join(RESULTS_DIR, "plots")
CSV_DIR: str = os.path.join(RESULTS_DIR, "csv")

# Auto-create output directories
for _dir in [RESULTS_DIR, COVER_DIR, STEGO_DIR, PLOTS_DIR, CSV_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ─────────────────────────────────────────────
# Algorithm Names
# ─────────────────────────────────────────────
ALGO_AES = "AES-GCM"
ALGO_CHACHA = "ChaCha20-Poly1305"
ALGORITHMS = [ALGO_AES, ALGO_CHACHA]
