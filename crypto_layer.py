"""
crypto_layer.py — AES-GCM and ChaCha20-Poly1305 cryptographic pipelines.

Both pipelines use:
  • 256-bit (32 byte) keys
  • 96-bit (12 byte) fresh nonces per operation
  • 128-bit (16 byte) authentication tags

Payload assembly for steganography: nonce ‖ ciphertext ‖ tag
Total overhead per encrypted message: 12 + 16 = 28 bytes extra.

Uses cryptography v41.0.3 primitives only.
"""

import os
import time
import statistics
from dataclasses import dataclass, field

from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.exceptions import InvalidTag

from config import (
    KEY_SIZE_BYTES,
    NONCE_SIZE_BYTES,
    TAG_SIZE_BYTES,
    CRYPTO_BENCHMARK_ITERATIONS,
    ALGO_AES,
    ALGO_CHACHA,
)


# ─────────────────────────────────────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EncryptionResult:
    nonce: bytes
    ciphertext: bytes          # includes embedded tag (cryptography lib appends tag)
    tag: bytes                 # extracted 16-byte tag (last 16 bytes of ciphertext)
    payload: bytes             # nonce + raw_ciphertext + tag — ready for LSB embed
    encryption_time_s: float   # wall-clock seconds for this single operation


@dataclass
class BenchmarkResult:
    algorithm: str
    payload_size_bytes: int
    iterations: int
    enc_times: list[float] = field(default_factory=list)
    dec_times: list[float] = field(default_factory=list)

    @property
    def mean_enc_ms(self) -> float:
        return statistics.mean(self.enc_times) * 1000

    @property
    def std_enc_ms(self) -> float:
        return statistics.stdev(self.enc_times) * 1000 if len(self.enc_times) > 1 else 0.0

    @property
    def mean_dec_ms(self) -> float:
        return statistics.mean(self.dec_times) * 1000

    @property
    def std_dec_ms(self) -> float:
        return statistics.stdev(self.dec_times) * 1000 if len(self.dec_times) > 1 else 0.0

    @property
    def throughput_enc_mbps(self) -> float:
        """Throughput in MB/s during encryption."""
        mean_s = statistics.mean(self.enc_times)
        return (self.payload_size_bytes / (1024 * 1024)) / mean_s if mean_s > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Key Generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_key(size: int = KEY_SIZE_BYTES) -> bytes:
    """Generate a cryptographically secure random key."""
    return os.urandom(size)


def generate_nonce(size: int = NONCE_SIZE_BYTES) -> bytes:
    """Generate a cryptographically secure random nonce."""
    return os.urandom(size)


# ─────────────────────────────────────────────────────────────────────────────
# AES-GCM Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def aes_gcm_encrypt(key: bytes, plaintext: bytes, aad: bytes | None = None) -> EncryptionResult:
    """
    Encrypt *plaintext* with AES-256-GCM.

    The cryptography library appends the 16-byte tag to the ciphertext.
    We split it out so the payload struct is: nonce ‖ ciphertext ‖ tag.
    """
    assert len(key) == KEY_SIZE_BYTES, f"Key must be {KEY_SIZE_BYTES} bytes"
    aesgcm = AESGCM(key)
    nonce = generate_nonce()

    t0 = time.perf_counter()
    combined = aesgcm.encrypt(nonce, plaintext, aad)   # ciphertext + 16-byte tag
    enc_time = time.perf_counter() - t0

    raw_ct = combined[:-TAG_SIZE_BYTES]
    tag = combined[-TAG_SIZE_BYTES:]
    payload = nonce + raw_ct + tag

    return EncryptionResult(
        nonce=nonce,
        ciphertext=raw_ct,
        tag=tag,
        payload=payload,
        encryption_time_s=enc_time,
    )


def aes_gcm_decrypt(key: bytes, nonce: bytes, ciphertext: bytes,
                    tag: bytes, aad: bytes | None = None) -> bytes:
    """
    Decrypt AES-256-GCM ciphertext. Raises ``InvalidTag`` on integrity failure.
    """
    aesgcm = AESGCM(key)
    combined = ciphertext + tag    # re-attach tag for cryptography lib
    return aesgcm.decrypt(nonce, combined, aad)


# ─────────────────────────────────────────────────────────────────────────────
# ChaCha20-Poly1305 Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def chacha20_encrypt(key: bytes, plaintext: bytes, aad: bytes | None = None) -> EncryptionResult:
    """
    Encrypt *plaintext* with ChaCha20-Poly1305.

    Same payload layout as AES: nonce ‖ ciphertext ‖ tag.
    """
    assert len(key) == KEY_SIZE_BYTES, f"Key must be {KEY_SIZE_BYTES} bytes"
    chacha = ChaCha20Poly1305(key)
    nonce = generate_nonce()

    t0 = time.perf_counter()
    combined = chacha.encrypt(nonce, plaintext, aad)   # ciphertext + 16-byte tag
    enc_time = time.perf_counter() - t0

    raw_ct = combined[:-TAG_SIZE_BYTES]
    tag = combined[-TAG_SIZE_BYTES:]
    payload = nonce + raw_ct + tag

    return EncryptionResult(
        nonce=nonce,
        ciphertext=raw_ct,
        tag=tag,
        payload=payload,
        encryption_time_s=enc_time,
    )


def chacha20_decrypt(key: bytes, nonce: bytes, ciphertext: bytes,
                     tag: bytes, aad: bytes | None = None) -> bytes:
    """
    Decrypt ChaCha20-Poly1305 ciphertext. Raises ``InvalidTag`` on integrity failure.
    """
    chacha = ChaCha20Poly1305(key)
    combined = ciphertext + tag
    return chacha.decrypt(nonce, combined, aad)


# ─────────────────────────────────────────────────────────────────────────────
# Payload Parser (for extraction)
# ─────────────────────────────────────────────────────────────────────────────

def parse_payload(payload: bytes) -> tuple[bytes, bytes, bytes]:
    """
    Decompose a raw payload back into (nonce, ciphertext, tag).

    Layout: nonce[12] ‖ ciphertext[N] ‖ tag[16]
    """
    nonce = payload[:NONCE_SIZE_BYTES]
    tag = payload[-TAG_SIZE_BYTES:]
    ciphertext = payload[NONCE_SIZE_BYTES:-TAG_SIZE_BYTES]
    return nonce, ciphertext, tag


# ─────────────────────────────────────────────────────────────────────────────
# Benchmarking
# ─────────────────────────────────────────────────────────────────────────────

def _encrypt_fn(algorithm: str, key: bytes, plaintext: bytes) -> EncryptionResult:
    if algorithm == ALGO_AES:
        return aes_gcm_encrypt(key, plaintext)
    elif algorithm == ALGO_CHACHA:
        return chacha20_encrypt(key, plaintext)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def _decrypt_fn(algorithm: str, key: bytes, result: EncryptionResult) -> bytes:
    if algorithm == ALGO_AES:
        return aes_gcm_decrypt(key, result.nonce, result.ciphertext, result.tag)
    elif algorithm == ALGO_CHACHA:
        return chacha20_decrypt(key, result.nonce, result.ciphertext, result.tag)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def benchmark_crypto(
    algorithm: str,
    plaintext: bytes,
    n_iter: int = CRYPTO_BENCHMARK_ITERATIONS,
) -> BenchmarkResult:
    """
    Benchmark encryption and decryption of *plaintext* for *n_iter* iterations.

    A fresh key is generated once per benchmark run; a fresh nonce is
    generated inside each encrypt call (as required for AEAD security).
    """
    key = generate_key()
    result = BenchmarkResult(
        algorithm=algorithm,
        payload_size_bytes=len(plaintext),
        iterations=n_iter,
    )

    for _ in range(n_iter):
        # --- Encryption ---
        enc_result = _encrypt_fn(algorithm, key, plaintext)
        result.enc_times.append(enc_result.encryption_time_s)

        # --- Decryption ---
        t0 = time.perf_counter()
        _decrypt_fn(algorithm, key, enc_result)
        result.dec_times.append(time.perf_counter() - t0)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Integrity Validation
# ─────────────────────────────────────────────────────────────────────────────

def validate_integrity(algorithm: str) -> bool:
    """
    Verify that ANY modification to ciphertext or tag causes decryption failure.

    Returns True if the library correctly raises InvalidTag; raises
    AssertionError otherwise (which would indicate a serious library bug).
    """
    key = generate_key()
    plaintext = b"integrity-test-payload-1234567890"

    result = _encrypt_fn(algorithm, key, plaintext)

    # Test 1: flip one bit in the middle of the ciphertext
    if result.ciphertext:
        tampered_ct = bytearray(result.ciphertext)
        tampered_ct[len(tampered_ct) // 2] ^= 0xFF
        try:
            _decrypt_fn(algorithm, key,
                        EncryptionResult(result.nonce, bytes(tampered_ct),
                                         result.tag, b"", 0.0))
            return False   # Should not reach here
        except InvalidTag:
            pass   # Expected

    # Test 2: flip one byte in the tag
    tampered_tag = bytearray(result.tag)
    tampered_tag[0] ^= 0xFF
    try:
        _decrypt_fn(algorithm, key,
                    EncryptionResult(result.nonce, result.ciphertext,
                                     bytes(tampered_tag), b"", 0.0))
        return False   # Should not reach here
    except InvalidTag:
        pass   # Expected

    return True


if __name__ == "__main__":
    print("=== Crypto Layer Self-Test ===")
    for algo in [ALGO_AES, ALGO_CHACHA]:
        ok = validate_integrity(algo)
        print(f"  {algo} integrity validation: {'PASS ✓' if ok else 'FAIL ✗'}")

    plaintext = b"A" * 1024
    for algo in [ALGO_AES, ALGO_CHACHA]:
        r = benchmark_crypto(algo, plaintext, n_iter=10)
        print(f"  {algo}: enc={r.mean_enc_ms:.3f}ms ± {r.std_enc_ms:.3f}ms  "
              f"dec={r.mean_dec_ms:.3f}ms ± {r.std_dec_ms:.3f}ms")
