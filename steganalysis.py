"""
steganalysis.py — Statistical feature extraction + ML classifiers for steganalysis.

Binary classification task:
  • Label 0 → cover image (unmodified)
  • Label 1 → stego  image (LSB-embedded encrypted payload)

Feature Groups (~54 total features)
------------------------------------
1.  Color-channel statistics  (12)  — mean, std, skewness, kurtosis × 3 channels
2.  Histogram distribution    ( 8)  — 8-bin normalised histogram × all channels avg
3.  Shannon entropy           ( 4)  — per channel + global
4.  LSB bit distribution      ( 6)  — proportion of 0/1 bits in LSB plane × 3 ch + global
5.  Adjacent-pixel difference ( 6)  — horizontal & vertical mean diff × 3 channels
6.  Noise residual statistics ( 8)  — Gaussian residual mean, std, energy, skewness × 2
7.  Co-occurrence features    ( 8)  — contrast, correlation, energy, homogeneity (H+V)
8.  Bit-plane entropy         ( 3)  — entropy of bits 0,1,7 (LSB, next, MSB)

Classifiers
-----------
• Random Forest  — n_estimators=100, random_state=42
• SVM            — kernel=rbf, C=10, gamma=scale, scaled features
"""

import warnings
import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)
from sklearn.pipeline import Pipeline

from config import (
    RANDOM_SEED,
    ML_TEST_SIZE,
    ML_CV_FOLDS,
    RF_N_ESTIMATORS,
    SVM_C,
    SVM_KERNEL,
    SVM_GAMMA,
)

warnings.filterwarnings("ignore", category=UserWarning)


# ─────────────────────────────────────────────────────────────────────────────
# Feature Extraction
# ─────────────────────────────────────────────────────────────────────────────

def _channel_stats(channel: np.ndarray) -> np.ndarray:
    """Return [mean, std, skewness, kurtosis] for a 2-D channel."""
    flat = channel.flatten().astype(np.float64)
    return np.array([
        float(np.mean(flat)),
        float(np.std(flat)),
        float(stats.skew(flat)),
        float(stats.kurtosis(flat)),
    ])


def _histogram_features(channel: np.ndarray, bins: int = 8) -> np.ndarray:
    """Normalised histogram of pixel values [0,255]."""
    hist, _ = np.histogram(channel.flatten(), bins=bins, range=(0, 256))
    return hist.astype(np.float64) / (channel.size + 1e-9)


def _shannon_entropy(channel: np.ndarray) -> float:
    """Per-channel Shannon entropy in bits."""
    hist, _ = np.histogram(channel.flatten(), bins=256, range=(0, 256))
    prob = hist / (hist.sum() + 1e-9)
    prob = prob[prob > 0]
    return float(-np.sum(prob * np.log2(prob)))


def _lsb_distribution(channel: np.ndarray) -> np.ndarray:
    """[fraction_0_bits, fraction_1_bits] in the LSB plane."""
    lsb = channel.flatten() & 1
    n = len(lsb)
    f1 = float(lsb.sum()) / n
    f0 = 1.0 - f1
    return np.array([f0, f1])


def _adjacent_diff_stats(channel: np.ndarray) -> np.ndarray:
    """Mean and std of horizontal and vertical adjacent-pixel differences."""
    h_diff = np.abs(np.diff(channel.astype(np.float64), axis=1)).flatten()
    v_diff = np.abs(np.diff(channel.astype(np.float64), axis=0)).flatten()
    return np.array([
        float(np.mean(h_diff)), float(np.std(h_diff)),
        float(np.mean(v_diff)), float(np.std(v_diff)),
    ])


def _noise_residual_stats(img_gray: np.ndarray) -> np.ndarray:
    """
    Compute Gaussian residual (original − smoothed) statistics.
    Returns [mean, std, energy, skewness] × 2 sigma levels.
    """
    feats = []
    for sigma in (0.5, 1.0):
        smoothed = gaussian_filter(img_gray.astype(np.float64), sigma=sigma)
        residual = img_gray.astype(np.float64) - smoothed
        flat = residual.flatten()
        feats.extend([
            float(np.mean(flat)),
            float(np.std(flat)),
            float(np.mean(flat ** 2)),   # energy
            float(stats.skew(flat)),
        ])
    return np.array(feats)   # 8 features


def _cooccurrence_stats(channel: np.ndarray, quantize: int = 8) -> np.ndarray:
    """
    Simplified Gray-Level Co-Occurrence Matrix (GLCM) texture features.
    Computes horizontal and vertical co-occurrence and returns
    [contrast, correlation, energy, homogeneity] averaged over H+V.
    Uses numpy vectorized accumulation for performance on 512×512 images.
    """
    # Quantize to reduce GLCM size
    q = np.clip(channel // (256 // quantize), 0, quantize - 1).astype(np.int32)
    N = quantize
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")

    def _glcm_feats(row_idx: np.ndarray, col_idx: np.ndarray) -> np.ndarray:
        """Vectorized GLCM construction via np.add.at — O(pixels) not O(pairs)."""
        glcm = np.zeros((N, N), dtype=np.float64)
        # Flatten and accumulate in one vectorized step
        flat_idx = row_idx * N + col_idx
        counts = np.bincount(flat_idx, minlength=N * N).reshape(N, N).astype(np.float64)
        glcm = counts / (counts.sum() + 1e-9)

        contrast    = float(np.sum(glcm * (ii - jj) ** 2))
        mu_x        = float(np.sum(ii * glcm))
        mu_y        = float(np.sum(jj * glcm))
        sig_x       = float(np.sqrt(np.sum(glcm * (ii - mu_x) ** 2) + 1e-9))
        sig_y       = float(np.sqrt(np.sum(glcm * (jj - mu_y) ** 2) + 1e-9))
        correlation = float(np.sum(glcm * (ii - mu_x) * (jj - mu_y)) / (sig_x * sig_y))
        energy      = float(np.sum(glcm ** 2))
        homogeneity = float(np.sum(glcm / (1 + np.abs(ii - jj))))
        return np.array([contrast, correlation, energy, homogeneity])

    f_h = _glcm_feats(q[:, :-1].flatten(), q[:, 1:].flatten())
    f_v = _glcm_feats(q[:-1, :].flatten(), q[1:, :].flatten())
    return (f_h + f_v) / 2   # 4 features


def _bitplane_entropy(channel: np.ndarray, planes: tuple = (0, 1, 7)) -> np.ndarray:
    """Shannon entropy of specific bit planes (0=LSB, 7=MSB)."""
    feats = []
    for p in planes:
        plane = (channel >> p) & 1
        frac_1 = float(plane.mean())
        frac_0 = 1.0 - frac_1
        probs = np.array([frac_0, frac_1])
        probs = probs[probs > 0]
        ent = float(-np.sum(probs * np.log2(probs + 1e-9)))
        feats.append(ent)
    return np.array(feats)   # 3 features


# ─── Classical Steganalysis Features ─────────────────────────────────────────

def _chi_square_lsb(channel: np.ndarray) -> float:
    """
    Chi-Square LSB detection statistic.

    In natural images, even-valued and odd-valued pixel counts in every
    value-pair (2k, 2k+1) should differ (reflect image content).
    After LSB embedding with uniform random bits, these pairs tend toward
    equality, giving a small chi-square statistic.

    Returns the chi-square statistic normalised by degrees of freedom.
    A value close to 0 indicates heavy embedding; larger values → natural image.
    """
    hist, _ = np.histogram(channel.flatten(), bins=256, range=(0, 256))
    chi_sq = 0.0
    dof = 0
    for k in range(0, 255, 2):
        expected = (hist[k] + hist[k + 1]) / 2.0
        if expected > 0:
            chi_sq += (hist[k] - expected) ** 2 / expected
            chi_sq += (hist[k + 1] - expected) ** 2 / expected
            dof += 1
    return float(chi_sq / max(dof, 1))


def _lsb_pair_correlation(channel: np.ndarray) -> np.ndarray:
    """
    LSB horizontal and vertical pair correlation features.

    Natural images: neighbouring pixels are correlated, so their LSBs tend to
    match.  After random LSB embedding, adjacent LSBs become independent.

    Returns [h_match_rate, v_match_rate, h_xor_entropy, v_xor_entropy].
    """
    lsb = channel & 1

    # Horizontal
    h_a = lsb[:, :-1].flatten().astype(np.float64)
    h_b = lsb[:, 1:].flatten().astype(np.float64)
    h_match = float(np.mean(h_a == h_b))
    h_xor   = h_a.astype(np.int32) ^ h_b.astype(np.int32)
    h_xor_ent = float(np.mean(h_xor))  # mean of XOR; 0 = all same, 0.5 = random

    # Vertical
    v_a = lsb[:-1, :].flatten().astype(np.float64)
    v_b = lsb[1:, :].flatten().astype(np.float64)
    v_match = float(np.mean(v_a == v_b))
    v_xor   = v_a.astype(np.int32) ^ v_b.astype(np.int32)
    v_xor_ent = float(np.mean(v_xor))

    return np.array([h_match, v_match, h_xor_ent, v_xor_ent])


def _rs_analysis(channel: np.ndarray) -> np.ndarray:
    """
    Simplified RS (Regular-Singular) analysis features.

    Groups pixels in horizontal runs of 4. Flipping LSBs of alternating
    positions and measuring smoothness gives RS statistics.  The ratio
    Rm/(Rm + Sm) changes predictably with embedding rate.

    Returns [rm_ratio, sm_ratio, rm_ratio_neg, sm_ratio_neg, delta_rs] (5 features).
    """
    MASK = np.array([0, 1, 0, 1], dtype=np.int32)
    h, w = channel.shape
    # Trim to multiple of 4 columns
    w4 = (w // 4) * 4
    flat = channel[:, :w4].astype(np.int32).reshape(-1, 4)

    def _smoothness(block: np.ndarray) -> np.ndarray:
        """Sum of absolute differences between adjacent pixels in block."""
        return np.sum(np.abs(np.diff(block, axis=1)), axis=1)

    def _flip(block: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Flip LSB of pixels where mask==1."""
        flipped = block.copy()
        flipped[:, mask == 1] ^= 1
        return flipped

    def _neg_flip(block: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Negative flip: 0↔1, 254↔255 for mask positions."""
        flipped = block.copy()
        for col in range(4):
            if mask[col] == 1:
                v = flipped[:, col]
                flipped[:, col] = np.where(v % 2 == 0, v - 1, v + 1)
        return np.clip(flipped, 0, 255)

    s0 = _smoothness(flat)
    s1 = _smoothness(_flip(flat, MASK))
    s1n = _smoothness(_neg_flip(flat, MASK))

    R = float(np.mean(s1 > s0))
    S = float(np.mean(s1 < s0))
    Rn = float(np.mean(s1n > s0))
    Sn = float(np.mean(s1n < s0))
    delta_rs = float((R - Rn) - (S - Sn))  # estimator for embedding rate

    return np.array([R, S, Rn, Sn, delta_rs])


def _sample_pairs_features(channel: np.ndarray) -> np.ndarray:
    """
    Sample Pairs Analysis (SPA) inspired features.

    Counts transitions between (even→even), (odd→odd), (even→odd), (odd→even)
    in horizontal adjacent pixel pairs.  After LSB embedding these ratios shift.

    Returns [ee, oo, eo, oe] normalised by total pairs (4 features).
    """
    a = channel[:, :-1].flatten().astype(np.int32)
    b = channel[:, 1:].flatten().astype(np.int32)
    n = len(a)
    a_lsb = a & 1
    b_lsb = b & 1
    ee = float(np.sum((a_lsb == 0) & (b_lsb == 0))) / n
    oo = float(np.sum((a_lsb == 1) & (b_lsb == 1))) / n
    eo = float(np.sum((a_lsb == 0) & (b_lsb == 1))) / n
    oe = float(np.sum((a_lsb == 1) & (b_lsb == 0))) / n
    return np.array([ee, oo, eo, oe])


def extract_features(img: np.ndarray) -> np.ndarray:
    """
    Extract the full statistical feature vector from an image.

    Parameters
    ----------
    img : uint8 numpy array of shape (H, W, 3)  -- BGR or RGB (order irrelevant)

    Returns
    -------
    1-D float64 numpy array of ~104 features.

    Feature groups
    --------------
    1.  Color-channel stats       (12) -- mean, std, skew, kurt x3 channels
    2.  Histogram distribution    ( 8) -- 8-bin normalised histogram
    3.  Shannon entropy           ( 4) -- per channel + global
    4.  LSB bit distribution      ( 8) -- fraction 0/1 per channel + global
    5.  Adjacent-pixel difference ( 4) -- h/v mean diff + std (averaged)
    6.  Noise residual stats      ( 8) -- Gaussian residual x2 sigma
    7.  Co-occurrence matrix      ( 4) -- contrast, correlation, energy, homogeneity
    8.  Bit-plane entropy         ( 3) -- LSB, bit1, MSB
    9.  Chi-square LSB stat       ( 3) -- per channel (classical LSB detector)
    10. LSB pair correlation      (12) -- h_match, v_match, h_xor, v_xor x3 channels
    11. RS analysis               (15) -- 5 RS stats x3 channels
    12. Sample-pairs analysis     (12) -- ee, oo, eo, oe x3 channels
    """
    # Split channels
    ch = [img[:, :, c] for c in range(3)]
    gray = np.mean(img, axis=2).astype(np.uint8)

    feature_parts = []

    # 1. Color-channel statistics: mean, std, skew, kurt x 3 channels = 12
    for c in ch:
        feature_parts.append(_channel_stats(c))

    # 2. Histogram distribution: 8 bins x avg over 3 channels = 8
    hist_feats = np.zeros(8)
    for c in ch:
        hist_feats += _histogram_features(c, bins=8)
    feature_parts.append(hist_feats / 3)

    # 3. Shannon entropy: per channel + global = 4
    ent_feats = [_shannon_entropy(c) for c in ch]
    ent_feats.append(_shannon_entropy(gray))
    feature_parts.append(np.array(ent_feats))

    # 4. LSB bit distribution: fraction_0, fraction_1 x 3 ch + global = 8
    for c in ch:
        feature_parts.append(_lsb_distribution(c))
    feature_parts.append(_lsb_distribution(gray))

    # 5. Adjacent-pixel difference: h_mean, h_std, v_mean, v_std (averaged) = 4
    adj_avg = np.zeros(4)
    for c in ch:
        adj_avg += _adjacent_diff_stats(c)
    feature_parts.append(adj_avg / 3)

    # 6. Noise residual statistics: 8 features
    feature_parts.append(_noise_residual_stats(gray))

    # 7. Co-occurrence matrix: 4 features (green channel)
    feature_parts.append(_cooccurrence_stats(ch[1]))

    # 8. Bit-plane entropy: 3 features (LSB, bit1, MSB)
    feature_parts.append(_bitplane_entropy(gray))

    # ── Classical steganalysis features (highly sensitive to LSB modification) ──

    # 9. Chi-square LSB test: 3 features (one per channel)
    for c in ch:
        feature_parts.append(np.array([_chi_square_lsb(c)]))

    # 10. LSB pair correlation: 4 features x 3 channels = 12
    for c in ch:
        feature_parts.append(_lsb_pair_correlation(c))

    # 11. RS analysis: 5 features x 3 channels = 15
    for c in ch:
        feature_parts.append(_rs_analysis(c))

    # 12. Sample-pairs analysis: 4 features x 3 channels = 12
    for c in ch:
        feature_parts.append(_sample_pairs_features(c))

    vec = np.concatenate(feature_parts).astype(np.float64)

    # Replace NaN/Inf with 0 (safety net for edge cases)
    vec = np.where(np.isfinite(vec), vec, 0.0)
    return vec


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Assembly
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_matrix(
    cover_images: list[np.ndarray],
    stego_images: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build balanced feature matrix X and label vector y.

    cover → label 0
    stego → label 1

    Returns (X, y) both as numpy arrays.
    """
    assert len(cover_images) == len(stego_images), \
        "Dataset must be balanced (equal cover and stego count)"

    X_cover = np.array([extract_features(img) for img in cover_images])
    X_stego = np.array([extract_features(img) for img in stego_images])

    X = np.vstack([X_cover, X_stego])
    y = np.concatenate([
        np.zeros(len(cover_images), dtype=int),
        np.ones(len(stego_images), dtype=int),
    ])
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# Classifiers
# ─────────────────────────────────────────────────────────────────────────────

def build_rf_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )


def build_svm_pipeline() -> Pipeline:
    """SVM wrapped in a StandardScaler pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel=SVM_KERNEL,
            C=SVM_C,
            gamma=SVM_GAMMA,
            random_state=RANDOM_SEED,
        )),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_classifier(
    clf,
    X: np.ndarray,
    y: np.ndarray,
    clf_name: str,
    payload_label: str,
    algorithm_name: str,
) -> dict:
    """
    Train and evaluate *clf* using stratified 80/20 split + 5-fold CV.

    Returns a dict with all metrics and arrays for plotting.
    """
    skf = StratifiedKFold(n_splits=ML_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    # --- Cross-Validation ---
    cv_acc, cv_prec, cv_rec, cv_f1 = [], [], [], []
    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_val)
        cv_acc.append(accuracy_score(y_val, y_pred))
        cv_prec.append(precision_score(y_val, y_pred, zero_division=0))
        cv_rec.append(recall_score(y_val, y_pred, zero_division=0))
        cv_f1.append(f1_score(y_val, y_pred, zero_division=0))

    # --- Final Train/Test Split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=ML_TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    clf.fit(X_train, y_train)
    y_pred_test = clf.predict(X_test)

    acc  = accuracy_score(y_test, y_pred_test)
    prec = precision_score(y_test, y_pred_test, zero_division=0)
    rec  = recall_score(y_test, y_pred_test, zero_division=0)
    f1   = f1_score(y_test, y_pred_test, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred_test)

    return {
        "classifier":       clf_name,
        "algorithm":        algorithm_name,
        "payload_label":    payload_label,
        # Test-set metrics
        "accuracy":         acc,
        "precision":        prec,
        "recall":           rec,
        "f1_score":         f1,
        "confusion_matrix": cm.tolist(),
        # CV metrics
        "cv_acc_mean":      float(np.mean(cv_acc)),
        "cv_acc_std":       float(np.std(cv_acc)),
        "cv_prec_mean":     float(np.mean(cv_prec)),
        "cv_prec_std":      float(np.std(cv_prec)),
        "cv_rec_mean":      float(np.mean(cv_rec)),
        "cv_rec_std":       float(np.std(cv_rec)),
        "cv_f1_mean":       float(np.mean(cv_f1)),
        "cv_f1_std":        float(np.std(cv_f1)),
    }


def run_steganalysis(
    cover_images: list[np.ndarray],
    stego_images: list[np.ndarray],
    algorithm_name: str,
    payload_label: str,
) -> list[dict]:
    """
    Full steganalysis pipeline for one (algorithm, payload_size) combination.

    Returns list of result dicts (one per classifier).
    """
    print(f"    [Steganalysis] {algorithm_name} / {payload_label}  "
          f"({len(cover_images)} cover + {len(stego_images)} stego)")

    X, y = build_feature_matrix(cover_images, stego_images)
    print(f"      Feature vector size: {X.shape[1]} features per image")

    results = []

    # Random Forest
    rf = build_rf_classifier()
    rf_result = evaluate_classifier(rf, X, y, "Random Forest", payload_label, algorithm_name)
    results.append(rf_result)
    print(f"      RF   → acc={rf_result['accuracy']:.4f}  "
          f"f1={rf_result['f1_score']:.4f}  "
          f"cv_acc={rf_result['cv_acc_mean']:.4f}±{rf_result['cv_acc_std']:.4f}")

    # SVM
    svm = build_svm_pipeline()
    svm_result = evaluate_classifier(svm, X, y, "SVM", payload_label, algorithm_name)
    results.append(svm_result)
    print(f"      SVM  → acc={svm_result['accuracy']:.4f}  "
          f"f1={svm_result['f1_score']:.4f}  "
          f"cv_acc={svm_result['cv_acc_mean']:.4f}±{svm_result['cv_acc_std']:.4f}")

    return results
