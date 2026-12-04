"""
visualizer.py — Generate CSV reports and matplotlib plots from experiment results.

Output files
------------
results/csv/
    metrics_crypto.csv          — Crypto benchmark timing results
    metrics_stego.csv           — LSB stego quality & timing results
    metrics_steganalysis.csv    — ML classifier accuracy results

results/plots/
    plot_crypto_performance.png — Grouped bar chart: enc/dec time AES vs ChaCha20
    plot_stego_quality.png      — Line plots: PSNR & SSIM vs payload size
    plot_steganalysis.png       — Grouped bar chart: accuracy per classifier & payload
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from config import (
    PLOTS_DIR,
    CSV_DIR,
    ALGO_AES,
    ALGO_CHACHA,
    ALGORITHMS,
)

# ─────────────────────────────────────────────────────────────────────────────
# Color palette
# ─────────────────────────────────────────────────────────────────────────────

COLORS = {
    ALGO_AES:     "#4E79A7",   # Steel blue
    ALGO_CHACHA:  "#F28E2B",   # Orange
    "RF":         "#59A14F",   # Green
    "SVM":        "#E15759",   # Red
    "PSNR":       "#76B7B2",   # Teal
    "SSIM":       "#EDC948",   # Gold
}

PAYLOAD_LABELS = ["1KB", "5KB", "10KB"]


# ─────────────────────────────────────────────────────────────────────────────
# CSV Writers
# ─────────────────────────────────────────────────────────────────────────────

def save_crypto_csv(benchmark_results: list[dict]) -> str:
    path = os.path.join(CSV_DIR, "metrics_crypto.csv")
    fieldnames = [
        "algorithm", "payload_label", "payload_size_bytes", "iterations",
        "mean_enc_ms", "std_enc_ms", "mean_dec_ms", "std_dec_ms",
        "throughput_enc_mbps",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in benchmark_results:
            writer.writerow(row)
    print(f"  ✓ Crypto CSV saved → {path}")
    return path


def save_stego_csv(stego_results: list[dict]) -> str:
    path = os.path.join(CSV_DIR, "metrics_stego.csv")
    fieldnames = [
        "image_id", "algorithm", "payload_label", "payload_size",
        "feasible", "embed_time_ms", "extract_time_ms",
        "mse", "psnr", "ssim", "extraction_success",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in stego_results:
            writer.writerow(row)
    print(f"  ✓ Stego CSV saved  → {path}")
    return path


def save_steganalysis_csv(steganalysis_results: list[dict]) -> str:
    path = os.path.join(CSV_DIR, "metrics_steganalysis.csv")
    fieldnames = [
        "classifier", "algorithm", "payload_label",
        "accuracy", "precision", "recall", "f1_score",
        "cv_acc_mean", "cv_acc_std",
        "cv_prec_mean", "cv_prec_std",
        "cv_rec_mean", "cv_rec_std",
        "cv_f1_mean", "cv_f1_std",
        "confusion_matrix",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in steganalysis_results:
            writer.writerow(row)
    print(f"  ✓ Steganalysis CSV → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1: Crypto Performance
# ─────────────────────────────────────────────────────────────────────────────

def plot_crypto_performance(benchmark_results: list[dict]) -> str:
    """
    Grouped bar chart comparing AES-GCM vs ChaCha20-Poly1305 encryption and
    decryption times across payload sizes.
    """
    payload_labels = PAYLOAD_LABELS
    n = len(payload_labels)
    bar_w = 0.2
    x = np.arange(n)

    # Organise data
    data: dict[str, dict[str, dict]] = {
        "enc": {ALGO_AES: {}, ALGO_CHACHA: {}},
        "dec": {ALGO_AES: {}, ALGO_CHACHA: {}},
    }
    for row in benchmark_results:
        algo = row["algorithm"]
        pl   = row["payload_label"]
        data["enc"][algo][pl] = (row["mean_enc_ms"], row["std_enc_ms"])
        data["dec"][algo][pl] = (row["mean_dec_ms"], row["std_dec_ms"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Cryptographic Performance: AES-GCM vs ChaCha20-Poly1305",
                 fontsize=14, fontweight="bold", y=1.02)

    for ax, op, title in zip(axes, ["enc", "dec"],
                              ["Encryption Time (ms)", "Decryption Time (ms)"]):
        for k, (algo, offset) in enumerate(zip(ALGORITHMS, [-0.5, 0.5])):
            means = [data[op][algo].get(pl, (0, 0))[0] for pl in payload_labels]
            stds  = [data[op][algo].get(pl, (0, 0))[1] for pl in payload_labels]
            bars = ax.bar(
                x + offset * bar_w, means, bar_w * 0.9,
                yerr=stds, capsize=4,
                color=COLORS[algo], alpha=0.88,
                label=algo, error_kw={"elinewidth": 1.5},
            )
            # Value labels on bars
            for bar, m in zip(bars, means):
                if m > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + max(stds) * 0.05,
                            f"{m:.3f}", ha="center", va="bottom",
                            fontsize=8.5, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(payload_labels)
        ax.set_xlabel("Payload Size", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "plot_crypto_performance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Plot saved → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2: Stego Image Quality
# ─────────────────────────────────────────────────────────────────────────────

def _aggregate_stego(stego_results: list[dict]) -> dict:
    """Compute mean/std of PSNR and SSIM per (algorithm, payload_label)."""
    agg: dict[tuple, dict] = {}
    for row in stego_results:
        if not row.get("feasible") or row.get("psnr") is None:
            continue
        key = (row["algorithm"], row["payload_label"])
        if key not in agg:
            agg[key] = {"psnr": [], "ssim": []}
        agg[key]["psnr"].append(row["psnr"])
        agg[key]["ssim"].append(row["ssim"])
    summary = {}
    for key, vals in agg.items():
        summary[key] = {
            "psnr_mean": float(np.mean(vals["psnr"])),
            "psnr_std":  float(np.std(vals["psnr"])),
            "ssim_mean": float(np.mean(vals["ssim"])),
            "ssim_std":  float(np.std(vals["ssim"])),
        }
    return summary


def plot_stego_quality(stego_results: list[dict]) -> str:
    """Line plot of PSNR and SSIM vs payload size per algorithm."""
    agg = _aggregate_stego(stego_results)
    payload_labels = PAYLOAD_LABELS

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Stego Image Quality vs Payload Size",
                 fontsize=14, fontweight="bold", y=1.02)

    linestyles = ["-o", "--s"]
    for algo, ls in zip(ALGORITHMS, linestyles):
        psnr_means, psnr_stds = [], []
        ssim_means, ssim_stds = [], []
        for pl in payload_labels:
            v = agg.get((algo, pl), {"psnr_mean": 0, "psnr_std": 0,
                                      "ssim_mean": 0, "ssim_std": 0})
            psnr_means.append(v["psnr_mean"])
            psnr_stds.append(v["psnr_std"])
            ssim_means.append(v["ssim_mean"])
            ssim_stds.append(v["ssim_std"])

        x = np.arange(len(payload_labels))
        ax1.errorbar(x, psnr_means, yerr=psnr_stds, fmt=ls,
                     color=COLORS[algo], label=algo,
                     linewidth=2, markersize=8, capsize=5)
        ax2.errorbar(x, ssim_means, yerr=ssim_stds, fmt=ls,
                     color=COLORS[algo], label=algo,
                     linewidth=2, markersize=8, capsize=5)

    # Reference lines
    ax1.axhline(50, color="gray", linestyle=":", linewidth=1.5, label="50 dB threshold")
    ax2.axhline(0.999, color="gray", linestyle=":", linewidth=1.5, label="0.999 SSIM")

    for ax, ylabel, title in zip(
        [ax1, ax2],
        ["PSNR (dB)", "SSIM"],
        ["Peak Signal-to-Noise Ratio", "Structural Similarity Index"],
    ):
        ax.set_xticks(np.arange(len(payload_labels)))
        ax.set_xticklabels(payload_labels)
        ax.set_xlabel("Payload Size", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "plot_stego_quality.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Plot saved → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3: Steganalysis Detectability
# ─────────────────────────────────────────────────────────────────────────────

def plot_steganalysis(steganalysis_results: list[dict]) -> str:
    """
    Grouped bar chart: detection accuracy per classifier, payload size, algorithm.
    One sub-plot per algorithm.
    """
    n_algos = len(ALGORITHMS)
    fig, axes = plt.subplots(1, n_algos, figsize=(16, 6), sharey=True)
    fig.suptitle("Steganalysis Detectability: RF vs SVM",
                 fontsize=14, fontweight="bold", y=1.02)

    payload_labels = PAYLOAD_LABELS
    classifiers = ["Random Forest", "SVM"]
    x = np.arange(len(payload_labels))
    bar_w = 0.3

    for ax, algo in zip(axes, ALGORITHMS):
        for k, (clf, offset) in enumerate(zip(classifiers, [-0.5, 0.5])):
            short_name = "RF" if "Forest" in clf else "SVM"
            means, stds = [], []
            for pl in payload_labels:
                match = [r for r in steganalysis_results
                         if r["algorithm"] == algo
                         and r["classifier"] == clf
                         and r["payload_label"] == pl]
                if match:
                    means.append(match[0]["cv_acc_mean"] * 100)
                    stds.append(match[0]["cv_acc_std"] * 100)
                else:
                    means.append(0)
                    stds.append(0)

            bars = ax.bar(
                x + offset * bar_w, means, bar_w * 0.9,
                yerr=stds, capsize=4,
                color=COLORS[short_name], alpha=0.88,
                label=clf, error_kw={"elinewidth": 1.5},
            )
            for bar, m in zip(bars, means):
                if m > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.5,
                            f"{m:.1f}%", ha="center", va="bottom",
                            fontsize=8, fontweight="bold")

        ax.axhline(75, color="gray", linestyle=":", linewidth=1.5,
                   label="75% threshold", alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(payload_labels)
        ax.set_xlabel("Payload Size", fontsize=11)
        ax.set_ylabel("CV Accuracy (%)", fontsize=11)
        ax.set_title(f"Algorithm: {algo}", fontsize=12)
        ax.set_ylim(40, 110)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "plot_steganalysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Plot saved → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Console Summary Printer
# ─────────────────────────────────────────────────────────────────────────────

def print_crypto_summary(benchmark_results: list[dict]) -> None:
    print(f"\n{'='*72}")
    print(f"  CRYPTOGRAPHIC PERFORMANCE SUMMARY")
    print(f"{'='*72}")
    print(f"  {'Algorithm':<22} {'Payload':<8} {'Enc (ms)':<18} {'Dec (ms)':<18} {'Throughput'}")
    print(f"  {'-'*70}")
    for row in benchmark_results:
        enc_s = f"{row['mean_enc_ms']:.3f} ± {row['std_enc_ms']:.3f}"
        dec_s = f"{row['mean_dec_ms']:.3f} ± {row['std_dec_ms']:.3f}"
        thr   = f"{row['throughput_enc_mbps']:.2f} MB/s"
        print(f"  {row['algorithm']:<22} {row['payload_label']:<8} {enc_s:<18} {dec_s:<18} {thr}")

    # Speed comparison per payload
    print(f"\n  ChaCha20 vs AES-GCM speed advantage (encryption):")
    aes_by_pl   = {r["payload_label"]: r["mean_enc_ms"] for r in benchmark_results if r["algorithm"] == ALGO_AES}
    ch_by_pl    = {r["payload_label"]: r["mean_enc_ms"] for r in benchmark_results if r["algorithm"] == ALGO_CHACHA}
    for pl in PAYLOAD_LABELS:
        if pl in aes_by_pl and pl in ch_by_pl and aes_by_pl[pl] > 0:
            pct = (aes_by_pl[pl] - ch_by_pl[pl]) / aes_by_pl[pl] * 100
            sign = "faster" if pct > 0 else "slower"
            print(f"    {pl}: ChaCha20 is {abs(pct):.1f}% {sign} than AES-GCM")


def print_stego_summary(stego_results: list[dict]) -> None:
    agg = _aggregate_stego(stego_results)
    print(f"\n{'='*72}")
    print(f"  STEGO IMAGE QUALITY SUMMARY")
    print(f"{'='*72}")
    print(f"  {'Algorithm':<22} {'Payload':<8} {'PSNR (dB)':<20} {'SSIM'}")
    print(f"  {'-'*70}")
    for algo in ALGORITHMS:
        for pl in PAYLOAD_LABELS:
            v = agg.get((algo, pl))
            if v:
                psnr_s = f"{v['psnr_mean']:.2f} ± {v['psnr_std']:.2f}"
                ssim_s = f"{v['ssim_mean']:.6f} ± {v['ssim_std']:.6f}"
                print(f"  {algo:<22} {pl:<8} {psnr_s:<20} {ssim_s}")


def print_steganalysis_summary(steganalysis_results: list[dict]) -> None:
    print(f"\n{'='*72}")
    print(f"  STEGANALYSIS DETECTABILITY SUMMARY")
    print(f"{'='*72}")
    print(f"  {'Classifier':<16} {'Algorithm':<22} {'Payload':<8} "
          f"{'Acc':<10} {'F1':<10} {'CV Acc'}")
    print(f"  {'-'*70}")
    for row in steganalysis_results:
        acc = f"{row['accuracy']:.4f}"
        f1  = f"{row['f1_score']:.4f}"
        cv  = f"{row['cv_acc_mean']:.4f}±{row['cv_acc_std']:.4f}"
        print(f"  {row['classifier']:<16} {row['algorithm']:<22} "
              f"{row['payload_label']:<8} {acc:<10} {f1:<10} {cv}")


def generate_all_outputs(
    benchmark_results: list[dict],
    stego_results: list[dict],
    steganalysis_results: list[dict],
) -> None:
    """Save all CSVs, generate all plots, and print console summaries."""
    print(f"\n{'='*72}")
    print(f"  GENERATING OUTPUT FILES")
    print(f"{'='*72}")

    save_crypto_csv(benchmark_results)
    save_stego_csv(stego_results)
    save_steganalysis_csv(steganalysis_results)

    plot_crypto_performance(benchmark_results)
    plot_stego_quality(stego_results)
    plot_steganalysis(steganalysis_results)

    print_crypto_summary(benchmark_results)
    print_stego_summary(stego_results)
    print_steganalysis_summary(steganalysis_results)
