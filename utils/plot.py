"""Plotting utilities for evaluation results."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_DISPLAY = {
    "random": "Random",
    "delayed": "Delayed CSI",
    "previous": "Delayed CSI",
    "perfect": "Perfect CSI",
    "lstm": "LSTM",
    "gru": "GRU",
    "transformer": "Transformer",
    "mamba": "Mamba",
}


def _display_name(key: str) -> str:
    return METHOD_DISPLAY.get(key, key)


def plot_nmse_bar(results: dict, save_path: str) -> None:
    """
    Bar chart of NMSE (dB) — lower is better.

    Args:
        results: dict mapping method_name -> dict with key "nmse_db".
        save_path: file path.
    """
    methods = list(results.keys())
    labels = [_display_name(m) for m in methods]
    values = [results[m]["nmse_db"] for m in methods]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(methods)))
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5)

    for bar, val in zip(bars, values):
        offset = -0.6 if val < 0 else 0.3
        va = "top" if val < 0 else "bottom"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + offset,
                f"{val:.2f}", ha="center", va=va, fontsize=9)

    ax.set_ylabel("NMSE (dB)")
    ax.set_title("Channel Prediction NMSE (lower is better)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_rate_vs_snr(
    results: dict,
    snr_list: list,
    save_path: str,
) -> None:
    """
    Achievable rate vs SNR for each method.

    Args:
        results: dict method_name -> dict with key "rate" (list per SNR).
        snr_list: list of SNR values in dB.
        save_path: file path.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    markers = ["o", "s", "D", "^", "v", "<", ">", "p", "*"]
    for idx, (method, data) in enumerate(results.items()):
        marker = markers[idx % len(markers)]
        label = _display_name(method)
        ax.plot(snr_list, data["rate"], marker=marker, linewidth=1.5,
                markersize=5, label=label)

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Achievable Rate (bps/Hz)")
    ax.set_title("Achievable Rate vs SNR")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_inference_time(results: dict, save_path: str) -> None:
    """
    Bar chart of average inference time per sample (ms).

    Args:
        results: dict method_name -> dict with key "inference_time_ms".
        save_path: file path.
    """
    methods = [m for m in results if "inference_time_ms" in results[m]]
    if not methods:
        return

    labels = [_display_name(m) for m in methods]
    values = [results[m]["inference_time_ms"] for m in methods]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(methods)))
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Inference Time (ms / sample)")
    ax.set_title("Average Inference Time per Sample")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
