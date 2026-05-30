"""
Unified evaluation script — compares all methods on the test set.

Rate computation invariant:
    - Phases are designed from each method's CSI estimate.
    - The effective channel ALWAYS uses c_true (ground-truth).
    - c_hat is NEVER used to compute h_eff.

Usage:
    python evaluate.py --config configs/default.yaml
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from data.generate_dataset import generate_and_save_dataset, build_dataset_filename
from data.dataset import ChannelPredictionDataset
from models.lstm import LSTMPredictor
from models.gru import GRUPredictor
from models.transformer import TransformerPredictor
from models.mamba_predictor import MambaPredictor
from utils.seed import set_seed
from utils.metrics import nmse, nmse_db, phase_error_deg, aligned_gain
from utils.complex_utils import real_imag_to_complex
from irs.phase_design import design_phase_from_predicted_csi
from irs.rate import compute_average_rate
from utils.plot import plot_nmse_bar, plot_rate_vs_snr, plot_inference_time


SNR_LIST = [-10, -5, 0, 5, 10, 15, 20]

MODEL_FACTORY = {
    "lstm": LSTMPredictor,
    "gru": GRUPredictor,
    "transformer": TransformerPredictor,
    "mamba": MambaPredictor,
}


def get_device(cfg_device: str) -> torch.device:
    if cfg_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(model_name: str, input_dim: int, cfg: dict) -> torch.nn.Module:
    if model_name == "transformer":
        return TransformerPredictor(
            input_dim=input_dim, d_model=cfg["d_model"],
            nhead=cfg["nhead"], num_layers=cfg["num_layers"],
        )
    elif model_name == "mamba":
        return MambaPredictor(
            input_dim=input_dim, d_model=cfg["d_model"],
            num_layers=cfg["num_layers"],
        )
    else:
        cls = MODEL_FACTORY[model_name]
        return cls(input_dim=input_dim, hidden_dim=cfg["hidden_dim"],
                    num_layers=cfg["num_layers"])


# ---------------------------------------------------------------------------
# Baseline helpers
# ---------------------------------------------------------------------------

def random_phase_vector(batch_size: int, N: int) -> np.ndarray:
    theta = np.random.uniform(0, 2 * np.pi, size=(batch_size, N))
    return np.exp(1j * theta)


def perfect_phase_vector(c_true_complex: np.ndarray) -> np.ndarray:
    _, pv = design_phase_from_predicted_csi(c_true_complex)
    return pv


# ---------------------------------------------------------------------------
# Evaluate baselines
# ---------------------------------------------------------------------------

def evaluate_baselines(X_test: np.ndarray, Y_test: np.ndarray) -> dict:
    """
    Evaluate random-phase, delayed-CSI, and perfect-CSI baselines.

    Naming:
        c_last = complex(X_test[:, -1, :])   — last observed c_t
        c_true = complex(Y_test)              — ground-truth future c_{t+K}
    """
    results = {}
    c_true = real_imag_to_complex(Y_test)
    c_last = real_imag_to_complex(X_test[:, -1, :])
    N = c_true.shape[1]

    # ---- Random phase ----
    pv_random = random_phase_vector(c_true.shape[0], N)
    results["random"] = {
        "nmse": None,
        "nmse_db": None,
        "phase_error_deg": None,
        "aligned_gain": float(np.mean(np.abs(np.sum(c_true * pv_random, axis=1))**2)),
        "rate": [compute_average_rate(c_true, pv_random, snr) for snr in SNR_LIST],
    }

    # ---- Delayed CSI:  theta = -angle(c_last),  h_eff = sum(c_true * exp(j*theta)) ----
    delayed_pred = X_test[:, -1, :]  # (batch, 2N)
    _, pv_delayed = design_phase_from_predicted_csi(c_last)
    results["delayed"] = {
        "nmse": nmse(delayed_pred, Y_test),
        "nmse_db": nmse_db(delayed_pred, Y_test),
        "phase_error_deg": phase_error_deg(delayed_pred, Y_test),
        "aligned_gain": aligned_gain(delayed_pred, Y_test),
        "rate": [compute_average_rate(c_true, pv_delayed, snr) for snr in SNR_LIST],
    }

    # ---- Perfect CSI:  theta = -angle(c_true),  h_eff = sum(c_true * exp(j*theta)) ----
    pv_perfect = perfect_phase_vector(c_true)
    results["perfect"] = {
        "nmse": 0.0,
        "nmse_db": float("-inf"),
        "phase_error_deg": 0.0,
        "aligned_gain": aligned_gain(Y_test, Y_test),
        "rate": [compute_average_rate(c_true, pv_perfect, snr) for snr in SNR_LIST],
    }

    return results


# ---------------------------------------------------------------------------
# Evaluate learned model
# ---------------------------------------------------------------------------

def evaluate_learned_model(
    model_name: str,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    test_loader: DataLoader,
    cfg: dict,
    device: torch.device,
    ckpt_path: Path,
) -> dict | None:
    """
    Evaluate a trained NN model.

    Phase design:  theta = -angle(c_hat)
    Rate:          h_eff = sum(c_true * exp(j*theta))
    """
    if not ckpt_path.exists():
        print(f"  WARNING: checkpoint not found at {ckpt_path}, skipping {model_name}.")
        return None

    input_dim = 2 * cfg["N"]
    model = build_model(model_name, input_dim, cfg).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    all_preds = []
    total_time = 0.0
    total_samples = 0
    with torch.no_grad():
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model(X_batch).cpu()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            total_time += (t1 - t0)
            total_samples += X_batch.size(0)
            all_preds.append(pred)

    Y_pred = torch.cat(all_preds, dim=0).numpy()
    inf_time_ms = (total_time / total_samples) * 1000.0

    # NMSE, phase error, aligned gain
    n = nmse(Y_pred, Y_test)
    ndb = nmse_db(Y_pred, Y_test)
    ph_err = phase_error_deg(Y_pred, Y_test)
    ag = aligned_gain(Y_pred, Y_test)

    # Rate:  c_hat for phases,  c_true for h_eff
    c_true = real_imag_to_complex(Y_test)
    c_hat = real_imag_to_complex(Y_pred)
    _, pv = design_phase_from_predicted_csi(c_hat)
    rates = [compute_average_rate(c_true, pv, snr) for snr in SNR_LIST]

    return {
        "nmse": n,
        "nmse_db": ndb,
        "phase_error_deg": ph_err,
        "aligned_gain": ag,
        "rate": rates,
        "inference_time_ms": inf_time_ms,
    }


# ---------------------------------------------------------------------------
# Ckpt filename builder (consistent with train.py)
# ---------------------------------------------------------------------------

def build_ckpt_stem(cfg: dict) -> str:
    """Build the filename stem shared by dataset and checkpoint."""
    N = cfg["N"]; L = cfg["L"]; T = cfg["T"]
    K = cfg.get("prediction_horizon", 1)
    channel_model = cfg.get("channel_model", "gauss_markov")
    seed = cfg.get("seed", 42)
    rho = cfg.get("rho", 0.9)

    return build_dataset_filename(
        channel_model=channel_model, N=N, L=L, T=T, K=K, seed=seed,
        rho=rho if channel_model == "gauss_markov" else None,
        rho_small_scale=cfg.get("rho_small_scale") if channel_model == "trajectory_multipath" else None,
        auv_speed=cfg.get("auv_speed") if channel_model == "trajectory_multipath" else None,
        fc=cfg.get("fc") if channel_model == "trajectory_multipath" else None,
        Ts=cfg.get("Ts") if channel_model == "trajectory_multipath" else None,
        num_paths=cfg.get("num_paths") if channel_model == "trajectory_multipath" else None,
    ).replace(".npz", "")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    print(f"Using device: {device}")

    N = cfg["N"]; L = cfg["L"]; T = cfg["T"]
    K = cfg.get("prediction_horizon", 1)
    channel_model = cfg.get("channel_model", "gauss_markov")
    rho = cfg.get("rho", 0.9)

    ch_kwargs = {k: cfg[k] for k in ("fc", "c_water", "Ts", "auv_speed",
                                       "num_paths", "rho_small_scale") if k in cfg}

    # ---- dataset ----
    fname = build_dataset_filename(
        channel_model=channel_model, N=N, L=L, T=T, K=K, seed=cfg["seed"],
        rho=rho if channel_model == "gauss_markov" else None,
        rho_small_scale=cfg.get("rho_small_scale") if channel_model == "trajectory_multipath" else None,
        auv_speed=cfg.get("auv_speed") if channel_model == "trajectory_multipath" else None,
        fc=cfg.get("fc") if channel_model == "trajectory_multipath" else None,
        Ts=cfg.get("Ts") if channel_model == "trajectory_multipath" else None,
        num_paths=cfg.get("num_paths") if channel_model == "trajectory_multipath" else None,
    )
    data_dir = Path("data")
    data_path = data_dir / fname

    if not data_path.exists():
        print("Dataset not found, generating ...")
        generate_and_save_dataset(
            N=N, L=L, T=T, rho=rho, prediction_horizon=K,
            channel_model=channel_model,
            train_ratio=cfg["train_ratio"], val_ratio=cfg["val_ratio"],
            seed=cfg["seed"], data_dir=str(data_dir), **ch_kwargs,
        )

    data = np.load(data_path)
    X_test = data["X_test"]
    Y_test = data["Y_test"]
    test_set = ChannelPredictionDataset(X_test, Y_test)
    test_loader = DataLoader(test_set, batch_size=cfg["batch_size"], shuffle=False)

    stem = build_ckpt_stem(cfg)
    ckpt_dir = Path("results/checkpoints")

    # ---- evaluate baselines ----
    print("Evaluating baselines (random, delayed, perfect) ...")
    all_results = evaluate_baselines(X_test, Y_test)

    # ---- evaluate trained models ----
    for model_name in ["lstm", "gru", "transformer", "mamba"]:
        print(f"Evaluating {model_name} ...")
        ckpt_path = ckpt_dir / f"{model_name}_{stem}_best.pt"
        res = evaluate_learned_model(
            model_name, X_test, Y_test, test_loader, cfg, device, ckpt_path
        )
        if res is not None:
            all_results[model_name] = res

    # ---- save JSON (include config snapshot) ----
    logs_dir = Path("results/logs")
    logs_dir.mkdir(parents=True, exist_ok=True)

    serializable = {"_config": {k: str(v) if isinstance(v, float) else v
                                 for k, v in cfg.items()}}
    for method, vals in all_results.items():
        serializable[method] = {}
        for k, v in vals.items():
            if isinstance(v, float) and (np.isinf(v) or np.isnan(v)):
                serializable[method][k] = str(v)
            elif isinstance(v, list):
                serializable[method][k] = [float(x) for x in v]
            elif v is None:
                serializable[method][k] = None
            else:
                serializable[method][k] = float(v) if isinstance(v, (np.floating, float)) else v

    json_path = logs_dir / "evaluation_results.json"
    with open(json_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {json_path}")

    # ---- summary table ----
    print("\n" + "=" * 90)
    print(f"{'Method':<15} {'NMSE':<10} {'NMSE dB':<10} {'PhaseErr°':<10} {'AlignedGain':<12} {'Rate@0dB':<10}")
    print("-" * 90)
    for method, vals in all_results.items():
        nmse_str = f"{vals['nmse']:.4f}" if vals.get("nmse") is not None else "N/A"
        nmdb_str = f"{vals['nmse_db']:.2f}" if vals.get("nmse_db") not in (None, float("-inf"), float("inf")) else "N/A"
        pe_str = f"{vals['phase_error_deg']:.2f}" if vals.get("phase_error_deg") is not None else "N/A"
        ag_str = f"{vals['aligned_gain']:.2f}" if vals.get("aligned_gain") is not None else "N/A"
        rate_str = f"{vals['rate'][SNR_LIST.index(0)]:.4f}" if vals.get("rate") else "N/A"
        print(f"{method:<15} {nmse_str:<10} {nmdb_str:<10} {pe_str:<10} {ag_str:<12} {rate_str:<10}")
    print("=" * 90)

    # ---- plots ----
    figs_dir = Path("results/figures")
    figs_dir.mkdir(parents=True, exist_ok=True)

    nmse_results = {
        m: v for m, v in all_results.items()
        if v.get("nmse") is not None and v.get("nmse", 0) > 0
    }
    if nmse_results:
        plot_nmse_bar(nmse_results, str(figs_dir / "nmse_bar.png"))

    rate_results = {m: v for m, v in all_results.items() if v.get("rate")}
    plot_rate_vs_snr(rate_results, SNR_LIST, str(figs_dir / "rate_vs_snr.png"))

    plot_inference_time(all_results, str(figs_dir / "inference_time.png"))

    print(f"Figures saved to {figs_dir}/")


if __name__ == "__main__":
    main()
