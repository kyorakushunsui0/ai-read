"""
Experiment: Achievable rate vs prediction horizon K.

Fixed SNR = 10 dB.

Usage:
    python experiments/exp_rate_vs_horizon.py [--config configs/default.yaml]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from data.generate_dataset import generate_and_save_dataset, build_dataset_filename
from data.dataset import ChannelPredictionDataset
from models.lstm import LSTMPredictor
from models.gru import GRUPredictor
from models.transformer import TransformerPredictor
from models.mamba_predictor import MambaPredictor
from utils.seed import set_seed
from utils.complex_utils import real_imag_to_complex
from irs.phase_design import design_phase_from_predicted_csi
from irs.rate import compute_average_rate

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HORIZON_LIST = [1, 5, 10, 20, 30]
FIXED_SNR = 10
MODEL_NAMES = ["lstm", "gru", "transformer", "mamba"]

MODEL_FACTORY = {
    "lstm": LSTMPredictor, "gru": GRUPredictor,
    "transformer": TransformerPredictor, "mamba": MambaPredictor,
}


def get_device(cfg_device: str) -> torch.device:
    if cfg_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(model_name: str, input_dim: int, cfg: dict) -> nn.Module:
    if model_name == "transformer":
        return TransformerPredictor(
            input_dim=input_dim, d_model=cfg["d_model"],
            nhead=cfg["nhead"], num_layers=cfg["num_layers"])
    elif model_name == "mamba":
        return MambaPredictor(
            input_dim=input_dim, d_model=cfg["d_model"],
            num_layers=cfg["num_layers"])
    else:
        cls = MODEL_FACTORY[model_name]
        return cls(input_dim=input_dim, hidden_dim=cfg["hidden_dim"],
                    num_layers=cfg["num_layers"])


def train_model(model, train_loader, val_loader, device, cfg, ckpt_path):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    use_phase_loss = cfg.get("use_phase_loss", False)
    phase_loss_weight = cfg.get("phase_loss_weight", 0.1)
    best_val_nmse = float("inf"); patience_counter = 0; patience = 10
    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); total_loss = 0.0
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            optimizer.zero_grad()
            pred = model(X)
            mse = criterion(pred, Y)
            if use_phase_loss:
                N2 = pred.size(-1); N_ = N2 // 2
                pr, pi = pred[..., :N_], pred[..., N_:]
                tr, ti = Y[..., :N_], Y[..., N_:]
                real_part = pr * tr + pi * ti
                imag_part = pi * tr - pr * ti
                p_abs = torch.sqrt(pr**2 + pi**2 + 1e-12)
                t_abs = torch.sqrt(tr**2 + ti**2 + 1e-12)
                cos_diff = torch.clamp(real_part / (p_abs * t_abs + 1e-12), -1.0, 1.0)
                phase_loss = torch.mean(1.0 - cos_diff)
                loss = mse + phase_loss_weight * phase_loss
            else:
                loss = mse
            loss.backward(); optimizer.step()
            total_loss += loss.item() * X.size(0)
        model.eval(); all_preds, all_labels = [], []
        with torch.no_grad():
            for X, Y in val_loader:
                X = X.to(device)
                all_preds.append(model(X).cpu()); all_labels.append(Y)
        preds = torch.cat(all_preds, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()
        from utils.complex_utils import real_imag_to_complex
        p_c = real_imag_to_complex(preds); l_c = real_imag_to_complex(labels)
        num = np.sum(np.abs(p_c - l_c) ** 2); den = np.sum(np.abs(l_c) ** 2)
        val_nmse = float(num / den) if den > 0 else float("inf")
        if epoch == 1 or epoch % 10 == 0:
            val_ndb = float(10 * np.log10(val_nmse)) if val_nmse > 0 else float("-inf")
            print(f"    Epoch {epoch:3d} | Loss: {total_loss / len(train_loader.dataset):.4f} | Val NMSE dB: {val_ndb:.2f}")
        if val_nmse < best_val_nmse:
            best_val_nmse = val_nmse; patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    Early stopping at epoch {epoch}"); break
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))


@torch.no_grad()
def model_predict(model, test_loader, device) -> np.ndarray:
    model.eval(); preds = []
    for X, _ in test_loader:
        X = X.to(device); preds.append(model(X).cpu())
    return torch.cat(preds, dim=0).numpy()


def compute_rates_for_methods(c_true, c_last, c_hats):
    """Rate always uses c_true for h_eff; phases from each method's CSI."""
    rates = {}
    # Random
    theta = np.random.uniform(0, 2 * np.pi, size=(c_true.shape[0], c_true.shape[1]))
    rates["random"] = compute_average_rate(c_true, np.exp(1j * theta), FIXED_SNR)
    # Delayed CSI
    _, pv = design_phase_from_predicted_csi(c_last)
    rates["delayed"] = compute_average_rate(c_true, pv, FIXED_SNR)
    # Perfect CSI
    _, pv = design_phase_from_predicted_csi(c_true)
    rates["perfect"] = compute_average_rate(c_true, pv, FIXED_SNR)
    # Learned
    for name, c_hat in c_hats.items():
        _, pv = design_phase_from_predicted_csi(c_hat)
        rates[name] = compute_average_rate(c_true, pv, FIXED_SNR)
    return rates


def run_experiment(cfg: dict) -> dict:
    device = get_device(cfg["device"])
    print(f"Device: {device}")
    set_seed(cfg["seed"])

    N = cfg["N"]; L = cfg.get("L", 16); T = cfg["T"]
    channel_model = cfg.get("channel_model", "trajectory_multipath")
    rho = cfg.get("rho", 0.9); seed = cfg["seed"]
    input_dim = 2 * N
    data_dir = Path("data"); ckpt_base = Path("results/checkpoints")

    ch_kwargs = {k: cfg[k] for k in ("fc", "c_water", "Ts", "auv_speed",
                                       "num_paths", "rho_small_scale") if k in cfg}

    results: dict[int, dict[str, float]] = {}

    for K in HORIZON_LIST:
        print(f"\n{'='*60}\n  prediction_horizon K = {K}\n{'='*60}")

        fname = build_dataset_filename(
            channel_model=channel_model, N=N, L=L, T=T, K=K, seed=seed,
            rho=rho if channel_model == "gauss_markov" else None,
            rho_small_scale=cfg.get("rho_small_scale") if channel_model == "trajectory_multipath" else None,
            auv_speed=cfg.get("auv_speed") if channel_model == "trajectory_multipath" else None,
            fc=cfg.get("fc") if channel_model == "trajectory_multipath" else None,
            Ts=cfg.get("Ts") if channel_model == "trajectory_multipath" else None,
            num_paths=cfg.get("num_paths") if channel_model == "trajectory_multipath" else None,
        )
        data_path = data_dir / fname

        if not data_path.exists():
            print(f"  Generating dataset ...")
            generate_and_save_dataset(
                N=N, L=L, T=T, rho=rho, prediction_horizon=K,
                channel_model=channel_model,
                train_ratio=cfg["train_ratio"], val_ratio=cfg["val_ratio"],
                seed=seed, data_dir=str(data_dir), **ch_kwargs)

        data = np.load(data_path)
        train_set = ChannelPredictionDataset(data["X_train"], data["Y_train"])
        val_set   = ChannelPredictionDataset(data["X_val"], data["Y_val"])
        test_set  = ChannelPredictionDataset(data["X_test"], data["Y_test"])
        train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True)
        val_loader   = DataLoader(val_set, batch_size=cfg["batch_size"], shuffle=False)
        test_loader  = DataLoader(test_set, batch_size=cfg["batch_size"], shuffle=False)
        X_test, Y_test = data["X_test"], data["Y_test"]

        c_true = real_imag_to_complex(Y_test)
        c_last = real_imag_to_complex(X_test[:, -1, :])

        stem = fname.replace(".npz", "")
        c_hats = {}

        for model_name in MODEL_NAMES:
            ckpt_path = ckpt_base / f"{model_name}_{stem}_best.pt"
            if ckpt_path.exists():
                print(f"  [{model_name}] checkpoint found, skipping training.")
            else:
                print(f"  [{model_name}] training ...")
                m = build_model(model_name, input_dim, cfg).to(device)
                train_model(m, train_loader, val_loader, device, cfg, ckpt_path)

            m = build_model(model_name, input_dim, cfg).to(device)
            m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            c_hats[model_name] = real_imag_to_complex(model_predict(m, test_loader, device))

        rates = compute_rates_for_methods(c_true, c_last, c_hats)
        results[K] = rates
        for method, rate in rates.items():
            print(f"  {method:<15} Rate @ {FIXED_SNR} dB: {rate:.4f}")

    return results


def plot_rate_vs_horizon(results: dict, save_path: str) -> None:
    K_list = sorted(results.keys())
    method_order = ["random", "delayed", "lstm", "gru", "transformer", "mamba", "perfect"]
    markers = {"random": ".", "delayed": "x", "lstm": "o", "gru": "s",
               "transformer": "D", "mamba": "^", "perfect": "*"}
    colors  = {"random": "#9467bd", "delayed": "#7f7f7f", "lstm": "#1f77b4",
               "gru": "#ff7f0e", "transformer": "#2ca02c", "mamba": "#d62728",
               "perfect": "#000000"}
    labels  = {"random": "Random", "delayed": "Delayed CSI", "lstm": "LSTM",
               "gru": "GRU", "transformer": "Transformer", "mamba": "Mamba",
               "perfect": "Perfect CSI"}
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in method_order:
        if method not in next(iter(results.values())): continue
        vals = [results[K][method] for K in K_list]
        ax.plot(K_list, vals, marker=markers.get(method, "o"),
                color=colors.get(method), linewidth=1.8, markersize=6,
                label=labels.get(method, method))
    ax.set_xlabel("Prediction Horizon K")
    ax.set_ylabel(f"Achievable Rate (bps/Hz) @ SNR={FIXED_SNR} dB")
    ax.set_title("Achievable Rate vs Prediction Horizon")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150); plt.close(fig)
    print(f"Figure saved to {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    print(f"Prediction horizons: {HORIZON_LIST}, Fixed SNR: {FIXED_SNR} dB")
    print(f"N={cfg['N']}, L={cfg.get('L',16)}, channel_model={cfg.get('channel_model','trajectory_multipath')}\n")

    results = run_experiment(cfg)

    logs_dir = Path("results/logs"); logs_dir.mkdir(parents=True, exist_ok=True)
    json_path = logs_dir / "rate_vs_horizon.json"
    serializable = {"_config": {k: str(v) if isinstance(v, float) else v for k, v in cfg.items()}}
    serializable.update({str(K): {m: float(v) for m, v in d.items()} for K, d in results.items()})
    with open(json_path, "w") as f: json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {json_path}")

    figs_dir = Path("results/figures"); figs_dir.mkdir(parents=True, exist_ok=True)
    plot_rate_vs_horizon(results, str(figs_dir / "rate_vs_horizon.png"))

    method_order = ["random", "delayed", "lstm", "gru", "transformer", "mamba", "perfect"]
    all_methods = [m for m in method_order if m in next(iter(results.values()))]
    print(f"\n{'='*80}\n{'K':<6}", end="")
    for m in all_methods: print(f"{m.upper():<14}", end="")
    print(); print("-" * 80)
    for K in sorted(results.keys()):
        print(f"{K:<6}", end="")
        for m in all_methods: print(f"{results[K].get(m, float('nan')):<14.4f}", end="")
        print()
    print("=" * 80)


if __name__ == "__main__":
    main()
