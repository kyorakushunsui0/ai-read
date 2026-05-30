"""
Experiment: NMSE vs temporal correlation rho.

Uses the gauss_markov channel model where rho directly controls the AR(1)
temporal correlation coefficient.

Usage:
    python experiments/exp_nmse_vs_rho.py [--config configs/default.yaml]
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
from utils.metrics import nmse_db

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RHO_LIST = [0.7, 0.8, 0.9, 0.95]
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
    best_val_nmse = float("inf")
    patience_counter = 0
    patience = 10

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), Y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * X.size(0)

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for X, Y in val_loader:
                X = X.to(device)
                all_preds.append(model(X).cpu())
                all_labels.append(Y)
        preds = torch.cat(all_preds, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()

        from utils.complex_utils import real_imag_to_complex
        p_c = real_imag_to_complex(preds); l_c = real_imag_to_complex(labels)
        num = np.sum(np.abs(p_c - l_c) ** 2); den = np.sum(np.abs(l_c) ** 2)
        val_nmse = float(num / den) if den > 0 else float("inf")
        val_ndb = float(10 * np.log10(val_nmse)) if val_nmse > 0 else float("-inf")

        if epoch == 1 or epoch % 5 == 0:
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
def evaluate_model(model, test_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for X, Y in test_loader:
        X = X.to(device)
        all_preds.append(model(X).cpu()); all_labels.append(Y)
    preds = torch.cat(all_preds, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()
    return nmse_db(preds, labels)


def run_experiment(cfg: dict) -> dict:
    device = get_device(cfg["device"])
    print(f"Device: {device}")
    set_seed(cfg["seed"])

    # This experiment ALWAYS uses gauss_markov — rho controls the AR(1) process directly
    N = cfg["N"]; L = cfg["L"]; T = cfg["T"]
    K = cfg.get("prediction_horizon", 1)
    seed = cfg["seed"]
    channel_model = "gauss_markov"  # FORCED
    input_dim = 2 * N
    data_dir = Path("data")
    ckpt_base = Path("results/checkpoints")

    results: dict[float, dict[str, float]] = {}

    for rho in RHO_LIST:
        print(f"\n{'='*60}\n  rho = {rho}\n{'='*60}")

        fname = build_dataset_filename(
            channel_model=channel_model, N=N, L=L, T=T, K=K, seed=seed, rho=rho)
        data_path = data_dir / fname

        if not data_path.exists():
            print(f"  Generating dataset (gauss_markov, T={T}, N={N}, L={L}, K={K}, rho={rho}) ...")
            generate_and_save_dataset(
                N=N, L=L, T=T, rho=rho, prediction_horizon=K,
                channel_model=channel_model,
                train_ratio=cfg["train_ratio"], val_ratio=cfg["val_ratio"],
                seed=seed, data_dir=str(data_dir))

        data = np.load(data_path)
        train_set = ChannelPredictionDataset(data["X_train"], data["Y_train"])
        val_set   = ChannelPredictionDataset(data["X_val"], data["Y_val"])
        test_set  = ChannelPredictionDataset(data["X_test"], data["Y_test"])
        train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True)
        val_loader   = DataLoader(val_set, batch_size=cfg["batch_size"], shuffle=False)
        test_loader  = DataLoader(test_set, batch_size=cfg["batch_size"], shuffle=False)

        results[rho] = {}
        stem = fname.replace(".npz", "")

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
            ndb = evaluate_model(m, test_loader, device)
            results[rho][model_name] = ndb
            print(f"  [{model_name}] NMSE dB: {ndb:.2f}")

    return results


def plot_nmse_vs_rho(results: dict, save_path: str) -> None:
    rho_list = sorted(results.keys())
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = {"lstm": "o", "gru": "s", "transformer": "D", "mamba": "^"}
    colors  = {"lstm": "#1f77b4", "gru": "#ff7f0e", "transformer": "#2ca02c", "mamba": "#d62728"}
    for model_name in MODEL_NAMES:
        values = [results[rho][model_name] for rho in rho_list]
        ax.plot(rho_list, values, marker=markers.get(model_name, "o"),
                color=colors.get(model_name), linewidth=1.8, markersize=6,
                label=model_name.upper())
    ax.set_xlabel("Temporal Correlation ρ")
    ax.set_ylabel("NMSE (dB)")
    ax.set_title("NMSE vs Channel Temporal Correlation  (lower is better)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150); plt.close(fig)
    print(f"Figure saved to {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("Note: forcing channel_model='gauss_markov' for this experiment.\n")
    results = run_experiment(cfg)

    logs_dir = Path("results/logs"); logs_dir.mkdir(parents=True, exist_ok=True)
    json_path = logs_dir / "nmse_vs_rho.json"
    serializable = {"_note": "channel_model forced to gauss_markov",
                    "_config": {k: str(v) if isinstance(v, float) else v for k, v in cfg.items()}}
    serializable.update({str(rho): v for rho, v in results.items()})
    with open(json_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {json_path}")

    figs_dir = Path("results/figures"); figs_dir.mkdir(parents=True, exist_ok=True)
    plot_nmse_vs_rho(results, str(figs_dir / "nmse_vs_rho.png"))

    print(f"\n{'='*70}")
    print(f"{'rho':<8}", end="")
    for m in MODEL_NAMES: print(f"{m.upper():<12}", end="")
    print(); print("-" * 70)
    for rho in sorted(results.keys()):
        print(f"{rho:<8.2f}", end="")
        for m in MODEL_NAMES: print(f"{results[rho][m]:<12.2f}", end="")
        print()
    print("=" * 70)


if __name__ == "__main__":
    main()
