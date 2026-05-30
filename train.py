"""
Train a single channel prediction model.

Usage:
    python train.py --model lstm   --config configs/default.yaml
    python train.py --model gru    --config configs/default.yaml
    python train.py --model transformer --config configs/default.yaml
    python train.py --model mamba  --config configs/default.yaml
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from data.generate_dataset import generate_and_save_dataset, build_dataset_filename
from data.dataset import ChannelPredictionDataset
from models.lstm import LSTMPredictor
from models.gru import GRUPredictor
from models.transformer import TransformerPredictor
from models.mamba_predictor import MambaPredictor
from utils.seed import set_seed
from utils.metrics import nmse, nmse_db


MODEL_FACTORY = {
    "lstm": LSTMPredictor,
    "gru": GRUPredictor,
    "transformer": TransformerPredictor,
    "mamba": MambaPredictor,
}


def get_device(cfg_device: str) -> torch.device:
    if cfg_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if cfg_device == "cuda":
        print("CUDA requested but not available, falling back to CPU.")
    return torch.device("cpu")


def build_model(model_name: str, input_dim: int, cfg: dict) -> nn.Module:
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


def compute_phase_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Phase-aware auxiliary loss: mean(1 - cos(phase_diff)).

    pred, target: (batch, 2N) real/imag concatenated.
    Returns scalar tensor with grad.
    """
    N2 = pred.size(-1)
    N = N2 // 2
    pred_real, pred_imag = pred[..., :N], pred[..., N:]
    true_real, true_imag = target[..., :N], target[..., N:]

    # cos(phase_diff) where phase_diff = angle(pred * conj(target))
    # conj(target) = true_real - j*true_imag
    # pred * conj(target) = (pred_real + j*pred_imag) * (true_real - j*true_imag)
    real_part = pred_real * true_real + pred_imag * true_imag
    imag_part = pred_imag * true_real - pred_real * true_imag

    # cos(phase_diff) = real_part / |pred| / |target|
    pred_abs = torch.sqrt(pred_real ** 2 + pred_imag ** 2 + 1e-12)
    true_abs = torch.sqrt(true_real ** 2 + true_imag ** 2 + 1e-12)
    cos_diff = real_part / (pred_abs * true_abs + 1e-12)
    cos_diff = torch.clamp(cos_diff, -1.0, 1.0)

    return torch.mean(1.0 - cos_diff)


def train_one_epoch(model, loader, optimizer, criterion, device,
                    use_phase_loss: bool = False,
                    phase_loss_weight: float = 0.1) -> float:
    model.train()
    total_loss = 0.0
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        optimizer.zero_grad()
        pred = model(X)
        mse = criterion(pred, Y)
        if use_phase_loss:
            phase_loss = compute_phase_loss(pred, Y)
            loss = mse + phase_loss_weight * phase_loss
        else:
            loss = mse
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_model(model, loader, device) -> dict:
    model.eval()
    all_preds, all_labels = [], []
    for X, Y in loader:
        X = X.to(device)
        pred = model(X).cpu()
        all_preds.append(pred)
        all_labels.append(Y)
    preds = torch.cat(all_preds, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()
    return {"nmse": nmse(preds, labels), "nmse_db": nmse_db(preds, labels)}


@torch.no_grad()
def measure_inference_time(model, loader, device, warmup: int = 10) -> float:
    model.eval()
    for i, (X, _) in enumerate(loader):
        if i >= warmup:
            break
        _ = model(X.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_samples, total_time = 0, 0.0
    for X, _ in loader:
        X = X.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(X)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        total_time += (t1 - t0)
        total_samples += X.size(0)
    return (total_time / total_samples) * 1000.0


def build_ckpt_stem(cfg: dict) -> str:
    """Build the filename stem shared by dataset and checkpoint."""
    return build_dataset_filename(
        channel_model=cfg.get("channel_model", "gauss_markov"),
        N=cfg["N"], L=cfg["L"], T=cfg["T"],
        K=cfg.get("prediction_horizon", 1), seed=cfg["seed"],
        rho=cfg.get("rho") if cfg.get("channel_model") == "gauss_markov" else None,
        rho_small_scale=cfg.get("rho_small_scale") if cfg.get("channel_model") == "trajectory_multipath" else None,
        auv_speed=cfg.get("auv_speed") if cfg.get("channel_model") == "trajectory_multipath" else None,
        fc=cfg.get("fc") if cfg.get("channel_model") == "trajectory_multipath" else None,
        Ts=cfg.get("Ts") if cfg.get("channel_model") == "trajectory_multipath" else None,
        num_paths=cfg.get("num_paths") if cfg.get("channel_model") == "trajectory_multipath" else None,
    ).replace(".npz", "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        choices=["lstm", "gru", "transformer", "mamba"])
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
    input_dim = 2 * N

    ch_kwargs = {k: cfg[k] for k in ("fc", "c_water", "Ts", "auv_speed",
                                       "num_paths", "rho_small_scale") if k in cfg}

    # ---- dataset ----
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    fname = build_dataset_filename(
        channel_model=channel_model, N=N, L=L, T=T, K=K, seed=cfg["seed"],
        rho=rho if channel_model == "gauss_markov" else None,
        rho_small_scale=cfg.get("rho_small_scale") if channel_model == "trajectory_multipath" else None,
        auv_speed=cfg.get("auv_speed") if channel_model == "trajectory_multipath" else None,
        fc=cfg.get("fc") if channel_model == "trajectory_multipath" else None,
        Ts=cfg.get("Ts") if channel_model == "trajectory_multipath" else None,
        num_paths=cfg.get("num_paths") if channel_model == "trajectory_multipath" else None,
    )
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
    train_set = ChannelPredictionDataset(data["X_train"], data["Y_train"])
    val_set   = ChannelPredictionDataset(data["X_val"],   data["Y_val"])
    test_set  = ChannelPredictionDataset(data["X_test"],  data["Y_test"])

    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=cfg["batch_size"], shuffle=False)
    test_loader  = DataLoader(test_set,  batch_size=cfg["batch_size"], shuffle=False)

    # ---- model ----
    model = build_model(args.model, input_dim, cfg).to(device)
    print(f"Model: {args.model} | Params: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    use_phase_loss = cfg.get("use_phase_loss", False)
    phase_loss_weight = cfg.get("phase_loss_weight", 0.1)
    if use_phase_loss:
        print(f"Phase-aware loss enabled (weight={phase_loss_weight})")

    # ---- checkpoint ----
    ckpt_dir = Path("results/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stem = build_ckpt_stem(cfg)
    best_path = ckpt_dir / f"{args.model}_{stem}_best.pt"

    best_val_nmse = float("inf")
    patience = 10
    patience_counter = 0

    for epoch in range(1, cfg["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device,
                                      use_phase_loss=use_phase_loss,
                                      phase_loss_weight=phase_loss_weight)
        val_metrics = evaluate_model(model, val_loader, device)

        print(f"Epoch {epoch:3d}/{cfg['epochs']} | "
              f"Train Loss: {train_loss:.6f} | "
              f"Val NMSE: {val_metrics['nmse']:.6f} | "
              f"Val NMSE dB: {val_metrics['nmse_db']:.2f}")

        if val_metrics["nmse"] < best_val_nmse:
            best_val_nmse = val_metrics["nmse"]
            patience_counter = 0
            torch.save(model.state_dict(), best_path)
            print(f"  -> Best model saved to {best_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # ---- test ----
    print("\n--- Test Evaluation ---")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_metrics = evaluate_model(model, test_loader, device)
    inf_time = measure_inference_time(model, test_loader, device)

    print(f"Test NMSE:      {test_metrics['nmse']:.6f}")
    print(f"Test NMSE (dB): {test_metrics['nmse_db']:.2f}")
    print(f"Avg inference time: {inf_time:.4f} ms/sample")


if __name__ == "__main__":
    main()
