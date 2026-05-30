"""
Generate and save the underwater IRS cascaded channel dataset.

Each sample:
    X = [c_{t-L+1}, ..., c_t]    — history of L slots
    Y = c_{t+K}                   — channel K steps ahead (K = prediction_horizon)

i.e. the last observed frame in X is c_t, and the label is c_{t+K}.

Complex channels are split into real and imaginary parts.
"""

import numpy as np
from pathlib import Path

from channels.underwater_channel import (
    generate_gauss_markov_channel,
    generate_trajectory_multipath_channel,
)


# ---------------------------------------------------------------------------
# Filename builder — EVERY parameter that changes the data MUST appear here
# ---------------------------------------------------------------------------

def build_dataset_filename(
    channel_model: str,
    N: int,
    L: int,
    T: int,
    K: int,
    seed: int,
    rho: float | None = None,
    rho_small_scale: float | None = None,
    auv_speed: float | None = None,
    fc: float | None = None,
    Ts: float | None = None,
    num_paths: int | None = None,
) -> str:
    """
    Build a unique filename that captures all dataset-generation parameters.

    Two different parameter sets MUST produce two different filenames.
    """
    base = f"{channel_model}_N{N}_L{L}_T{T}_K{K}_seed{seed}"

    if channel_model == "gauss_markov":
        r = rho if rho is not None else 0.9
        base += f"_rho{r:.2f}"
    else:  # trajectory_multipath
        r = rho_small_scale if rho_small_scale is not None else 0.95
        v = auv_speed if auv_speed is not None else 2.0
        f = fc if fc is not None else 10000
        ts = Ts if Ts is not None else 0.1
        np_ = num_paths if num_paths is not None else 3
        base += f"_rhos{r:.2f}_v{v:.1f}_fc{int(f)}_Ts{ts}_paths{np_}"

    return base + ".npz"


# Keep old name for backward compat in experiments that haven't been updated
_build_dataset_filename = build_dataset_filename


# ---------------------------------------------------------------------------
# Train / val / test split (chronological)
# ---------------------------------------------------------------------------

def _split_train_val_test(
    X: np.ndarray,
    Y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> tuple:
    total = len(X)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    return (
        (X[:train_end], Y[:train_end]),
        (X[train_end:val_end], Y[train_end:val_end]),
        (X[val_end:], Y[val_end:]),
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate_and_save_dataset(
    N: int = 32,
    L: int = 10,
    T: int = 12000,
    rho: float = 0.9,
    prediction_horizon: int = 1,
    channel_model: str = "gauss_markov",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    data_dir: str = "data",
    force_regenerate: bool = False,
    **channel_kwargs,
) -> dict:
    """
    Generate the full dataset and save as .npz.

    Args:
        N: number of IRS elements.
        L: input sequence length.
        T: total time slots.
        rho: temporal correlation (gauss_markov only).
        prediction_horizon (K): predict c_{t+K} from [c_{t-L+1}, ..., c_t].
        channel_model: "gauss_markov" or "trajectory_multipath".
        force_regenerate: if True, regenerate even if file exists.
        **channel_kwargs: forwarded to channel generator.
    Returns:
        dict with keys X_train, Y_train, X_val, Y_val, X_test, Y_test, path.
    """
    K = prediction_horizon

    # ---- extract channel kwargs with defaults ----
    rho_small_scale = channel_kwargs.get("rho_small_scale", 0.95)
    auv_speed = channel_kwargs.get("auv_speed", 2.0)
    fc = channel_kwargs.get("fc", 10000)
    c_water = channel_kwargs.get("c_water", 1500)
    Ts = channel_kwargs.get("Ts", 0.1)
    num_paths = channel_kwargs.get("num_paths", 3)

    # ---- build filename ----
    fname = build_dataset_filename(
        channel_model=channel_model, N=N, L=L, T=T, K=K, seed=seed,
        rho=rho if channel_model == "gauss_markov" else None,
        rho_small_scale=rho_small_scale if channel_model == "trajectory_multipath" else None,
        auv_speed=auv_speed if channel_model == "trajectory_multipath" else None,
        fc=fc if channel_model == "trajectory_multipath" else None,
        Ts=Ts if channel_model == "trajectory_multipath" else None,
        num_paths=num_paths if channel_model == "trajectory_multipath" else None,
    )
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    save_path = data_dir / fname

    if save_path.exists() and not force_regenerate:
        print(f"Dataset already exists: {save_path}  (use force_regenerate=True to overwrite)")
        data = np.load(save_path)
        return {
            "X_train": data["X_train"], "Y_train": data["Y_train"],
            "X_val": data["X_val"], "Y_val": data["Y_val"],
            "X_test": data["X_test"], "Y_test": data["Y_test"],
            "path": str(save_path),
        }

    # ---- generate complex channel matrix (T, N) ----
    if channel_model == "trajectory_multipath":
        ch_cfg = {
            "N": N, "T": T, "seed": seed,
            "fc": fc, "c_water": c_water, "Ts": Ts,
            "auv_speed": auv_speed, "num_paths": num_paths,
            "rho_small_scale": rho_small_scale,
        }
        c = generate_trajectory_multipath_channel(ch_cfg)
    else:
        c = generate_gauss_markov_channel(T=T, N=N, rho=rho, seed=seed)

    # ---- build sliding-window samples ----
    # X_i = C[i : i+L]            (L slots, last = C[i+L-1])
    # Y_i = C[i+L-1+K]            (K steps after last observed)
    # Max index: i+L-1+K < T  =>  i < T - L - K + 1
    num_samples = T - L - K + 1
    if num_samples <= 0:
        raise ValueError(
            f"T ({T}) too small for L={L}, K={K}. Need T >= L+K = {L+K}."
        )

    X_complex = np.zeros((num_samples, L, N), dtype=complex)
    Y_complex = np.zeros((num_samples, N), dtype=complex)

    for i in range(num_samples):
        X_complex[i] = c[i: i + L]               # (L, N)
        Y_complex[i] = c[i + L - 1 + K]          # c_{t+K}  where t = i+L-1

    # Split real / imag
    X = np.concatenate([X_complex.real, X_complex.imag], axis=-1).astype(np.float32)
    Y = np.concatenate([Y_complex.real, Y_complex.imag], axis=-1).astype(np.float32)

    # Chronological split
    (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = _split_train_val_test(
        X, Y, train_ratio, val_ratio
    )

    # ---- save ----
    np.savez(
        save_path,
        X_train=X_train, Y_train=Y_train,
        X_val=X_val, Y_val=Y_val,
        X_test=X_test, Y_test=Y_test,
        # metadata for sanity checks
        N=N, L=L, K=K, T=T,
        channel_model=channel_model,
        seed=seed,
        rho=rho if channel_model == "gauss_markov" else rho_small_scale,
        # Debug arrays: the complex-valued last-input and label for the test split
        x_last_complex_real=X_complex.real[-(len(Y_test)):][:, -1, :].astype(np.float32),
        x_last_complex_imag=X_complex.imag[-(len(Y_test)):][:, -1, :].astype(np.float32),
        y_complex_real=Y_complex.real[-(len(Y_test)):].astype(np.float32),
        y_complex_imag=Y_complex.imag[-(len(Y_test)):].astype(np.float32),
    )
    print(f"Dataset saved to {save_path}")
    print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    return {
        "X_train": X_train, "Y_train": Y_train,
        "X_val": X_val, "Y_val": Y_val,
        "X_test": X_test, "Y_test": Y_test,
        "path": str(save_path),
    }
