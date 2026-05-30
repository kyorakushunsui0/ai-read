"""
Sanity checker for the Underwater-IRS-Mamba project.

Verifies data generation, index correctness, temporal correlation, and
delayed-CSI baseline behaviour before any model training.

Usage:
    python sanity_check.py --config configs/default.yaml
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

from data.generate_dataset import generate_and_save_dataset, build_dataset_filename
from utils.complex_utils import real_imag_to_complex
from utils.metrics import nmse, nmse_db

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def empirical_temporal_correlation(c: np.ndarray, lag: int = 1) -> float:
    """
    Compute empirical temporal correlation of a complex channel matrix.

    corr = Re( mean_n( sum_t conj(c[t,n]) * c[t+lag,n] / (||c[t,:]|| * ||c[t+lag,:]||) ) )
    """
    T = c.shape[0]
    if T <= lag:
        return float("nan")
    c0 = c[:T - lag, :]
    c1 = c[lag:, :]
    norm0 = np.linalg.norm(c0, axis=1)  # (T-lag,)
    norm1 = np.linalg.norm(c1, axis=1)
    denom = norm0 * norm1 + 1e-12
    # Per-element dot product, average over elements, then real part
    corr_per_t = np.real(np.sum(np.conj(c0) * c1, axis=1)) / denom
    return float(np.mean(corr_per_t))


def delayed_nmse_from_arrays(X_test: np.ndarray, Y_test: np.ndarray) -> dict:
    """Compute NMSE of the delayed-CSI baseline: c_t used to predict c_{t+K}."""
    pred = X_test[:, -1, :]  # last observed slot c_t
    return {
        "nmse": nmse(pred, Y_test),
        "nmse_db": nmse_db(pred, Y_test),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # ---- 1. Print config ----
    print("=" * 70)
    print("SANITY CHECK")
    print("=" * 70)
    print("\n[1] Configuration:")
    for key in ("channel_model", "N", "L", "T", "prediction_horizon",
                "rho", "rho_small_scale", "auv_speed", "fc", "Ts",
                "num_paths", "seed", "batch_size", "epochs"):
        val = cfg.get(key, "<missing>")
        print(f"    {key:<25s} = {val}")

    N = cfg["N"]
    L = cfg["L"]
    T = cfg["T"]
    K = cfg.get("prediction_horizon", 1)
    channel_model = cfg.get("channel_model", "gauss_markov")
    rho = cfg.get("rho", 0.9)
    seed = cfg.get("seed", 42)

    ch_kwargs = {k: cfg[k] for k in ("fc", "c_water", "Ts", "auv_speed",
                                       "num_paths", "rho_small_scale") if k in cfg}

    # ---- 1b. Physical parameter sanity ----
    print("\n[1b] Physical parameters:")
    fc = cfg.get("fc", 10000)
    c_water = cfg.get("c_water", 1500)
    Ts = cfg.get("Ts", 0.1)
    auv_speed = cfg.get("auv_speed", 2.0)
    wavelength = c_water / fc
    delta_d_per_slot = auv_speed * Ts
    phase_change_per_slot = 2 * np.pi * delta_d_per_slot / wavelength
    print(f"    wavelength            = {wavelength:.4f} m")
    print(f"    delta_d per slot      = {delta_d_per_slot:.4f} m")
    print(f"    phase change per slot = {phase_change_per_slot:.2f} rad = {np.degrees(phase_change_per_slot):.1f} deg")
    if delta_d_per_slot > wavelength / 4:
        print(f"    *** WARNING: delta_d ({delta_d_per_slot:.4f} m) > wavelength/4 ({wavelength/4:.4f} m).")
        print(f"    *** Channel phase may rotate too fast between adjacent slots.")
        print(f"    *** Consider reducing auv_speed or Ts, or increasing fc.")

    # ---- 2. Dataset ----
    print(f"\n[2] Dataset (force_regenerate=True to ensure fresh data):")
    fname = build_dataset_filename(
        channel_model=channel_model, N=N, L=L, T=T, K=K, seed=seed,
        rho=rho if channel_model == "gauss_markov" else None,
        rho_small_scale=cfg.get("rho_small_scale") if channel_model == "trajectory_multipath" else None,
        auv_speed=cfg.get("auv_speed") if channel_model == "trajectory_multipath" else None,
        fc=cfg.get("fc") if channel_model == "trajectory_multipath" else None,
        Ts=cfg.get("Ts") if channel_model == "trajectory_multipath" else None,
        num_paths=cfg.get("num_paths") if channel_model == "trajectory_multipath" else None,
    )
    data_path = Path("data") / fname
    existed = data_path.exists()
    print(f"    File: {data_path}")
    print(f"    Existed before: {existed}")

    result = generate_and_save_dataset(
        N=N, L=L, T=T, rho=rho, prediction_horizon=K,
        channel_model=channel_model,
        train_ratio=cfg["train_ratio"], val_ratio=cfg["val_ratio"],
        seed=seed, data_dir="data", force_regenerate=True, **ch_kwargs,
    )

    # ---- 3. Shape check ----
    print(f"\n[3] Data shapes:")
    for split in ("X_train", "Y_train", "X_val", "Y_val", "X_test", "Y_test"):
        arr = result[split]
        print(f"    {split:<12s}  shape = {arr.shape}  dtype = {arr.dtype}")

    X_test = result["X_test"]
    Y_test = result["Y_test"]
    data = np.load(result["path"])

    # Verify shapes
    expected_X_shape = (X_test.shape[0], L, 2 * N)
    expected_Y_shape = (X_test.shape[0], 2 * N)
    assert X_test.shape == expected_X_shape, f"X shape mismatch: {X_test.shape} vs {expected_X_shape}"
    assert Y_test.shape == expected_Y_shape, f"Y shape mismatch: {Y_test.shape} vs {expected_Y_shape}"
    print("    Shape check PASSED.")

    # ---- 4. Delayed CSI NMSE ----
    print(f"\n[4] Delayed CSI baseline (c_t -> c_{{t+{K}}}):")
    nmse_result = delayed_nmse_from_arrays(X_test, Y_test)
    print(f"    NMSE    = {nmse_result['nmse']:.6f}")
    print(f"    NMSE dB = {nmse_result['nmse_db']:.2f}")

    # ---- 5. Delayed NMSE vs K (compare test-set NMSE with raw-channel lag-NMSE) ----
    print(f"\n[5] Delayed NMSE vs prediction horizon K:")
    K_list = [1, 3, 5, 10]
    ok = True

    # First, compute raw-channel lag-NMSE for reference (global, all time indices)
    if channel_model == "trajectory_multipath":
        from channels.underwater_channel import generate_trajectory_multipath_channel
        ch_cfg = {"N": N, "T": T, "seed": seed, "fc": cfg.get("fc", 10000),
                  "c_water": cfg.get("c_water", 1500), "Ts": cfg.get("Ts", 0.1),
                  "auv_speed": cfg.get("auv_speed", 2.0), "num_paths": cfg.get("num_paths", 3),
                  "rho_small_scale": cfg.get("rho_small_scale", 0.95)}
        c_raw = generate_trajectory_multipath_channel(ch_cfg)
    else:
        from channels.underwater_channel import generate_gauss_markov_channel
        c_raw = generate_gauss_markov_channel(T=T, N=N, rho=rho, seed=seed)

    print(f"    {'K':<6} {'Test NMSE dB':<14} {'Raw lag-NMSE dB':<16} {'Test power':<12}")
    print(f"    {'-'*6} {'-'*14} {'-'*16} {'-'*12}")

    test_nmse_vals = []
    raw_nmse_vals = []
    for k_test in K_list:
        fname_k = build_dataset_filename(
            channel_model=channel_model, N=N, L=L, T=T, K=k_test, seed=seed,
            rho=rho if channel_model == "gauss_markov" else None,
            rho_small_scale=cfg.get("rho_small_scale") if channel_model == "trajectory_multipath" else None,
            auv_speed=cfg.get("auv_speed") if channel_model == "trajectory_multipath" else None,
            fc=cfg.get("fc") if channel_model == "trajectory_multipath" else None,
            Ts=cfg.get("Ts") if channel_model == "trajectory_multipath" else None,
            num_paths=cfg.get("num_paths") if channel_model == "trajectory_multipath" else None,
        )
        r = generate_and_save_dataset(
            N=N, L=L, T=T, rho=rho, prediction_horizon=k_test,
            channel_model=channel_model,
            train_ratio=cfg["train_ratio"], val_ratio=cfg["val_ratio"],
            seed=seed, data_dir="data", force_regenerate=False, **ch_kwargs,
        )
        d = delayed_nmse_from_arrays(r["X_test"], r["Y_test"])
        test_ndb = d["nmse_db"]
        test_nmse_vals.append(d["nmse"])

        # Raw channel lag-NMSE (global)
        raw_err = np.sum(np.abs(c_raw[:-k_test] - c_raw[k_test:]) ** 2)
        raw_den = np.sum(np.abs(c_raw[k_test:]) ** 2)
        raw_nmse = raw_err / raw_den if raw_den > 0 else float("inf")
        raw_ndb = float(10 * np.log10(raw_nmse)) if raw_nmse > 0 else float("-inf")
        raw_nmse_vals.append(raw_nmse)

        test_power = float(np.mean(np.abs(real_imag_to_complex(r["Y_test"])) ** 2))
        print(f"    K={k_test:<4d} {test_ndb:<14.2f} {raw_ndb:<16.2f} {test_power:<12.4f}")

    # Verify: test-set NMSE should roughly follow raw lag-NMSE trend
    # Both should increase with K for well-behaved channels
    if abs(test_nmse_vals[0] - test_nmse_vals[-1]) < 0.01:
        print(f"    *** WARNING: NMSE nearly identical across all K. K may not affect data.")
        ok = False
    elif test_nmse_vals[0] > test_nmse_vals[-1]:
        # K=1 worse than K=10 — possible for multipath but unusual
        print(f"    NOTE: K=1 NMSE > K=10 NMSE. Can happen with multipath channels.")
        print(f"    This is NOT necessarily a bug — check raw lag-NMSE for reference.")
        # Only flag as error if raw lag-NMSE also shows monotonic trend
        if raw_nmse_vals[0] < raw_nmse_vals[-1]:
            print(f"    *** WARNING: Raw lag-NMSE is monotonic but test NMSE is not. Possible issue.")
            ok = False
    else:
        print(f"    OK: NMSE trend consistent with expectation.")

    # ---- 6. Empirical temporal correlation vs rho ----
    print(f"\n[6] Empirical temporal correlation vs rho:")
    rho_list = [0.7, 0.8, 0.9, 0.95]

    if channel_model == "gauss_markov":
        corr_values = []
        for r in rho_list:
            from channels.underwater_channel import generate_gauss_markov_channel
            c_test = generate_gauss_markov_channel(T=500, N=N, rho=r, seed=seed + 999)
            emp_corr = empirical_temporal_correlation(c_test, lag=1)
            corr_values.append(emp_corr)
            print(f"    rho={r:.2f}  empirical corr = {emp_corr:.4f}")

        if len(set(f"{v:.4f}" for v in corr_values)) <= 1:
            print(f"    *** ERROR: All rho values give identical empirical correlation!")
            print(f"    *** The rho parameter is not affecting channel generation.")
            ok = False
        elif corr_values == sorted(corr_values):
            print(f"    OK: Empirical correlation increases with rho.")
        else:
            print(f"    NOTE: Correlation generally increases with rho (minor fluctuations OK).")
    else:
        print(f"    channel_model = '{channel_model}' — empirical rho check uses gauss_markov.")
        print(f"    For trajectory_multipath, temporal correlation comes from AUV movement + small-scale fading.")
        # Show the small-scale rho
        rho_ss = cfg.get("rho_small_scale", 0.95)
        print(f"    rho_small_scale = {rho_ss} (controls alpha fading process).")

        # Generate two channels with different rho_small_scale to verify it matters
        from channels.underwater_channel import generate_trajectory_multipath_channel
        ch_cfg_base = {
            "N": N, "T": 500, "seed": seed + 999,
            "fc": cfg.get("fc", 10000), "c_water": cfg.get("c_water", 1500),
            "Ts": cfg.get("Ts", 0.1), "auv_speed": cfg.get("auv_speed", 2.0),
            "num_paths": cfg.get("num_paths", 3),
        }
        c1 = generate_trajectory_multipath_channel({**ch_cfg_base, "rho_small_scale": 0.7})
        c2 = generate_trajectory_multipath_channel({**ch_cfg_base, "rho_small_scale": 0.99})
        corr1 = empirical_temporal_correlation(c1, lag=1)
        corr2 = empirical_temporal_correlation(c2, lag=1)
        print(f"    rho_small_scale=0.70  empirical corr = {corr1:.4f}")
        print(f"    rho_small_scale=0.99  empirical corr = {corr2:.4f}")
        if abs(corr1 - corr2) < 0.01:
            print(f"    *** WARNING: rho_small_scale has little effect on temporal correlation.")
            print(f"    *** Geometric phase variation from AUV movement dominates.")

    # ---- Final verdict ----
    print(f"\n{'='*70}")
    if ok:
        print("Sanity check PASSED.")
    else:
        print("Sanity check found ISSUES — review warnings above.")
    print("=" * 70)


if __name__ == "__main__":
    main()
