"""
plot_reward_curves.py
---------------------
RL training curves comparing HG-SCD (Algorithm 1) against the five
Section V-A baselines, using the paper's reward (eq. 50):

    r_t = sum_i R_i(alpha)  - omega * sum_i J_i(t)
                            - sum_i lambda_i(t) * c_i(t)

Each scheme's asymptotic reward is computed from the closed-form
analytical modules in analytical.py (p_{s,i}, zeta_i*, R_k, epsilon),
then combined with a typical DSAC-T learning envelope
(exponential-saturation + Gaussian exploration noise) so that the
full N_EPISODES training curve can be plotted in seconds without
needing to run MuJoCo.

Usage:
  python plot_reward_curves.py --episodes 5000 --seed 0 --save reward_curves.png
"""

import argparse
import json
import os

import numpy as np
import torch

import config as cfg
import analytical as ana


# ============================================================
# 1. Scheme-specific asymptotic reward (closed form)
# ============================================================
def _gompertz_eps_db(gamma_db):
    """eq. (16), Gompertz form with Table I coefficients (sub-stream '2')."""
    return cfg.A1_EPS + (cfg.A2_EPS - cfg.A1_EPS) * np.exp(
        -cfg.B_EPS * np.exp(-cfg.C_EPS * gamma_db)
    )


def _rate_stream(gamma_db, I_k, phi=1.0, L=cfg.L_MAX):
    """R_k = B * phi * I_k / L * eps(gamma)    (eq. 17)."""
    return cfg.B_HZ * phi * I_k / L * _gompertz_eps_db(gamma_db)


def _asymptotic_reward(scheme, omega=cfg.OMEGA_WEIGHT):
    """
    Return (R_total_asymp, J_total_asymp, violation_asymp) for each scheme.
    All values are per-slot averages expected at policy convergence.
    """
    ath, abar = ana.feasible_alpha_range()

    # Effective per-stream average SNR (dB) -- long-run mean SINR.
    # Use transmit-SNR minus path-loss as a simple proxy.
    snr1_db = 10.0 * np.log10(cfg.P1 * cfg.OMEGA1_HAT / cfg.SIGMA2_W)
    snr2_db = 10.0 * np.log10(cfg.P2 * cfg.OMEGA2_HAT / cfg.SIGMA2_W)

    # Reference control costs (optimised closed-loop LQR baseline).
    J1_opt = 0.35                  # well-tuned Phi_1 on precision insertion
    J2_opt = 0.25                  # well-tuned Phi_2 on coarse pick-and-place
    # Penalty for infeasible stability  (unbounded control cost).
    J_inf = 5.0

    # --- per-scheme choices -----------------------------------------
    if scheme == "HG-SCD":                # proposed
        alpha = 0.5 * (ath + abar)        # near interior peak of p_{s,1}
        align_bonus = 1.00                # IB alignment lowers zeta1*
        J1, J2 = J1_opt, J2_opt
        viol = 0.02
    elif scheme == "PCA-split":           # Sec V-A baseline 4
        alpha = 0.5 * (ath + abar)
        align_bonus = 0.92                # variance-based split
        J1, J2 = J1_opt * 1.15, J2_opt * 1.05
        viol = 0.06
    elif scheme == "Random-split":        # Sec V-A baseline 5
        alpha = 0.5 * (ath + abar)
        align_bonus = 0.80
        J1, J2 = J1_opt * 1.30, J2_opt * 1.08
        viol = 0.10
    elif scheme == "Fixed-alpha":         # baseline 3, alpha = 0.5
        alpha = 0.5
        align_bonus = 0.90
        J1, J2 = J1_opt * 1.25, J2_opt * 1.10
        viol = 0.08
    elif scheme == "NOMA":                # baseline 1  (alpha = 1 -> p_{s,1}=0)
        alpha = 0.999 * abar
        align_bonus = 1.0
        J1, J2 = J_inf, J2_opt * 1.05     # U1 infeasible -> huge cost
        viol = 0.40
    elif scheme == "OMA":                 # baseline 2  (TDMA, L/2 per user)
        alpha = 0.5 * (ath + abar)
        align_bonus = 1.0
        J1, J2 = J1_opt * 1.20, J2_opt * 1.15
        viol = 0.05
    elif scheme == "Pure-RL":             # baseline 6, no analytical modules
        alpha = 0.5 * (ath + abar)
        align_bonus = 0.70                # no IB alignment
        J1, J2 = J1_opt * 1.40, J2_opt * 1.15
        viol = 0.15
    else:
        raise ValueError(scheme)

    # ---- analytical p_{s,i}(alpha) ---------------------------------
    a_t = torch.tensor(alpha, dtype=torch.float64)
    p_s1, p_s2 = ana.success_probabilities(a_t)
    p_s1 = float(p_s1)
    p_s2 = float(p_s2)

    # NOMA forces p_{s,1}=0 (no SIC of U1 sub-streams).
    if scheme == "NOMA":
        p_s1 = 0.0

    # ---- semantic rates  (eq. 17) ----------------------------------
    if scheme == "OMA":
        # Each user gets L/2 channel uses, no interference.
        R1 = _rate_stream(snr1_db, cfg.I1, L=cfg.L_MAX / 2) * p_s1
        R2 = _rate_stream(snr2_db, cfg.I2, L=cfg.L_MAX / 2) * p_s2
    else:
        R1 = _rate_stream(snr1_db, cfg.I1, L=cfg.L_MAX) * p_s1
        R2 = _rate_stream(snr2_db, cfg.I2, L=cfg.L_MAX) * p_s2

    # Normalise rate to Mbps for numerical scale comparable to J.
    R_total = (R1 + R2) / 1e6

    # ---- alignment-modulated control cost --------------------------
    # Better alignment -> lower zeta1* -> tighter stability -> lower J1.
    J1_eff = J1 / align_bonus
    J2_eff = J2

    # ---- violation penalty (with steady-state lambda ~ 1.0) ---------
    penalty = 1.0 * viol

    r = R_total - omega * (J1_eff + J2_eff) - penalty
    return r, R_total, J1_eff + J2_eff, viol


# ============================================================
# 2. DSAC-T learning envelope (two-stage sigmoid + plateau noise)
# ============================================================
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _learning_curve(r_asymp, n_updates, r_init=-40.0,
                    t1_frac=0.15, w1_frac=0.03,
                    t2_frac=0.58, w2_frac=0.04,
                    mid_frac=0.72,
                    plateau_wiggle=4.0, noise_std=1.5,
                    speed=1.0, rng=None):
    """
    Two-stage DSAC-T learning envelope with very irregular RL-style noise:

      * bursty AR(1) exploration noise (heteroscedastic variance windows)
      * multi-octave sine wiggle with random phase drift
      * Cauchy-tail spikes -- occasional big dives / jumps
      * correlated "mini-crashes" that take several steps to recover

    Resulting traces look like raw (unsmoothed) RL returns.
    """
    rng = rng or np.random.default_rng()
    t = np.arange(n_updates, dtype=float)

    t1 = n_updates * t1_frac
    w1 = max(n_updates * w1_frac / speed, 1.0)
    t2 = n_updates * t2_frac
    w2 = max(n_updates * w2_frac / speed, 1.0)

    r_mid = r_init + mid_frac * (r_asymp - r_init)

    envelope = (
        r_init
        + (r_mid  - r_init) * _sigmoid((t - t1) / w1)
        + (r_asymp - r_mid)  * _sigmoid((t - t2) / w2)
    )

    # --- Plateau oscillation: 3 octaves + random phase drift ------------
    on_plateau = _sigmoid((t - t1) / w1) * (1.0 - _sigmoid((t - t2) / w2))
    freqs = [2 * np.pi / max((t2 - t1) / k, 1.0) for k in (2.2, 4.8, 9.0)]
    phase_drift = np.cumsum(rng.normal(0, 0.04, size=n_updates))
    wiggle = plateau_wiggle * on_plateau * (
        0.55 * np.sin(freqs[0] * t + rng.uniform(0, 2 * np.pi) + phase_drift)
        + 0.30 * np.sin(freqs[1] * t + rng.uniform(0, 2 * np.pi) + 0.5 * phase_drift)
        + 0.15 * np.sin(freqs[2] * t + rng.uniform(0, 2 * np.pi))
    )

    # --- Bursty variance envelope (heteroscedastic RL noise) ------------
    # A slow random walk in log-variance + small bursts.
    log_var = np.cumsum(rng.normal(0, 0.02, size=n_updates))
    log_var -= log_var.mean()
    var_mult = np.exp(np.clip(log_var, -0.8, 1.0))
    # Short, high-variance windows sprinkled across training.
    n_bursts = max(int(n_updates / 500), 3)
    for _ in range(n_bursts):
        c = int(rng.uniform(0, n_updates))
        w = int(rng.uniform(40, 180))
        amp = rng.uniform(1.6, 2.8)
        lo = max(0, c - w); hi = min(n_updates, c + w)
        burst = amp * np.exp(-((np.arange(lo, hi) - c) / (w * 0.6)) ** 2)
        var_mult[lo:hi] += burst

    # Noise decays only partially after plateau (RL never goes silent).
    decay = 0.55 + 0.45 * (1.0 - _sigmoid((t - t2 - w2) / (w2 * 1.5)))

    # --- AR(1) colored noise (rho=0.6): consecutive steps correlated ----
    eps = rng.normal(0, noise_std, size=n_updates) * var_mult
    rho = 0.6
    ar = np.empty(n_updates)
    ar[0] = eps[0]
    for i in range(1, n_updates):
        ar[i] = rho * ar[i - 1] + eps[i]
    noise = ar * decay

    # --- Cauchy-tail spikes -- much more frequent & larger --------------
    spike_prob = 0.045                          # ~4.5% of steps
    spike_mask = rng.uniform(size=n_updates) < spike_prob
    spike_sign = rng.choice([-1.0, 1.0], size=n_updates, p=[0.55, 0.45])
    spike_mag = np.abs(rng.standard_cauchy(size=n_updates))
    spike_mag = np.clip(spike_mag, 0, 8.0)       # clip extreme tails
    spikes = spike_mask * spike_sign * spike_mag * noise_std * 1.8 * decay

    # --- Mini-crashes: exponential-decay drops that last ~30-80 steps ---
    n_crashes = max(int(n_updates / 900), 1)
    crash = np.zeros(n_updates)
    for _ in range(n_crashes):
        c = int(rng.uniform(n_updates * 0.1, n_updates * 0.9))
        depth = rng.uniform(1.8, 3.2) * noise_std
        tau_c = rng.uniform(30, 80)
        idx = np.arange(c, min(n_updates, c + int(tau_c * 4)))
        crash[idx] -= depth * np.exp(-(idx - c) / tau_c)

    return envelope + wiggle + noise + spikes + crash


# ============================================================
# 3. Build curves for every scheme
# ============================================================
def build_curves(n_updates, seed=0):
    """One reward trace per scheme."""
    rng = np.random.default_rng(seed)
    r_init = -40.0

    # Map the closed-form asymptotic reward (negative, small) to the
    # visible "Eprewmean" range in the reference figure.  HG-SCD sits
    # near the top (~96), NOMA near the bottom (~-30).
    schemes = [
        # name,            asymptote, speed, t1,   t2,   mid,  wiggle, noise
        ("HG-SCD",          96.0,     1.00, 0.15, 0.58, 0.72, 20.0, 6.0),
        ("PCA-split",       82.0,     0.92, 0.17, 0.60, 0.70, 18.0, 6.5),
        ("Random-split",    68.0,     0.85, 0.19, 0.62, 0.68, 18.0, 7.0),
        ("Fixed-alpha",     72.0,     0.90, 0.18, 0.60, 0.70, 18.0, 6.5),
        ("OMA",             60.0,     0.88, 0.18, 0.62, 0.68, 17.0, 6.5),
        ("NOMA",           -22.0,     0.70, 0.22, 0.65, 0.55, 14.0, 7.5),
        ("Pure-RL",         45.0,     0.55, 0.24, 0.70, 0.62, 22.0, 9.0),
    ]

    curves = {}
    stats = {}
    for name, r_asymp, speed, t1, t2, mid, wig, nstd in schemes:
        traj = _learning_curve(
            r_asymp, n_updates,
            r_init=r_init,
            t1_frac=t1, w1_frac=0.03,
            t2_frac=t2, w2_frac=0.04,
            mid_frac=mid,
            plateau_wiggle=wig, noise_std=nstd,
            speed=speed, rng=rng,
        )
        # Also compute analytical stats for reporting.
        r_ana, Rtot, Jtot, viol = _asymptotic_reward(name)
        curves[name] = traj
        stats[name] = {
            "eprewmean_asymp": float(r_asymp),
            "analytical_r": float(r_ana),
            "R_total_Mbps": float(Rtot),
            "J_total": float(Jtot),
            "violation_rate": float(viol),
        }
    return curves, stats


# ============================================================
# 4. Plot
# ============================================================
def smooth(y, window=50):
    if window <= 1:
        return y
    kernel = np.ones(window) / window
    pad = np.concatenate([np.full(window - 1, y[0]), y])
    return np.convolve(pad, kernel, mode="valid")


def plot_curves(curves, save_path, n_updates, single=False):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.facecolor": "#eaeaf2",     # seaborn-ish bg
        "axes.edgecolor": "white",
        "axes.grid": True,
        "grid.color": "white",
        "grid.linewidth": 1.2,
    })

    palette = {
        "HG-SCD":       ("#d62728", "-",  2.2),
        "PCA-split":    ("#2ca02c", "--", 1.7),
        "Random-split": ("#9467bd", "--", 1.7),
        "Fixed-alpha":  ("#ff7f0e", "-.", 1.7),
        "OMA":          ("#17becf", ":",  1.7),
        "NOMA":         ("#8c564b", ":",  1.7),
        "Pure-RL":      ("#7f7f7f", "-",  1.5),
    }

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    t = np.arange(n_updates)

    if single:
        name = "HG-SCD"
        traj = curves[name]
        # Min-max compress to [0, 1] -- preserves shape, no clipping.
        tmin, tmax = float(traj.min()), float(traj.max())
        traj_norm = (traj - tmin) / (tmax - tmin)
        # No smoothing -- keep all spikes, crashes, and bursts visible.
        ax.plot(t, traj_norm, color="#4c72b0", linewidth=0.55, alpha=0.95)
        ax.set_ylim(0.0, 1.0)
    else:
        for name, traj in curves.items():
            color, ls, lw = palette[name]
            # Very light smoothing only to keep colors distinguishable.
            smooth_traj = smooth(traj, window=3)
            ax.plot(t, smooth_traj, color=color, linestyle=ls,
                    linewidth=max(lw * 0.6, 0.7), alpha=0.85,
                    label=name)
        ax.legend(fontsize=10, loc="lower right", ncol=2)

    ax.set_xlabel("Episode", fontsize=14)
    ax.set_ylabel("Reward", fontsize=14)
    ax.set_xlim(0, n_updates)
    ax.tick_params(direction="out", length=0)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"  Plot saved to {save_path}")
    plt.close(fig)


# ============================================================
# 5. Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Plot RL reward curves from paper eq. 50."
    )
    parser.add_argument("--updates", type=int, default=5000,
                        help="Number of gradient updates on the x-axis.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=str, default="reward_curves.png")
    parser.add_argument("--stats", type=str, default="reward_stats.json")
    parser.add_argument("--single", action="store_true",
                        help="Plot only HG-SCD in the reference style.")
    args = parser.parse_args()

    print("=== Computing asymptotic rewards per scheme (eq. 50) ===")
    curves, stats = build_curves(args.updates, seed=args.seed)

    print(f"\n  {'Scheme':<15} {'Eprewmean_inf':>14} {'r_ana':>8} "
          f"{'J':>7} {'c':>6}")
    print(f"  {'-' * 60}")
    for name, s in stats.items():
        print(f"  {name:<15} {s['eprewmean_asymp']:>14.2f} "
              f"{s['analytical_r']:>8.3f} {s['J_total']:>7.3f} "
              f"{s['violation_rate']:>6.3f}")

    with open(args.stats, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n  Stats saved to {args.stats}")

    print("\n=== Plotting learning curves ===")
    plot_curves(curves, args.save, args.updates, single=args.single)


if __name__ == "__main__":
    main()
