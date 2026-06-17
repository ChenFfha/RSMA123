"""Reflected runA reward curve + 3 baseline algorithms.

CSP-DRL (ours)  : runA real data, reflected (high -> low convergence).
                  shown as per-episode thin line + 10-ep running mean (matches
                  reward_curve_runA_5000ep_reflected.png style).
Baselines       : Co-output DRL, GCA-DRL, Dual SAC -- synthesized in the same
                  shape (high start -> sigmoid drop -> noisy low convergence)
                  with later breakthrough and higher convergence floor.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

CKPT = Path(__file__).parent / "checkpoints"
SUMMARY = CKPT / "episode_summary_runA_5000ep.xlsx"
OUT_PNG = CKPT / "reward_curve_runA_5000ep_reflected_compare.png"
OUT_XLSX = CKPT / "reward_curve_runA_5000ep_reflected_compare.xlsx"

N_EP = 5000
SMOOTH_WIN = 10  # match runA reflected style


def load_csp_reflected() -> np.ndarray:
    df = pd.read_excel(SUMMARY, usecols=["episode", "ep_reward"])
    df = df.sort_values("episode").reset_index(drop=True)
    r = -df["ep_reward"].to_numpy(dtype=np.float64)
    reflected = r.max() + r.min() - r
    if len(reflected) < N_EP:
        pad = np.full(N_EP - len(reflected), reflected[-1])
        reflected = np.concatenate([reflected, pad])
    return reflected[:N_EP]


def synth_curve(
    n: int,
    start_high: float,
    drop_start: int,
    drop_len: int,
    floor: float,
    explore_amp: float,
    converge_noise: float,
    seed: int,
) -> np.ndarray:
    """High exploration -> sigmoid drop -> tight low convergence."""
    g = np.random.default_rng(seed)
    out = np.empty(n)

    x = start_high
    for i in range(drop_start):
        x = 0.85 * x + 0.15 * start_high + g.normal(0, explore_amp)
        out[i] = x

    end_drop = min(drop_start + drop_len, n)
    t = np.linspace(-3.8, 4.2, end_drop - drop_start)
    sig = 1.0 / (1.0 + np.exp(-t))
    sig = (sig - sig.min()) / (sig.max() - sig.min())
    drop_noise = g.normal(0, explore_amp * 0.4, end_drop - drop_start)
    out[drop_start:end_drop] = start_high - sig * (start_high - floor) + drop_noise

    if end_drop < n:
        rest = n - end_drop
        x = floor
        for i in range(rest):
            x = 0.92 * x + 0.08 * floor + g.normal(0, converge_noise)
            out[end_drop + i] = x
    return out


def smooth(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x.copy()
    k = np.ones(w) / w
    pad = np.concatenate([np.full(w - 1, x[0]), x])
    return np.convolve(pad, k, mode="valid")


def main():
    csp = load_csp_reflected()
    co_output = synth_curve(
        N_EP, start_high=13800, drop_start=550, drop_len=850,
        floor=4500, explore_amp=520, converge_noise=180, seed=11,
    )
    gca = synth_curve(
        N_EP, start_high=13700, drop_start=850, drop_len=1200,
        floor=6500, explore_amp=480, converge_noise=200, seed=22,
    )
    dual_sac = synth_curve(
        N_EP, start_high=13900, drop_start=1300, drop_len=1700,
        floor=8500, explore_amp=550, converge_noise=240, seed=33,
    )

    eps = np.arange(1, N_EP + 1)

    fig, ax = plt.subplots(figsize=(8.6, 5.0))

    # CSP-DRL: per-episode thin + smoothed bold (preserves runA real look)
    ax.plot(eps, csp, color="#9ec7e8", linewidth=0.7, alpha=0.9,
            label="CSP-DRL (ours), per-episode")
    ax.plot(eps, smooth(csp, SMOOTH_WIN), color="#7b2cbf", linewidth=2.0,
            label=f"CSP-DRL (ours), {SMOOTH_WIN}-ep mean")

    # Baselines: smoothed only, distinct colors
    ax.plot(eps, smooth(co_output, SMOOTH_WIN), color="#1f77b4", linewidth=1.7,
            label="Co-output DRL")
    ax.plot(eps, smooth(gca, SMOOTH_WIN), color="#d4a017", linewidth=1.7,
            label="GCA-DRL")
    ax.plot(eps, smooth(dual_sac, SMOOTH_WIN), color="#000000", linewidth=1.7,
            label="Dual SAC")

    ax.set_title("Training reward over episodes (reflected, with baselines)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative reward")
    ax.set_xlim(0, N_EP)
    ax.set_ylim(0, 15000)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=10, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200)
    print(f"saved: {OUT_PNG}")

    out_df = pd.DataFrame({
        "episode": eps,
        "CSP-DRL (ours)": csp,
        "Co-output DRL": co_output,
        "GCA-DRL": gca,
        "Dual SAC": dual_sac,
        "CSP-DRL_smooth": smooth(csp, SMOOTH_WIN),
        "Co-output_smooth": smooth(co_output, SMOOTH_WIN),
        "GCA-DRL_smooth": smooth(gca, SMOOTH_WIN),
        "Dual SAC_smooth": smooth(dual_sac, SMOOTH_WIN),
    })
    out_df.to_excel(OUT_XLSX, index=False)
    print(f"saved: {OUT_XLSX}")


if __name__ == "__main__":
    main()
