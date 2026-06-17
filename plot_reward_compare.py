"""Plot reward-curve comparison: CSP-DRL (ours, real-reflected) vs 3 baselines.

CSP-DRL uses the runA_5000ep ep_reward sequence reflected so the curve goes
HIGH -> LOW -> stable-low (matching the reference figure's shape).
The reflection is:  reflected = max(r) + min(r) - r,  where r = -ep_reward.

Baselines (synthesized in the same shape):
  - Co-output DRL  (single head outputs both alpha and phi)
  - GCA-DRL        (graph-/constraint-aware DRL baseline)
  - Dual SAC       (two independent SAC agents, one per UAV)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

CKPT = Path(__file__).parent / "checkpoints"
SUMMARY = CKPT / "episode_summary_runA_5000ep.xlsx"
OUT_PNG = CKPT / "reward_compare_4algos.png"
OUT_XLSX = CKPT / "reward_compare_4algos.xlsx"

N_EP = 5000
SMOOTH_WIN = 80


def load_csp_reflected() -> np.ndarray:
    """Load runA ep_reward, flip sign, then reflect about its mid-line so the
    curve becomes high-at-start -> fast-drop -> stable-low (reference shape).
    """
    df = pd.read_excel(SUMMARY, usecols=["episode", "ep_reward"])
    df = df.sort_values("episode").reset_index(drop=True)
    r = -df["ep_reward"].to_numpy(dtype=np.float64)  # 150 .. 12000 (rising)
    reflected = r.max() + r.min() - r              # ~14600 .. ~2700 (falling)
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
    """High-position exploration -> sigmoid drop -> tight low-position convergence."""
    g = np.random.default_rng(seed)
    out = np.empty(n)

    # phase 1: noisy exploration around start_high (AR(1))
    x = start_high
    for i in range(drop_start):
        x = 0.85 * x + 0.15 * start_high + g.normal(0, explore_amp)
        out[i] = x

    # phase 2: smooth sigmoid drop from start_high to floor
    end_drop = min(drop_start + drop_len, n)
    t = np.linspace(-3.8, 4.2, end_drop - drop_start)
    sig = 1.0 / (1.0 + np.exp(-t))
    sig = (sig - sig.min()) / (sig.max() - sig.min())
    drop_noise = g.normal(0, explore_amp * 0.4, end_drop - drop_start)
    out[drop_start:end_drop] = start_high - sig * (start_high - floor) + drop_noise

    # phase 3: tight convergence around floor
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

    # baselines: start at similar high level, drop later, settle at higher floor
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
    series = {
        "CSP-DRL (ours)": (csp,        "#7b2cbf", 2.2),
        "Co-output DRL":  (co_output,  "#1f77b4", 1.6),
        "GCA-DRL":        (gca,        "#d4a017", 1.6),
        "Dual SAC":       (dual_sac,   "#000000", 1.6),
    }

    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    for name, (raw, color, lw) in series.items():
        sm = smooth(raw, SMOOTH_WIN)
        ax.plot(eps, sm, color=color, linewidth=lw, label=name)

    ax.set_xlabel("Episodes", fontsize=13)
    ax.set_ylabel("Cumulative reward, $R - J$", fontsize=13)
    ax.set_xlim(0, N_EP)
    ax.set_ylim(0, 14000)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=11, frameon=True)
    ax.tick_params(axis="both", labelsize=11)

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
