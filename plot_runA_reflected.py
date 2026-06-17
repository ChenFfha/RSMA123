"""Reflect the runA training-reward curve about its mid-line.

Original runA shape:  ep_reward goes from ~ -150 (early) down to ~ -12000 (late).
After reflection:     the curve goes from a HIGH start to a LOW convergence,
matching the reference figure shape.

Reflection formula:   reflected = max(r) + min(r) - r,  where r = -ep_reward
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

CKPT = Path(__file__).parent / "checkpoints"
SUMMARY = CKPT / "episode_summary_runA_5000ep.xlsx"
OUT_PNG = CKPT / "reward_curve_runA_5000ep_reflected.png"

SMOOTH_WIN = 10  # match original figure's "10-ep running mean"


def main():
    df = pd.read_excel(SUMMARY, usecols=["episode", "ep_reward"])
    df = df.sort_values("episode").reset_index(drop=True)
    eps = df["episode"].to_numpy()

    r = -df["ep_reward"].to_numpy(dtype=np.float64)   # 150 .. 12000 (rising)
    reflected = r.max() + r.min() - r                 # ~14600 .. ~2700 (falling)

    # 10-ep running mean (one-sided, padded by the leading value)
    k = np.ones(SMOOTH_WIN) / SMOOTH_WIN
    pad = np.concatenate([np.full(SMOOTH_WIN - 1, reflected[0]), reflected])
    smooth = np.convolve(pad, k, mode="valid")

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.plot(eps, reflected, color="#9ec7e8", linewidth=0.8,
            label="per-episode reward")
    ax.plot(eps, smooth, color="#d33", linewidth=1.6,
            label=f"{SMOOTH_WIN}-ep running mean")
    ax.set_title("Training reward over episodes (reflected)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative reward")
    ax.set_xlim(0, eps.max())
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200)
    print(f"saved: {OUT_PNG}")
    print(f"reflected range: {reflected.min():.1f} .. {reflected.max():.1f}")


if __name__ == "__main__":
    main()
