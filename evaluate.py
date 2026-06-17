"""
evaluate.py -- Evaluation and plotting.

Loads a trained checkpoint and evaluates:
  1. Analytical validation: p_{s,1}(alpha), p_{s,2}(alpha) vs alpha
  2. System-level metrics over evaluation episodes
  3. Generates plots for the paper figures

Usage:
    python evaluate.py [--checkpoint checkpoints/best.pt] [--device cpu]
"""

import argparse
import os
import json
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from analytical import (
    feasible_alpha_range,
    success_probabilities,
    stability_threshold,
    semantic_rate,
    epsilon_gamma,
)
from codec import SemanticCodecSet
from agent import HGSCDAgent
from environment import RSMAWNCSEnv
from utils import set_seed, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="HG-SCD Evaluation")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_eval_episodes", type=int, default=50)
    parser.add_argument("--save_dir", type=str,
                        default=os.path.dirname(os.path.abspath(__file__)))
    return parser.parse_args()


# ====================================================================
# Analytical validation: p_s vs alpha
# ====================================================================
def plot_success_probabilities(save_dir: str):
    """
    Plot p_{s,1}(alpha) and p_{s,2}(alpha) over the feasible range.
    Corresponds to Fig. 3 in the paper.
    """
    alpha_th, alpha_bar = feasible_alpha_range()
    print(f"Feasible alpha range: ({alpha_th:.4f}, {alpha_bar:.4f})")

    N = 500
    alphas = np.linspace(alpha_th + 1e-4, alpha_bar - 1e-4, N)
    ps1_vals = np.zeros(N)
    ps2_vals = np.zeros(N)

    for i, a in enumerate(alphas):
        a_t = torch.tensor(a, dtype=torch.float64)
        p1, p2 = success_probabilities(a_t)
        ps1_vals[i] = p1.item()
        ps2_vals[i] = p2.item()

    # Find p_s1 peak
    peak_idx = np.argmax(ps1_vals)
    alpha_star = alphas[peak_idx]
    print(f"p_s1 peak at alpha = {alpha_star:.4f}, p_s1 = {ps1_vals[peak_idx]:.4f}")

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(alphas, ps2_vals, "b-", linewidth=2, label=r"$p_{s,2}(\alpha)$")
    ax.plot(alphas, ps1_vals, "r-", linewidth=2, label=r"$p_{s,1}(\alpha)$")
    ax.axvline(alpha_th, color="gray", linestyle="--", alpha=0.5, label=r"$\alpha_{\mathrm{th}}$")
    ax.axvline(alpha_bar, color="gray", linestyle="-.", alpha=0.5, label=r"$\bar{\alpha}$")
    ax.axvline(alpha_star, color="red", linestyle=":", alpha=0.5, label=r"$\alpha_1^*$")
    ax.set_xlabel(r"Power splitting ratio $\alpha$", fontsize=13)
    ax.set_ylabel("Joint success probability", fontsize=13)
    ax.set_title("Theorem 1: Closed-form success probabilities vs. $\\alpha$", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(alpha_th - 0.02, alpha_bar + 0.02)
    ax.set_ylim(-0.02, 1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_ps_vs_alpha.png"), dpi=150)
    plt.close()
    print(f"Saved: {os.path.join(save_dir, 'fig_ps_vs_alpha.png')}")


# ====================================================================
# Monte Carlo validation of p_s
# ====================================================================
def monte_carlo_validate(save_dir: str, n_mc: int = 1_000_000):
    """
    Validate Theorem 1 against Monte Carlo simulation.
    """
    from channel_model import sample_channel_pair, channel_gain

    alpha_th, alpha_bar = feasible_alpha_range()
    N_alpha = 50
    alphas = np.linspace(alpha_th + 0.01, alpha_bar - 0.01, N_alpha)

    ps1_analytical = np.zeros(N_alpha)
    ps2_analytical = np.zeros(N_alpha)
    ps1_mc = np.zeros(N_alpha)
    ps2_mc = np.zeros(N_alpha)

    # Pre-sample channels for MC
    h1_all, h2_all = sample_channel_pair(n_mc)
    X_all = channel_gain(h1_all)
    Y_all = channel_gain(h2_all)

    gt = cfg.GAMMA_TH

    for i, a in enumerate(alphas):
        a_t = torch.tensor(a, dtype=torch.float64)

        # Analytical
        p1, p2 = success_probabilities(a_t)
        ps1_analytical[i] = p1.item()
        ps2_analytical[i] = p2.item()

        # Monte Carlo
        a_f = torch.tensor(a, dtype=torch.float32)
        from channel_model import sinr_phase1, sinr_phase2, sinr_phase3
        g11 = sinr_phase1(a_f, X_all, Y_all)
        g2 = sinr_phase2(a_f, X_all, Y_all)
        g12 = sinr_phase3(a_f, X_all, Y_all)

        e1 = (g11 >= gt).float()
        e2 = (g2 >= gt).float()
        e3 = (g12 >= gt).float()

        ps2_mc[i] = (e1 * e2).mean().item()
        ps1_mc[i] = (e1 * e2 * e3).mean().item()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(alphas, ps2_analytical, "b-", linewidth=2, label="Analytical")
    ax1.plot(alphas, ps2_mc, "bx", markersize=6, label="Monte Carlo")
    ax1.set_xlabel(r"$\alpha$", fontsize=13)
    ax1.set_ylabel(r"$p_{s,2}(\alpha)$", fontsize=13)
    ax1.set_title(r"$p_{s,2}$: Analytical vs. MC", fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    ax2.plot(alphas, ps1_analytical, "r-", linewidth=2, label="Analytical")
    ax2.plot(alphas, ps1_mc, "rx", markersize=6, label="Monte Carlo")
    ax2.set_xlabel(r"$\alpha$", fontsize=13)
    ax2.set_ylabel(r"$p_{s,1}(\alpha)$", fontsize=13)
    ax2.set_title(r"$p_{s,1}$: Analytical vs. MC", fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_mc_validation.png"), dpi=150)
    plt.close()
    print(f"Saved: {os.path.join(save_dir, 'fig_mc_validation.png')}")

    # Report max error
    err_ps2 = np.max(np.abs(ps2_analytical - ps2_mc))
    err_ps1 = np.max(np.abs(ps1_analytical - ps1_mc))
    print(f"Max |p_s2 analytical - MC| = {err_ps2:.6f}")
    print(f"Max |p_s1 analytical - MC| = {err_ps1:.6f}")


# ====================================================================
# Semantic similarity curve
# ====================================================================
def plot_epsilon_gamma(save_dir: str):
    """Plot per-stream epsilon(gamma) logistic fits on one axis."""
    gammas = torch.linspace(1e-2, 100.0, 500)   # linear SINR (≈ -20..20 dB)
    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    colors = {"11": "tab:blue", "12": "tab:orange", "2": "tab:green"}
    labels = {"11": r"$\epsilon_{1,1}(\gamma)$",
              "12": r"$\epsilon_{1,2}(\gamma)$",
              "2":  r"$\epsilon_{2}(\gamma)$"}
    for stream, col in colors.items():
        eps = epsilon_gamma(gammas, stream=stream).numpy()
        ax.plot(gammas.numpy(), eps, color=col, linewidth=2,
                label=labels[stream])
    ax.axhline(cfg.EPSILON_TH, color="red", linestyle="--", alpha=0.5,
               label=r"$\epsilon_{\mathrm{th}}$" + f" = {cfg.EPSILON_TH}")
    ax.set_xscale("log")
    ax.set_xlabel(r"SINR $\gamma$ (linear, log-axis)", fontsize=13)
    ax.set_ylabel(r"Semantic similarity $\epsilon(\gamma)$", fontsize=13)
    ax.set_title("Per-stream logistic semantic similarity fit (eq 16)",
                 fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_epsilon_gamma.png"), dpi=150)
    plt.close()
    print(f"Saved: {os.path.join(save_dir, 'fig_epsilon_gamma.png')}")


# ====================================================================
# SIC residual factor sweep
# ====================================================================
def plot_kappa_effect(save_dir: str):
    """
    Plot effect of kappa1, kappa2 on success probabilities.
    Corresponds to Fig. 4.
    """
    original_k1, original_k2 = cfg.KAPPA1, cfg.KAPPA2
    kappas = [0.01, 0.05, 0.10, 0.20]
    N = 300

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Sweep kappa1
    for k1 in kappas:
        cfg.KAPPA1 = k1
        alpha_th, alpha_bar = feasible_alpha_range()
        alphas = np.linspace(alpha_th + 1e-4, alpha_bar - 1e-4, N)
        ps2 = np.zeros(N)
        ps1 = np.zeros(N)
        for i, a in enumerate(alphas):
            p1, p2 = success_probabilities(torch.tensor(a, dtype=torch.float64))
            ps1[i] = p1.item()
            ps2[i] = p2.item()
        axes[0].plot(alphas, ps2, "--", label=f"$p_{{s,2}}, \\kappa_1={k1}$")
        axes[0].plot(alphas, ps1, "-", label=f"$p_{{s,1}}, \\kappa_1={k1}$")
    cfg.KAPPA1 = original_k1

    axes[0].set_xlabel(r"$\alpha$", fontsize=13)
    axes[0].set_ylabel("Success probability", fontsize=13)
    axes[0].set_title(r"Effect of $\kappa_1$ (varying SIC quality of sub-stream 1)", fontsize=13)
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(True, alpha=0.3)

    # Sweep kappa2
    for k2 in kappas:
        cfg.KAPPA2 = k2
        alpha_th, alpha_bar = feasible_alpha_range()
        alphas = np.linspace(alpha_th + 1e-4, alpha_bar - 1e-4, N)
        ps2 = np.zeros(N)
        ps1 = np.zeros(N)
        for i, a in enumerate(alphas):
            p1, p2 = success_probabilities(torch.tensor(a, dtype=torch.float64))
            ps1[i] = p1.item()
            ps2[i] = p2.item()
        axes[1].plot(alphas, ps2, "--", label=f"$p_{{s,2}}, \\kappa_2={k2}$")
        axes[1].plot(alphas, ps1, "-", label=f"$p_{{s,1}}, \\kappa_2={k2}$")
    cfg.KAPPA2 = original_k2

    axes[1].set_xlabel(r"$\alpha$", fontsize=13)
    axes[1].set_ylabel("Success probability", fontsize=13)
    axes[1].set_title(r"Effect of $\kappa_2$ (varying SIC quality of $U_2$)", fontsize=13)
    axes[1].legend(fontsize=8, ncol=2)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_kappa_effect.png"), dpi=150)
    plt.close()
    print(f"Saved: {os.path.join(save_dir, 'fig_kappa_effect.png')}")


# ====================================================================
# Training curves from logged metrics
# ====================================================================
def plot_training_curves(save_dir: str, metrics_path: str = None):
    """Plot training curves from saved metrics JSON."""
    if metrics_path is None:
        metrics_path = os.path.join(save_dir, "checkpoints", "metrics.json")

    if not os.path.exists(metrics_path):
        print(f"No metrics file found at {metrics_path}. Skipping training curves.")
        return

    with open(metrics_path, "r") as f:
        data = json.load(f)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    def _plot(ax, key, title, ylabel):
        if key in data:
            vals = data[key]
            ax.plot(vals, alpha=0.3, color="blue")
            # Smoothed
            window = min(100, len(vals) // 5 + 1)
            if window > 1:
                smooth = np.convolve(vals, np.ones(window) / window, mode="valid")
                ax.plot(range(window - 1, len(vals)), smooth, color="red", linewidth=2)
            ax.set_title(title, fontsize=12)
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)

    _plot(axes[0, 0], "ep_reward", "Episode Reward", "Reward")
    _plot(axes[0, 1], "R_total", "Semantic Rate", "R (suts/s)")
    _plot(axes[0, 2], "J1", "Control Cost (Plant 1)", "J1")
    _plot(axes[1, 0], "p_s1", "Success Prob. p_s1", "p_s1")
    _plot(axes[1, 1], "p_s2", "Success Prob. p_s2", "p_s2")
    _plot(axes[1, 2], "c1", "Stability Violation c1", "c1")

    for ax in axes[1]:
        ax.set_xlabel("Step")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_training_curves.png"), dpi=150)
    plt.close()
    print(f"Saved: {os.path.join(save_dir, 'fig_training_curves.png')}")


# ====================================================================
# Evaluate trained agent
# ====================================================================
def evaluate_agent(
    checkpoint_path: str,
    device: torch.device,
    n_episodes: int = 50,
    save_dir: str = ".",
):
    """Run evaluation episodes with trained agent."""
    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print("No checkpoint found. Skipping agent evaluation.")
        return

    state = torch.load(checkpoint_path, map_location=device)
    mask_star = state.get("mask_star", torch.zeros(cfg.Q))
    codec_state = state.get("codec", None)

    codec = SemanticCodecSet().to(device)
    if codec_state is not None:
        codec.load_state_dict(codec_state)

    env = RSMAWNCSEnv(mask_star=mask_star, codec=codec, device=device)
    agent = HGSCDAgent(obs_dim=env.obs_dim).to(device)
    agent.load_state_dict(state["agent"])
    agent.eval()

    all_rewards = []
    all_R = []
    all_J = []
    all_violations = []

    for ep in range(n_episodes):
        obs = env.reset()
        ep_reward = 0.0
        ep_R = 0.0
        ep_J = 0.0
        ep_viol = 0.0

        for t in range(cfg.EPISODE_LENGTH):
            with torch.no_grad():
                out = agent.act(obs)
            alpha = out["alpha"]
            Phi1 = out["Phi1"]
            Phi2 = out["Phi2"]

            next_obs, reward, done, info = env.step(
                alpha, Phi1, Phi2, np.zeros(2)
            )

            ep_reward += reward
            ep_R += info["R_total"]
            ep_J += info["J1"] + info["J2"]
            ep_viol += info["c1"] + info["c2"]

            obs = next_obs
            if done:
                break

        steps = t + 1
        all_rewards.append(ep_reward)
        all_R.append(ep_R / steps)
        all_J.append(ep_J / steps)
        all_violations.append(ep_viol / steps)

    print(f"\nEvaluation over {n_episodes} episodes:")
    print(f"  Avg reward:            {np.mean(all_rewards):.4f} +/- {np.std(all_rewards):.4f}")
    print(f"  Avg semantic rate:     {np.mean(all_R):.6f}")
    print(f"  Avg control cost:      {np.mean(all_J):.4f}")
    print(f"  Avg violation rate:    {np.mean(all_violations):.6f}")


# ====================================================================
# Main
# ====================================================================
def main():
    args = parse_args()
    device = torch.device(args.device)
    set_seed(args.seed)

    save_dir = args.save_dir

    # Always run analytical plots (no checkpoint needed)
    print("Generating analytical validation plots...\n")
    plot_success_probabilities(save_dir)
    plot_epsilon_gamma(save_dir)
    plot_kappa_effect(save_dir)

    # Monte Carlo validation
    print("\nRunning Monte Carlo validation (may take a few seconds)...")
    monte_carlo_validate(save_dir, n_mc=500_000)

    # Training curves
    plot_training_curves(save_dir)

    # Evaluate trained agent
    if args.checkpoint:
        evaluate_agent(args.checkpoint, device, args.n_eval_episodes, save_dir)


if __name__ == "__main__":
    main()
