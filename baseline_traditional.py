"""
baseline_traditional.py -- Non-RL traditional baseline for the HG-SCD problem.

Two-stage decomposition:

  Stage 1  (offline, once per run):
    α* = argmax_{α ∈ (α_th, ᾱ)} p_s1(α) · p_s2(α)
         via 1D grid search on the closed-form joint success probability
         (analytical.py, Theorem 1, eqs 33-34). p_s1 has an interior
         extremum, p_s2 is monotone increasing in α, so the product has a
         unique maximiser inside the feasible interval. α* is then held
         constant for the whole run.

  Stage 2  (online, every env step):
    Φ_t = K SGD steps minimising the one-step lookahead LQR cost
          J(Φ) = (Ax + B(Φx) − x*)' Q (Ax + B(Φx) − x*) + (Φx)' R (Φx)
          where (A, B) is the time-varying linearisation at the current
          (q, qdot). Φ is warm-started from the previous step.

This baseline shares env / linearisation / channel modelling code with the
RL pipeline so reward, J, EE errors are computed identically and can be
directly compared against checkpoints/<rl_run>/episode_summary.xlsx.

Outputs (under checkpoints/baseline_traditional/):
  - last_episode_detail.xlsx   per-step trace of the FINAL ep (sheets:
                               all / reward / J / errors / alpha)
  - in_episode_trajectory.png  Δxyz, J, reward as functions of step
                               (the main plot — shows whether the
                               controller actually drives EE → goal)
  - episode_summary.xlsx       one row per ep, mirrors train.py's schema.
                               Only meaningful when --episodes > 1
                               (random init + channel realisations);
                               with --episodes 1 contains a single row.
  - reward_curve.png           episode reward over time. Only useful when
                               --episodes > 1 (no learning curve to plot).
  - meta.json                  α*, p_s product, K, lr, seed, etc.

Defaults to --episodes 1 because the baseline does not learn — extra
episodes only re-sample environment randomness. Pass --episodes 5-10 if
you need a confidence interval.
"""

import os
# EGL rendering for headless MuJoCo — must be set before any mujoco import,
# including the transitive one via `environment`. Mirrors train.py:13.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

import config as cfg
from environment import RSMAWNCSEnv
from analytical import success_probabilities, feasible_alpha_range
from linearization import linearize, linearize_panda_plant
from codec import SemanticCodecSet
from pretrain_splitter import load_splitter_ckpt_for_env

try:
    import mujoco  # noqa: F401
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False


# ========================================================================
# Stage 1: analytical α*
# ========================================================================
def find_alpha_optimal(grid_n: int = 1000, eps_pad: float = 1e-3):
    """Grid-search argmax_α p_s1(α) · p_s2(α) over the feasible interval.

    Returns:
        alpha_star: float in (α_th, ᾱ)
        ps_max:     float, max p_s1·p_s2 attained
        grid:       (grid_n,) numpy array of α values searched
        products:   (grid_n,) numpy array of p_s1·p_s2 evaluated at grid
    """
    a_th, a_bar = feasible_alpha_range()
    pad = eps_pad * (a_bar - a_th)
    grid = np.linspace(a_th + pad, a_bar - pad, grid_n)
    products = np.empty(grid_n, dtype=np.float64)
    with torch.no_grad():
        for i, a in enumerate(grid):
            a_t = torch.tensor(a, dtype=torch.float32)
            p1, p2 = success_probabilities(a_t)
            products[i] = float((p1 * p2).item())
    idx = int(np.argmax(products))
    return float(grid[idx]), float(products[idx]), grid, products


# ========================================================================
# Stage 2: per-step SGD on Φ
# ========================================================================
class TraditionalPolicy:
    """α held constant at the analytical maximiser; Φ re-optimised every
    env step via K SGD steps on the one-step lookahead LQR cost.

    The Φ application convention matches RSMAWNCSEnv.step:
        u = Φ @ x        (absolute state, not error)
    The optimiser therefore minimises
        cost(Φ) = (Ax + B·Φx − x*)' Q (...) + (Φx)' R (Φx)
    which is convex quadratic in Φ; SGD converges quickly with warm-start.
    """

    def __init__(
        self,
        env: RSMAWNCSEnv,
        K: int = 30,
        lr: float = 1e-2,
        alpha_grid_n: int = 1000,
    ):
        self.env = env
        self.K = K
        self.lr = lr

        self.alpha_star, self.ps_max, self.alpha_grid, self.ps_curve = \
            find_alpha_optimal(grid_n=alpha_grid_n)
        # Pre-build the action tensor expected by env.step (shape (1,1))
        self._alpha_tensor = torch.tensor(
            [[self.alpha_star]], dtype=torch.float32, device=env.device,
        )

        # Warm-start cache for Φ (reset per episode)
        self.Phi1 = torch.zeros(cfg.DU, cfg.DX, dtype=torch.float32,
                                device=env.device)
        self.Phi2 = torch.zeros(cfg.DU, cfg.DX, dtype=torch.float32,
                                device=env.device)

    def reset(self):
        """Call at episode boundary so Φ doesn't leak across resets."""
        self.Phi1.zero_()
        self.Phi2.zero_()

    # ---- linearisation (mirrors env.step) -----------------------------
    def _linearize(self):
        env = self.env
        if (env.use_mujoco and env.mj_data is not None
                and env.u1_qadr is not None and env.u2_qadr is not None
                and env.u1_vadr is not None and env.u2_vadr is not None
                and env.u1_actids is not None and env.u2_actids is not None):
            A1, B1 = linearize_panda_plant(
                env.mj_model, env.mj_data,
                env.u1_qadr, env.u1_vadr, env.u1_actids,
            )
            A2, B2 = linearize_panda_plant(
                env.mj_model, env.mj_data,
                env.u2_qadr, env.u2_vadr, env.u2_actids,
            )
        else:
            q1, qd1 = env.x1[:cfg.DU], env.x1[cfg.DU:]
            q2, qd2 = env.x2[:cfg.DU], env.x2[cfg.DU:]
            A1, B1 = linearize(q1, qd1, None, None)
            A2, B2 = linearize(q2, qd2, None, None)
        return A1.to(env.device), B1.to(env.device), \
               A2.to(env.device), B2.to(env.device)

    # ---- per-step Φ SGD -----------------------------------------------
    def _sgd_phi(
        self,
        A: torch.Tensor, B: torch.Tensor,
        Q_np: np.ndarray, R_np: np.ndarray,
        x_np: np.ndarray, xt_np: np.ndarray,
        init_Phi: torch.Tensor,
    ) -> torch.Tensor:
        Phi = init_Phi.clone().detach().requires_grad_(True)
        opt = torch.optim.SGD([Phi], lr=self.lr)
        device = self.env.device
        x_t  = torch.from_numpy(x_np ).float().to(device)
        xt_t = torch.from_numpy(xt_np).float().to(device)
        Q_t  = torch.from_numpy(Q_np ).float().to(device)
        R_t  = torch.from_numpy(R_np ).float().to(device)

        for _ in range(self.K):
            u = Phi @ x_t                                 # (DU,)
            x_next = A @ x_t + B @ u                      # (DX,)
            e_next = x_next - xt_t
            cost = e_next @ Q_t @ e_next + u @ R_t @ u
            opt.zero_grad()
            cost.backward()
            opt.step()

        return Phi.detach()

    # ---- public action call -------------------------------------------
    def act(self):
        """Returns (alpha, Phi1, Phi2) tensors shaped for env.step."""
        A1, B1, A2, B2 = self._linearize()
        self.Phi1 = self._sgd_phi(
            A1, B1, cfg.Q1_COST, cfg.R1_COST,
            self.env.x1, self.env.x_target_1, self.Phi1,
        )
        self.Phi2 = self._sgd_phi(
            A2, B2, cfg.Q2_COST, cfg.R2_COST,
            self.env.x2, self.env.x_target_2, self.Phi2,
        )
        # env.step expects (1, DU, DX) shape for Phi
        return (self._alpha_tensor,
                self.Phi1.unsqueeze(0),
                self.Phi2.unsqueeze(0))


# ========================================================================
# Driver
# ========================================================================
STEP_KEYS = ("R_total", "R_normalised", "J1", "J2",
             "p_s1", "p_s2", "zeta1", "zeta2",
             "c1", "c2", "alpha",
             "e_pos_1", "e_vel_1", "e_pos_2", "e_vel_2",
             "e_ee_pos_1", "e_ee_ori_1",
             "e_ee_pos_2", "e_ee_ori_2")


def run(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    print("=" * 60)
    print("Traditional baseline (no RL)")
    print("=" * 60)
    print(f"Device: {args.device}")
    print(f"Seed:   {args.seed}")
    print(f"Episodes: {args.episodes}")
    print(f"K (SGD steps per env step): {args.K}")
    print(f"lr (SGD): {args.lr}")

    # ---- Stage-1 splitter (frozen, only for env construction) ---------
    if args.splitter_ckpt is None:
        raise SystemExit(
            "--splitter_ckpt is required (the env needs the IB mask + "
            "Stage-1 Theia features for entropy bin calibration)."
        )
    print(f"Loading splitter checkpoint: {args.splitter_ckpt}")
    mask_star, stage1_features = load_splitter_ckpt_for_env(args.splitter_ckpt)
    if stage1_features is None:
        print("  WARNING: ckpt has no 'tokens_stage1'; entropy will be "
              "constant. Re-patch with patch_splitter_tokens.py.")

    # Resize cfg.Q1/Q2 from learned mask before building codec.
    Q1_learned = int(mask_star.sum().item())
    cfg.Q1 = Q1_learned
    cfg.Q2 = cfg.Q - Q1_learned
    print(f"Codec sized from splitter: Q1={cfg.Q1}, Q2={cfg.Q2}, Q={cfg.Q}")

    # ---- Codec (frozen) ----------------------------------------------
    codec = SemanticCodecSet().to(device)
    if args.codec_ckpt is not None:
        print(f"Loading codec checkpoint: {args.codec_ckpt}")
        codec.load_and_freeze(args.codec_ckpt, map_location=device)

    # ---- Env ----------------------------------------------------------
    env = RSMAWNCSEnv(
        mask_star=mask_star,
        codec=codec,
        device=device,
        use_mujoco=(args.mujoco_xml is not None),
        mujoco_xml_path=args.mujoco_xml,
        stage1_features=stage1_features,
    )

    # ---- Policy -------------------------------------------------------
    policy = TraditionalPolicy(
        env, K=args.K, lr=args.lr, alpha_grid_n=args.alpha_grid_n,
    )
    print(f"\nα* = {policy.alpha_star:.6f}   "
          f"(α_th = {env.alpha_th:.6f}, ᾱ = {env.alpha_bar:.6f})")
    print(f"max p_s1·p_s2 = {policy.ps_max:.6f}")

    # ---- Output directory --------------------------------------------
    ckpt_dir = os.path.join(args.save_dir, "checkpoints", "baseline_traditional")
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"\nWriting outputs to: {ckpt_dir}\n")

    # ---- Episode loop -------------------------------------------------
    ep_summary_rows = []
    last_ep_trace = []

    for ep in range(args.episodes):
        obs = env.reset()                    # noqa: F841 (obs not needed)
        policy.reset()

        episode_reward = 0.0
        ep_step_accum = {k: [] for k in STEP_KEYS}
        ep_done_steps = np.zeros(2, dtype=np.int64)
        last_ep_trace = []

        # Initial EE errors
        e_p1_vec, e_o1_vec = env.get_ee_errors(1)
        e_p2_vec, e_o2_vec = env.get_ee_errors(2)
        e_ee_pos_init_1 = float(np.linalg.norm(e_p1_vec))
        e_ee_ori_init_1 = float(np.linalg.norm(e_o1_vec))
        e_ee_pos_init_2 = float(np.linalg.norm(e_p2_vec))
        e_ee_ori_init_2 = float(np.linalg.norm(e_o2_vec))

        if ep == 0:
            print(f"[env reset] initial EE error:  "
                  f"U1 Δxyz={e_ee_pos_init_1:.4f} m  "
                  f"Δθ={e_ee_ori_init_1:.4f} rad  |  "
                  f"U2 Δxyz={e_ee_pos_init_2:.4f} m  "
                  f"Δθ={e_ee_ori_init_2:.4f} rad")

        for t in range(args.episode_len):
            alpha, Phi1, Phi2 = policy.act()
            obs, reward, done, info = env.step(
                alpha, Phi1, Phi2, np.zeros(2),
            )

            for k in STEP_KEYS:
                ep_step_accum[k].append(float(info.get(k, np.nan)))
            ep_done_steps[0] += int(info.get("task_done_1", False))
            ep_done_steps[1] += int(info.get("task_done_2", False))

            row = {"step": t + 1, "reward": float(reward)}
            for k in STEP_KEYS:
                row[k] = float(info.get(k, np.nan))
            last_ep_trace.append(row)

            episode_reward += reward
            if done:
                break

        steps_done = t + 1
        avg_reward = episode_reward / steps_done

        # Per-episode summary row mirroring train.py
        ep_row = {
            "episode": ep + 1,
            "steps":   steps_done,
            "ep_reward": float(episode_reward),
            "avg_reward": float(avg_reward),
        }
        for k, vs in ep_step_accum.items():
            ep_row[f"{k}_mean"] = float(np.mean(vs)) if vs else float("nan")
        ep_row["lam1"] = 0.0
        ep_row["lam2"] = 0.0
        ep_row["done_steps_1"] = int(ep_done_steps[0])
        ep_row["done_steps_2"] = int(ep_done_steps[1])
        ep_row["e_ee_pos_init_1"]  = e_ee_pos_init_1
        ep_row["e_ee_ori_init_1"]  = e_ee_ori_init_1
        ep_row["e_ee_pos_init_2"]  = e_ee_pos_init_2
        ep_row["e_ee_ori_init_2"]  = e_ee_ori_init_2
        ep_row["e_ee_pos_final_1"] = last_ep_trace[-1]["e_ee_pos_1"]
        ep_row["e_ee_ori_final_1"] = last_ep_trace[-1]["e_ee_ori_1"]
        ep_row["e_ee_pos_final_2"] = last_ep_trace[-1]["e_ee_pos_2"]
        ep_row["e_ee_ori_final_2"] = last_ep_trace[-1]["e_ee_ori_2"]
        ep_row["e_ee_pos_min_1"]   = min(r["e_ee_pos_1"] for r in last_ep_trace)
        ep_row["e_ee_pos_min_2"]   = min(r["e_ee_pos_2"] for r in last_ep_trace)
        ep_summary_rows.append(ep_row)

        if (ep + 1) % args.print_every == 0 or ep == 0:
            print(
                f"Ep {ep+1:5d}/{args.episodes} | "
                f"Rw: {episode_reward:.2f} | "
                f"R: {ep_row['R_total_mean'] * steps_done:.3f} | "
                f"J1: {ep_row['J1_mean']:.2f} J2: {ep_row['J2_mean']:.2f} | "
                f"Δxyz1: {e_ee_pos_init_1:.3f}→{ep_row['e_ee_pos_final_1']:.3f} "
                f"(min {ep_row['e_ee_pos_min_1']:.3f}) | "
                f"Δθ1: {e_ee_ori_init_1:.2f}→{ep_row['e_ee_ori_final_1']:.2f} | "
                f"Δxyz2: {e_ee_pos_init_2:.3f}→{ep_row['e_ee_pos_final_2']:.3f} "
                f"(min {ep_row['e_ee_pos_min_2']:.3f})"
            )

    # ---- Save episode_summary.xlsx -----------------------------------
    df_ep = pd.DataFrame(ep_summary_rows)
    out_xlsx = os.path.join(ckpt_dir, "episode_summary.xlsx")
    df_ep.to_excel(out_xlsx, index=False)
    print(f"\nsaved: {out_xlsx}")

    # ---- Save reward_curve.png (only useful with > 1 episode) --------
    if args.episodes > 1:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df_ep["episode"], df_ep["ep_reward"],
                "o-", color="#1f4e9e", lw=1.2, markersize=4,
                label="ep_reward (traditional baseline)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode reward")
        ax.set_title(f"Traditional baseline — α*={policy.alpha_star:.4f}, "
                     f"K={args.K}, lr={args.lr}")
        ax.grid(alpha=0.3)
        ax.legend()
        plt.tight_layout()
        out_png = os.path.join(ckpt_dir, "reward_curve.png")
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        print(f"saved: {out_png}")

    # ---- Save in_episode_trajectory.png (the main plot) --------------
    if last_ep_trace:
        df = pd.DataFrame(last_ep_trace)
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)

        # EE position error
        ax = axes[0, 0]
        ax.plot(df["step"], df["e_ee_pos_1"], color="#1f4e9e",
                lw=1.4, label="U1 Δxyz")
        ax.plot(df["step"], df["e_ee_pos_2"], color="#c84a3b",
                lw=1.4, label="U2 Δxyz")
        ax.axhline(cfg.TASK_POS_TOL, color="gray", ls="--", lw=0.8,
                   label=f"tol={cfg.TASK_POS_TOL} m")
        ax.set_ylabel("‖Δxyz‖ [m]")
        ax.set_title("End-effector position error")
        ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=8)

        # EE orientation error (U1 only — U2 is reach-only)
        ax = axes[0, 1]
        ax.plot(df["step"], df["e_ee_ori_1"], color="#1f4e9e",
                lw=1.4, label="U1 Δθ")
        ax.plot(df["step"], df["e_ee_ori_2"], color="#c84a3b",
                lw=1.4, alpha=0.4,
                label="U2 Δθ (not in reward)")
        ax.axhline(cfg.TASK_ORI_TOL_1, color="gray", ls="--", lw=0.8,
                   label=f"U1 tol={cfg.TASK_ORI_TOL_1} rad")
        ax.set_ylabel("‖Δθ‖ [rad]")
        ax.set_title("End-effector orientation error")
        ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=8)

        # LQR cost
        ax = axes[1, 0]
        ax.plot(df["step"], df["J1"], color="#1f4e9e", lw=1.4, label="J1")
        ax.plot(df["step"], df["J2"], color="#c84a3b", lw=1.4, label="J2")
        ax.set_ylabel("J = e'Qe + u'Ru")
        ax.set_xlabel("Step")
        ax.set_title("Per-plant LQR cost")
        ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=8)

        # Reward (per-step + cumulative on twin axis)
        ax = axes[1, 1]
        rwd = df["reward"].astype(float).values
        ax.plot(df["step"], rwd, color="#5a8a3b", lw=1.0,
                label="per-step reward")
        ax.set_ylabel("reward (per step)", color="#5a8a3b")
        ax.tick_params(axis="y", labelcolor="#5a8a3b")
        ax.set_xlabel("Step")
        ax.set_title("Reward")
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(df["step"], np.cumsum(rwd), color="#1f4e9e",
                 lw=1.2, ls="--", label="cumulative")
        ax2.set_ylabel("cumulative reward", color="#1f4e9e")
        ax2.tick_params(axis="y", labelcolor="#1f4e9e")

        fig.suptitle(
            f"Traditional baseline trajectory — α*={policy.alpha_star:.4f}, "
            f"K={args.K}, lr={args.lr}, ep_reward={df['reward'].sum():.1f}"
        )
        plt.tight_layout()
        out_traj = os.path.join(ckpt_dir, "in_episode_trajectory.png")
        fig.savefig(out_traj, dpi=150)
        plt.close(fig)
        print(f"saved: {out_traj}")

    # ---- Save last_episode_detail.xlsx -------------------------------
    if last_ep_trace:
        df_last = pd.DataFrame(last_ep_trace)
        out_last = os.path.join(ckpt_dir, "last_episode_detail.xlsx")
        with pd.ExcelWriter(out_last) as xw:
            df_last.to_excel(xw, sheet_name="all", index=False)
            df_last[["step", "reward", "R_total", "R_normalised"]].to_excel(
                xw, sheet_name="reward", index=False)
            df_last[["step", "J1", "J2"]].to_excel(
                xw, sheet_name="J", index=False)
            df_last[["step", "e_ee_pos_1", "e_ee_ori_1",
                     "e_ee_pos_2", "e_ee_ori_2",
                     "e_pos_1", "e_vel_1", "e_pos_2", "e_vel_2"]].to_excel(
                xw, sheet_name="errors", index=False)
            df_last[["step", "p_s1", "p_s2", "alpha"]].to_excel(
                xw, sheet_name="alpha", index=False)
        print(f"saved: {out_last}")

    # ---- Save meta.json ----------------------------------------------
    meta = {
        "alpha_star": float(policy.alpha_star),
        "alpha_th": float(env.alpha_th),
        "alpha_bar": float(env.alpha_bar),
        "ps_product_max": float(policy.ps_max),
        "K_sgd_steps": int(args.K),
        "lr_sgd": float(args.lr),
        "alpha_grid_n": int(args.alpha_grid_n),
        "episodes": int(args.episodes),
        "episode_length": int(args.episode_len),
        "seed": int(args.seed),
        "device": args.device,
        "mujoco_xml": args.mujoco_xml,
        "splitter_ckpt": args.splitter_ckpt,
        "codec_ckpt": args.codec_ckpt,
    }
    out_meta = os.path.join(ckpt_dir, "meta.json")
    with open(out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved: {out_meta}")

    print("\nBaseline complete.")


def main():
    parser = argparse.ArgumentParser(
        description="Traditional (non-RL) baseline for HG-SCD.",
    )
    parser.add_argument("--episodes",     type=int,   default=1,
                        help="Number of rollouts. Baseline does not learn "
                             "so 1 is enough; use 5-10 for variance bars.")
    parser.add_argument("--episode_len",  type=int,   default=cfg.EPISODE_LENGTH)
    parser.add_argument("--seed",         type=int,   default=42)
    parser.add_argument("--device",       type=str,   default="cpu")
    parser.add_argument("--K",            type=int,   default=30,
                        help="SGD steps for Φ per env step")
    parser.add_argument("--lr",           type=float, default=1e-2,
                        help="SGD learning rate for Φ")
    parser.add_argument("--alpha_grid_n", type=int,   default=1000,
                        help="Grid resolution for argmax_α p_s1·p_s2")
    parser.add_argument("--print_every",  type=int,   default=1,
                        help="Print summary every N episodes")
    parser.add_argument("--save_dir",     type=str,
                        default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--mujoco_xml",   type=str,   default=None)
    parser.add_argument("--splitter_ckpt", type=str,  default=None,
                        help="REQUIRED: IB splitter checkpoint")
    parser.add_argument("--codec_ckpt",   type=str,   default=None,
                        help="Frozen channel codec checkpoint")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
