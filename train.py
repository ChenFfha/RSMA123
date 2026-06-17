"""
train.py -- Main training script (Stage 1 + Stage 2).

Stage 1: Offline IB splitter training.
Stage 2: Joint RL training with DrQ-v2 (DDPG-style, n-step, scheduled
         exploration noise) on the RSMA-WNCS env. Replaces the prior
         DSAC-T / HG-SCD hybrid-gradient implementation.

Usage:
    python train.py [--seed 42] [--device cpu] [--episodes 5000]
"""

import os
# EGL rendering for headless MuJoCo — must be set before any mujoco import.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import torch
import numpy as np

import config as cfg
from splitter import train_splitter
from codec import SemanticCodecSet
from agent import DrQv2Agent
from environment import RSMAWNCSEnv
from utils import (
    NStepReplayBuffer,
    HERReplayBuffer,
    RunningNormalizer,
    MetricLogger,
    set_seed,
    save_checkpoint,
    schedule,
)


def parse_args():
    parser = argparse.ArgumentParser(description="DrQ-v2 RSMA-WNCS Training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--episodes", type=int, default=cfg.N_EPISODES)
    parser.add_argument("--episode_len", type=int, default=cfg.EPISODE_LENGTH)
    parser.add_argument("--save_dir", type=str,
                        default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--mujoco_xml", type=str, default=None,
                        help="Path to Franka Panda MuJoCo XML")
    parser.add_argument("--splitter_ckpt", type=str, default=None,
                        help="Path to pretrain_splitter checkpoint.")
    parser.add_argument("--codec_ckpt", type=str, default=None,
                        help="Path to pretrain_codec checkpoint.")
    return parser.parse_args()


# ====================================================================
# Stage 1: Offline IB splitter (synthetic fallback)
# ====================================================================
def stage1_splitter(device: torch.device):
    """Synthetic-data fallback. Real runs must pass --splitter_ckpt."""
    print("=" * 60)
    print("Stage 1: Offline IB Splitter Training  [SYNTHETIC PLACEHOLDER]")
    print("!" * 60)
    print("!!  WARNING: No --splitter_ckpt provided; using torch.randn data.")
    print("!!  Stage-2 metrics from this run are NOT comparable.")
    print("!" * 60)

    N_data = 5000
    feature_dataset = torch.randn(N_data, cfg.Q)
    target_dataset = torch.randn(N_data, cfg.DX)

    splitter, mask_star, _history = train_splitter(
        feature_dataset, target_dataset,
        epochs=cfg.SPLITTER_EPOCHS, batch_size=cfg.SPLITTER_BATCH,
        lr=cfg.SPLITTER_LR, device=device,
    )
    return splitter, mask_star


# ====================================================================
# Stage 2: DrQ-v2 RL training
# ====================================================================
def stage2_rl(
    mask_star: torch.Tensor,
    device: torch.device,
    args,
    stage1_features=None,
):
    print("\n" + "=" * 60)
    print("Stage 2: Joint RL Training (DrQ-v2)")
    print("=" * 60)

    # ---- codec ----
    Q1_learned = int(mask_star.sum().item())
    cfg.Q1 = Q1_learned
    cfg.Q2 = cfg.Q - Q1_learned
    print(f"Codec sized from splitter: Q1={cfg.Q1}, Q2={cfg.Q2}, Q={cfg.Q}")

    codec = SemanticCodecSet().to(device)
    codec_frozen = getattr(args, "codec_ckpt", None) is not None
    if codec_frozen:
        print(f"Loading codec checkpoint: {args.codec_ckpt}")
        codec.load_and_freeze(args.codec_ckpt, map_location=device)

    # ---- env ----
    env = RSMAWNCSEnv(
        mask_star=mask_star,
        codec=codec,
        device=device,
        use_mujoco=(args.mujoco_xml is not None),
        mujoco_xml_path=args.mujoco_xml,
        stage1_features=stage1_features,
    )

    obs_dim = env.obs_dim
    act_dim = 1 + 4 * cfg.DU       # 29 — α + (Kp1, Kd1, Kp2, Kd2)

    # ---- agent + optimisers ----
    agent = DrQv2Agent(obs_dim=obs_dim).to(device)
    actor_params = list(agent.actor.parameters())
    critic_params = list(agent.critic.parameters())
    codec_params = [] if codec_frozen else list(codec.parameters())

    optimizer_actor = torch.optim.Adam(actor_params + codec_params, lr=cfg.ACTOR_LR)
    optimizer_critic = torch.optim.Adam(critic_params, lr=cfg.CRITIC_LR)

    # ---- replay buffer ----
    # "sparse" reward → HER buffer (1-step, relabel goals at sample time).
    # Other reward styles → NStepReplayBuffer (γ^n target).
    use_her = (cfg.REWARD_STYLE == "sparse")
    if use_her:
        buffer = HERReplayBuffer(
            capacity=cfg.REPLAY_BUFFER_SIZE,
            obs_dim=obs_dim,
            act_dim=act_dim,
            k_relabel=cfg.HER_K,
            pos_tol=cfg.SPARSE_POS_TOL,
        )
        discount_n = cfg.GAMMA_RL                       # n=1 under HER
    else:
        buffer = NStepReplayBuffer(
            capacity=cfg.REPLAY_BUFFER_SIZE,
            obs_dim=obs_dim,
            act_dim=act_dim,
            n_step=cfg.NSTEP,
            gamma=cfg.GAMMA_RL,
        )
        discount_n = cfg.GAMMA_RL ** cfg.NSTEP

    # ---- observation normaliser ----
    obs_normalizer = RunningNormalizer(obs_dim)

    # ---- logger ----
    logger = MetricLogger(window=100)

    use_amp = (device.type == "cuda")

    ep_summary_rows = []
    last_ep_trace = []

    total_steps = 0
    best_reward = -np.inf

    STEP_KEYS = (
        "R_total", "R_normalised", "J1", "J2",
        "p_s1", "p_s2", "zeta1", "zeta2",
        "c1", "c2", "alpha", "stddev",
        "e_pos_1", "e_vel_1", "e_pos_2", "e_vel_2",
        "e_ee_pos_1", "e_ee_ori_1", "e_ee_pos_2", "e_ee_ori_2",
        "Phi1_norm", "Phi2_norm",
        "Phi1_eff_norm", "Phi2_eff_norm",
        "Phi1_lqr_norm", "Phi2_lqr_norm",
        "Phi1_delta_norm", "Phi2_delta_norm",
        "u1_norm", "u2_norm",
    )

    print(f"[setup] act_dim={act_dim}  obs_dim={obs_dim}  "
          f"γ={cfg.GAMMA_RL}  γ^n={discount_n:.4f}  "
          f"n_step={cfg.NSTEP}  σ_schedule={cfg.STDDEV_SCHEDULE}  "
          f"seed_steps={cfg.NUM_SEED_STEPS}  reward_style={cfg.REWARD_STYLE}")

    # Dummy lambda — env.step still accepts it for back-compat with the
    # "paper" reward branch; under "drqv2" it's ignored.
    LAMBDA_ZEROS = np.zeros(2)

    for ep in range(args.episodes):
        obs = env.reset()
        episode_reward = 0.0
        ep_step_accum = {k: [] for k in STEP_KEYS}
        ep_done_steps = np.zeros(2, dtype=np.int64)
        last_ep_trace = []
        ep_train_diag = {
            "actor_loss": [],
            "critic_loss": [],
            "actor_grad_norm": [],
            "critic_grad_norm": [],
        }

        e_ee_p1_vec, e_ee_o1_vec = env.get_ee_errors(1)
        e_ee_p2_vec, e_ee_o2_vec = env.get_ee_errors(2)
        e_ee_pos_init_1 = float(np.linalg.norm(e_ee_p1_vec))
        e_ee_ori_init_1 = float(np.linalg.norm(e_ee_o1_vec))
        e_ee_pos_init_2 = float(np.linalg.norm(e_ee_p2_vec))
        e_ee_ori_init_2 = float(np.linalg.norm(e_ee_o2_vec))
        e_pos_init_1 = float(np.linalg.norm((env.x1 - env.x_target_1)[:cfg.DU]))
        e_pos_init_2 = float(np.linalg.norm((env.x2 - env.x_target_2)[:cfg.DU]))
        if ep == 0:
            print(f"[env reset] initial EE error:  "
                  f"U1 Δxyz={e_ee_pos_init_1:.4f} m  Δθ={e_ee_ori_init_1:.4f} rad  |  "
                  f"U2 Δxyz={e_ee_pos_init_2:.4f} m  Δθ={e_ee_ori_init_2:.4f} rad")

        for t in range(args.episode_len):
            total_steps += 1

            # ---- obs normalise ----
            obs_np = obs.detach().cpu().numpy().squeeze(0)
            obs_normalizer.update(obs_np)
            obs_norm = obs_normalizer.normalize(obs)

            # ---- noise schedule + action ----
            stddev = schedule(cfg.STDDEV_SCHEDULE, total_steps)

            if total_steps < cfg.NUM_SEED_STEPS:
                # Uniform-random a_norm ∈ [-1, 1]^29 for the seed phase.
                a_norm = torch.empty(1, act_dim, device=device).uniform_(-1.0, 1.0)
                out = agent._decode(a_norm)
            else:
                with torch.no_grad():
                    out = agent.act(obs_norm, stddev)
                a_norm = out["a_norm"]

            # ---- env step ----
            next_obs, reward, done, info = env.step(
                out["alpha"], out["Kp1"], out["Kd1"], out["Kp2"], out["Kd2"],
                LAMBDA_ZEROS,
            )

            # ---- store transition ----
            # HER buffer stores RAW obs (so it can rewrite the Δxyz subvector
            # in physical units before normalising at sample time). NStep
            # buffer stores already-normalised obs.
            next_obs_norm = obs_normalizer.normalize(next_obs)
            if use_her:
                achieved_next = np.concatenate(
                    [info["achieved_pos_1"], info["achieved_pos_2"]]
                ).astype(np.float32)
                desired = np.concatenate(
                    [info["desired_pos_1"], info["desired_pos_2"]]
                ).astype(np.float32)
                buffer.push(obs, a_norm, float(reward),
                            next_obs, float(done),
                            achieved_next, desired)
            else:
                buffer.push(obs_norm, a_norm, float(reward),
                            next_obs_norm, float(done))

            # ---- RL updates ----
            if (len(buffer) >= cfg.BATCH_SIZE
                    and total_steps >= cfg.NUM_SEED_STEPS
                    and total_steps % cfg.UPDATE_EVERY == 0):
                if use_her:
                    batch_obs, batch_act, batch_rew, batch_next, batch_done = \
                        buffer.sample(cfg.BATCH_SIZE, device,
                                      obs_normalizer=obs_normalizer)
                else:
                    batch_obs, batch_act, batch_rew, batch_next, batch_done = \
                        buffer.sample(cfg.BATCH_SIZE, device)

                # critic
                with torch.autocast(device_type=device.type,
                                    dtype=torch.bfloat16, enabled=use_amp):
                    critic_loss = agent.update_critic(
                        batch_obs, batch_act, batch_rew,
                        discount_n, batch_next, batch_done, stddev,
                    )
                if torch.isfinite(critic_loss):
                    optimizer_critic.zero_grad()
                    critic_loss.backward()
                    critic_gn = torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
                    if torch.isfinite(critic_gn):
                        optimizer_critic.step()
                        ep_train_diag["critic_grad_norm"].append(float(critic_gn))
                    ep_train_diag["critic_loss"].append(float(critic_loss.item()))

                # actor
                with torch.autocast(device_type=device.type,
                                    dtype=torch.bfloat16, enabled=use_amp):
                    actor_loss = agent.update_actor(batch_obs, stddev)
                if torch.isfinite(actor_loss):
                    optimizer_actor.zero_grad()
                    actor_loss.backward()
                    actor_gn = torch.nn.utils.clip_grad_norm_(
                        actor_params + codec_params, 1.0)
                    if torch.isfinite(actor_gn):
                        optimizer_actor.step()
                        ep_train_diag["actor_grad_norm"].append(float(actor_gn))
                    ep_train_diag["actor_loss"].append(float(actor_loss.item()))

                # target sync
                agent.update_targets(cfg.TAU_TARGET)

                logger.log("critic_loss", float(critic_loss.item()))
                logger.log("actor_loss", float(actor_loss.item()))

            # ---- step logging ----
            logger.log("reward", reward)
            logger.log("stddev", stddev)
            for k in ("R_total", "J1", "J2", "p_s1", "p_s2", "zeta1", "zeta2",
                      "c1", "c2", "e_pos_1", "e_pos_2", "e_vel_1", "e_vel_2",
                      "e_ee_pos_1", "e_ee_pos_2", "e_ee_ori_1", "e_ee_ori_2"):
                logger.log(k, info[k])

            # episode-level accumulator (info has all step-keys; stddev added separately)
            for k in STEP_KEYS:
                if k == "stddev":
                    ep_step_accum[k].append(float(stddev))
                else:
                    ep_step_accum[k].append(float(info.get(k, np.nan)))
            ep_done_steps[0] += int(info.get("task_done_1", False))
            ep_done_steps[1] += int(info.get("task_done_2", False))

            trace_row = {"step": t + 1, "reward": float(reward)}
            for k in STEP_KEYS:
                trace_row[k] = (float(stddev) if k == "stddev"
                                else float(info.get(k, np.nan)))
            last_ep_trace.append(trace_row)

            episode_reward += reward
            obs = next_obs

            if done:
                break

        # ---- episode summary ----
        avg_reward = episode_reward / (t + 1)
        logger.log("ep_reward", episode_reward)

        ep_row = {
            "episode": ep + 1,
            "steps": t + 1,
            "ep_reward": float(episode_reward),
            "avg_reward": float(avg_reward),
        }
        for k, vs in ep_step_accum.items():
            ep_row[f"{k}_mean"] = float(np.mean(vs)) if vs else float("nan")
        ep_row["done_steps_1"] = int(ep_done_steps[0])
        ep_row["done_steps_2"] = int(ep_done_steps[1])
        for k, vs in ep_train_diag.items():
            ep_row[f"{k}_mean"] = float(np.mean(vs)) if vs else float("nan")

        def _summary(key, init_val):
            vs = ep_step_accum[key]
            return (init_val,
                    float(vs[-1]) if vs else float("nan"),
                    float(np.min(vs)) if vs else float("nan"))

        (ep_row["e_ee_pos_1_init"], ep_row["e_ee_pos_1_final"],
         ep_row["e_ee_pos_1_min"]) = _summary("e_ee_pos_1", e_ee_pos_init_1)
        (ep_row["e_ee_pos_2_init"], ep_row["e_ee_pos_2_final"],
         ep_row["e_ee_pos_2_min"]) = _summary("e_ee_pos_2", e_ee_pos_init_2)
        (ep_row["e_ee_ori_1_init"], ep_row["e_ee_ori_1_final"],
         ep_row["e_ee_ori_1_min"]) = _summary("e_ee_ori_1", e_ee_ori_init_1)
        (ep_row["e_ee_ori_2_init"], ep_row["e_ee_ori_2_final"],
         ep_row["e_ee_ori_2_min"]) = _summary("e_ee_ori_2", e_ee_ori_init_2)
        (ep_row["e_pos_1_init"], ep_row["e_pos_1_final"],
         ep_row["e_pos_1_min"]) = _summary("e_pos_1", e_pos_init_1)
        (ep_row["e_pos_2_init"], ep_row["e_pos_2_final"],
         ep_row["e_pos_2_min"]) = _summary("e_pos_2", e_pos_init_2)
        ep_summary_rows.append(ep_row)

        if (ep + 1) % 10 == 0:
            stats = logger.dump()
            phase = "seed" if total_steps < cfg.NUM_SEED_STEPS else "train"
            print(
                f"Ep {ep+1:5d}/{args.episodes} [{phase}] | "
                f"Rw: {stats.get('ep_reward', 0):.2f} | "
                f"R: {stats.get('R_total', 0):.3f} | "
                f"J1: {stats.get('J1', 0):.2f} J2: {stats.get('J2', 0):.2f} | "
                f"Δxyz1: {ep_row['e_ee_pos_1_init']:.3f}→"
                f"{ep_row['e_ee_pos_1_final']:.3f} "
                f"(min {ep_row['e_ee_pos_1_min']:.3f}) | "
                f"Δθ1: {ep_row['e_ee_ori_1_init']:.2f}→"
                f"{ep_row['e_ee_ori_1_final']:.2f} | "
                f"Δxyz2: {ep_row['e_ee_pos_2_init']:.3f}→"
                f"{ep_row['e_ee_pos_2_final']:.3f} "
                f"(min {ep_row['e_ee_pos_2_min']:.3f}) | "
                f"Δθ2: {ep_row['e_ee_ori_2_init']:.2f}→"
                f"{ep_row['e_ee_ori_2_final']:.2f} | "
                f"done: [{ep_done_steps[0]:3d}/{t+1},"
                f"{ep_done_steps[1]:3d}/{t+1}]"
            )
            def _fmt(v):
                return ("nan" if (v is None or (isinstance(v, float) and np.isnan(v)))
                        else f"{v:.3g}")
            print(
                f"           diag | "
                f"‖Φ1‖={ep_row.get('Phi1_norm_mean', float('nan')):.2f} "
                f"‖Φ2‖={ep_row.get('Phi2_norm_mean', float('nan')):.2f} "
                f"‖δ1‖={ep_row.get('Phi1_delta_norm_mean', float('nan')):.2f} "
                f"‖δ2‖={ep_row.get('Phi2_delta_norm_mean', float('nan')):.2f} | "
                f"‖u1‖={ep_row.get('u1_norm_mean', float('nan')):.2f} "
                f"‖u2‖={ep_row.get('u2_norm_mean', float('nan')):.2f} | "
                f"α={ep_row.get('alpha_mean', float('nan')):.3f} "
                f"σ={ep_row.get('stddev_mean', float('nan')):.3f} | "
                f"actor_L={_fmt(ep_row.get('actor_loss_mean'))} "
                f"critic_L={_fmt(ep_row.get('critic_loss_mean'))} "
                f"∇a={_fmt(ep_row.get('actor_grad_norm_mean'))} "
                f"∇c={_fmt(ep_row.get('critic_grad_norm_mean'))}"
            )

        if episode_reward > best_reward:
            best_reward = episode_reward
            save_checkpoint(
                os.path.join(args.save_dir, "checkpoints", "best.pt"),
                agent, optimizer_actor, optimizer_critic,
                epoch=ep,
                extra={"mask_star": mask_star, "codec": codec.state_dict()},
            )

        if (ep + 1) % 500 == 0:
            save_checkpoint(
                os.path.join(args.save_dir, "checkpoints", f"ep_{ep+1}.pt"),
                agent, optimizer_actor, optimizer_critic,
                epoch=ep,
                extra={"mask_star": mask_star, "codec": codec.state_dict()},
            )

    # ---- final save ----
    save_checkpoint(
        os.path.join(args.save_dir, "checkpoints", "final.pt"),
        agent, optimizer_actor, optimizer_critic,
        epoch=args.episodes,
        extra={"mask_star": mask_star, "codec": codec.state_dict()},
    )

    ckpt_dir = os.path.join(args.save_dir, "checkpoints")
    logger.save_json(os.path.join(ckpt_dir, "metrics.json"))
    logger.save_xlsx(os.path.join(ckpt_dir, "metrics.xlsx"))

    # per-episode summary xlsx
    try:
        import pandas as pd
        df_ep = pd.DataFrame(ep_summary_rows)
        df_ep.to_excel(os.path.join(ckpt_dir, "episode_summary.xlsx"), index=False)
        print(f"saved: {os.path.join(ckpt_dir, 'episode_summary.xlsx')}")
    except ImportError:
        pass

    # reward curve plot
    try:
        import matplotlib.pyplot as plt
        eps = np.arange(1, len(ep_summary_rows) + 1)
        rew = np.array([r["ep_reward"] for r in ep_summary_rows])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(eps, rew, "-", color="#1f4e9e", lw=1.0, alpha=0.5,
                label="per-episode reward")
        if len(rew) >= 10:
            k = 10
            running = np.convolve(rew, np.ones(k) / k, mode="valid")
            ax.plot(eps[k - 1:], running, "-", color="#d62728", lw=1.5,
                    label=f"{k}-ep running mean")
        ax.set_xlabel("Episode"); ax.set_ylabel("Cumulative reward")
        ax.set_title("Training reward over episodes (DrQ-v2)")
        ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        out_png = os.path.join(ckpt_dir, "reward_curve.png")
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        print(f"saved: {out_png}")
        plt.close(fig)
    except Exception as e:
        print(f"  (skipped reward curve plot: {e})")

    # final-episode trace xlsx
    try:
        import pandas as pd
        if last_ep_trace:
            df_last = pd.DataFrame(last_ep_trace)
            with pd.ExcelWriter(os.path.join(ckpt_dir, "last_episode_detail.xlsx"),
                                engine="openpyxl") as xw:
                df_last.to_excel(xw, sheet_name="all", index=False)
                df_last[["step", "reward", "R_total", "R_normalised"]].to_excel(
                    xw, sheet_name="R", index=False)
                df_last[["step", "J1", "J2"]].to_excel(xw, sheet_name="J", index=False)
                df_last[["step", "e_pos_1", "e_vel_1", "e_pos_2", "e_vel_2"]].to_excel(
                    xw, sheet_name="tracking_error", index=False)
                df_last[["step", "p_s1", "p_s2", "zeta1", "zeta2",
                         "c1", "c2", "alpha"]].to_excel(
                    xw, sheet_name="constraints", index=False)
            print(f"saved: {os.path.join(ckpt_dir, 'last_episode_detail.xlsx')}")
    except ImportError:
        pass

    print("\nTraining complete.")
    return agent, codec


# ====================================================================
# Main
# ====================================================================
def main():
    args = parse_args()
    device = torch.device(args.device)
    set_seed(args.seed)

    print(f"Device: {device}")
    print(f"Seed:   {args.seed}")
    print(f"Episodes: {args.episodes}")

    stage1_features = None
    if args.splitter_ckpt is not None:
        from pretrain_splitter import load_splitter_ckpt_for_env
        print(f"Loading splitter checkpoint: {args.splitter_ckpt}")
        mask_star, stage1_features = load_splitter_ckpt_for_env(args.splitter_ckpt)
        if stage1_features is None:
            print("  WARNING: checkpoint has no 'tokens_stage1'; env entropy "
                  "calibration will degrade. Patch with patch_splitter_tokens.py.")
    else:
        splitter, mask_star = stage1_splitter(device)

    agent, codec = stage2_rl(mask_star, device, args, stage1_features=stage1_features)


if __name__ == "__main__":
    main()
