"""
pretrain_splitter.py -- Offline Information-Bottleneck splitter pre-training
(Section IV.D, Proposition 2, Stage 2 of the training pipeline).

Pipeline:
  1. Collect FetchReach trajectories (images + per-frame task targets).
  2. Extract Theia ViT-Small features per frame (frozen encoder).
  3. Project D_theia -> Q via a fixed random projection + L2 norm.
  4. Train the IB splitter (theta in R^Q + InfoNCE critic) by minimising
        L_splitter = I(s1; s_{1,1}) - beta_IB * I(s_{1,1}; T)       (eq 53)
     using the Gumbel top-K relaxation during training.
  5. Hard-binarise m* = TopK(theta, Q1) and save to disk for Stage 5
     (RL training).

The target T in (53) is the task-relevant oracle x* (we use FetchReach's
`desired_goal`, which is exactly the target end-effector position).

Usage:
  python pretrain_splitter.py [--n_episodes 40] [--device cuda]
"""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import warnings
warnings.filterwarnings("ignore")

import argparse
import numpy as np
import torch

import config as cfg
from splitter import IBSplitter


# ============================================================
# 1. Trajectory collection (FetchReach, same convention as measure_I_and_phi_min)
# ============================================================
def collect_fetch_data(
    n_episodes: int,
    max_steps: int,
    image_size: int = 224,
    kp: float = 5.0,
    ki: float = 0.5,
    kd: float = 0.5,
    i_clip: float = 1.0,
):
    """Roll out a PID controller in FetchReach; record images + task targets.

    PID on the end-effector position error e = desired_goal - achieved_goal:
        u = Kp * e + Ki * integral(e) + Kd * de/dt
    Integral clamped to +/- i_clip (anti-windup); state reset per episode.

    Returns:
        images:  (N, H, W, 3) uint8
        targets: (N, 13)      float32  -- concat(desired_goal(3), observation(10)) = x* + state
    """
    import gymnasium as gym
    import gymnasium_robotics
    from PIL import Image

    gymnasium_robotics.register_robotics_envs()
    env = gym.make("FetchReach-v4", render_mode="rgb_array")

    images, targets = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset()
        integral = np.zeros(3, dtype=np.float32)
        prev_err = None
        for _ in range(max_steps):
            err = (obs["desired_goal"] - obs["achieved_goal"]).astype(np.float32)
            integral = np.clip(integral + err, -i_clip, i_clip)
            deriv = np.zeros(3, dtype=np.float32) if prev_err is None else (err - prev_err)
            prev_err = err

            action = np.zeros(4, dtype=np.float32)
            action[:3] = np.clip(kp * err + ki * integral + kd * deriv, -1.0, 1.0)

            img = env.render()
            img_pil = Image.fromarray(img).resize((image_size, image_size))
            images.append(np.array(img_pil, dtype=np.uint8))

            # Richer task target T:  3 (desired_goal) + 10 (observation = EE
            # pose + gripper + velocities) = 13 dims, matching the spirit of
            # the paper's x* in R^14 (joint pos + vel).
            T_t = np.concatenate([
                obs["desired_goal"].astype(np.float32),
                obs["observation"].astype(np.float32),
            ])
            targets.append(T_t)

            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        if (ep + 1) % 20 == 0:
            print(f"  episode {ep + 1}/{n_episodes}  ({len(images)} frames)")
    env.close()
    return np.stack(images), np.stack(targets)


# ============================================================
# 2. Theia feature extraction (frozen ViT-Small)
# ============================================================
def _patch_transformers_for_theia():
    """The Theia custom code predates transformers >= 5.x, which enters a
    meta-device context and renamed `_tied_weights_keys` ->
    `all_tied_weights_keys`. Both breakages manifest when Theia's __init__
    nests an inner AutoModel.from_pretrained(DeiT). Patch minimally.

    On transformers < 5.x these symbols don't exist — the patch is a no-op."""
    import transformers.modeling_utils as mu

    if getattr(mu, "_theia_patched", False):
        return

    # transformers 5.x: meta-device init redirect
    if hasattr(mu, "check_and_set_device_map"):
        _orig_cas = mu.check_and_set_device_map
        def patched_cas(device_map):
            if device_map is None:
                d = mu.get_torch_context_manager_or_global_device()
                if d == torch.device("meta"):
                    return "cpu"
            return _orig_cas(device_map)
        mu.check_and_set_device_map = patched_cas

    # transformers 5.x: renamed _tied_weights_keys -> all_tied_weights_keys
    _orig_init = mu.PreTrainedModel.__init__
    def patched_init(self, *a, **kw):
        _orig_init(self, *a, **kw)
        if not hasattr(self, "all_tied_weights_keys") or \
                self.all_tied_weights_keys is None:
            object.__setattr__(self, "all_tied_weights_keys", {})
    mu.PreTrainedModel.__init__ = patched_init

    mu._theia_patched = True


def extract_theia_features(
    images: np.ndarray,
    device: str = "cpu",
    model_id: str = "theaiinstitute/theia-small-patch16-224-cdiv",
    batch_size: int = 64,
    return_tokens: bool = False,
):
    """Run frozen Theia on `images` (N, H, W, 3 uint8).

    Args:
        return_tokens: if True, also return the pre-pool 2D token grid
            (N, Hf, Wf, D) needed for 2D-entropy bin-edge calibration.

    Returns:
        feats: (N, D) spatial-mean-pooled features
        tokens: (N, Hf, Wf, D), only when return_tokens=True
    """
    _patch_transformers_for_theia()
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
    model = model.to(device).eval()
    print(f"  loaded Theia: {model_id}")

    feats, toks = [], []
    Hf, Wf = cfg.THEIA_HF, cfg.THEIA_WF
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = torch.from_numpy(images[i:i + batch_size]).to(device)
            f = model.forward_feature(batch)                  # (b, T, D)
            b, T, D = f.shape
            assert T == Hf * Wf, f"Theia T={T} != Hf*Wf={Hf*Wf}"
            feats.append(f.mean(dim=1).cpu())                 # (b, D)
            if return_tokens:
                toks.append(f.view(b, Hf, Wf, D).cpu())       # (b, Hf, Wf, D)
    feats = torch.cat(feats, dim=0).float()
    if return_tokens:
        tokens = torch.cat(toks, dim=0).float()
        return feats, tokens
    return feats


# ============================================================
# 4. IB splitter training loop
# ============================================================
def train_ib_splitter(
    s: torch.Tensor,          # (N, Q)
    t: torch.Tensor,          # (N, dim_t)
    epochs: int,
    batch_size: int,
    lr: float,
    tau_init: float,
    tau_min: float,
    beta_ib: float,
    device: torch.device,
):
    """Thin wrapper around splitter.train_splitter with on-device printing."""
    from splitter import train_splitter
    return train_splitter(
        feature_dataset=s,
        target_dataset=t,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        tau_init=tau_init,
        tau_min=tau_min,
        beta_ib=beta_ib,
        device=device,
    )


def _subsample_tokens(tokens: torch.Tensor, cap: int) -> torch.Tensor:
    """Cap the number of frames in tokens_stage1 to keep checkpoints tractable.

    Per-frame cost is Hf*Wf*Q*4B ≈ 300 KB for Theia-Small; 1000 frames ≈
    300 MB. Quantile-edge calibration is robust under subsampling, so a
    random cap doesn't meaningfully change the registered bin edges.
    """
    if cap <= 0 or tokens.shape[0] <= cap:
        return tokens.detach().cpu()
    idx = torch.randperm(tokens.shape[0])[:cap]
    return tokens[idx].detach().cpu()


# ============================================================
# 5. Downstream loader (for environment calibration)
# ============================================================
def load_splitter_ckpt_for_env(ckpt_path: str):
    """Load a splitter checkpoint and return the artefacts needed to build
    `RSMAWNCSEnv` with calibrated entropy bin edges:

      mask_star:       (Q,) float tensor, the frozen splitter mask
      stage1_features: (tokens1_stage1, tokens2_stage1), each (N, Hf, Wf, Q).
                       Both point to the same tensor since our FetchReach
                       pipeline doesn't distinguish the two plants' Theia
                       tokens; callers with per-plant Stage-1 data should
                       unpack and override.

    The env now needs 4-D token grids for 2D-entropy calibration. Older
    checkpoints that only stored the flat `s_stage1` return (mask_star, None)
    and the env falls back to degenerate per-frame quantile bins — re-run
    pretrain_splitter.py to regenerate with `tokens_stage1`.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mask_star = ckpt["mask_star"].float()
    tokens_stage1 = ckpt.get("tokens_stage1")
    if tokens_stage1 is None:
        return mask_star, None
    return mask_star, (tokens_stage1, tokens_stage1)


# ============================================================
# 6. Main
# ============================================================
def set_full_determinism(seed: int):
    """Set all RNGs + disable cuDNN nondeterminism.  Reproducible at the
    cost of ~20% throughput."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_episodes", type=int, default=40)
    ap.add_argument("--max_steps",  type=int, default=50)
    ap.add_argument("--epochs",     type=int, default=cfg.SPLITTER_EPOCHS)
    ap.add_argument("--batch_size", type=int, default=cfg.SPLITTER_BATCH)
    ap.add_argument("--lr",         type=float, default=cfg.SPLITTER_LR)
    ap.add_argument("--tau_init",   type=float, default=cfg.GUMBEL_TAU_INIT)
    ap.add_argument("--tau_min",    type=float, default=cfg.GUMBEL_TAU_MIN)
    ap.add_argument("--beta_ib",    type=float, default=cfg.BETA_IB,
                    help="IB tradeoff; larger -> more coords kept (larger Q1)")
    ap.add_argument("--seeds", type=str, default="42",
                    help="comma-separated seeds, e.g. '1,2,3,4,5'.  With "
                         "more than one, the final mask is the INTERSECTION "
                         "(core) of the per-seed masks.")
    ap.add_argument("--data_seed", type=int, default=0,
                    help="seed used for FetchReach + Theia feature extraction "
                         "(fixed across seeds so the dataset is identical).")
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save_path", type=str,
                    default="checkpoints/ib_splitter.pt")
    ap.add_argument("--tokens_cap", type=int, default=1000,
                    help="cap on frames saved in tokens_stage1 (each frame is "
                         "Hf*Wf*Q*4B ~ 300KB; 1000 frames ~ 300MB). Set 0 to "
                         "disable the cap and store every frame.")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    device = torch.device(args.device)

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    print("=" * 60)
    print("Offline IB splitter pre-training (Section IV.D)")
    print(f"  Q={cfg.Q}  (Q1 is LEARNED, not preset)")
    print(f"  beta_IB={args.beta_ib}  (larger -> larger Q1)")
    print(f"  device={device}  data_seed={args.data_seed}  "
          f"splitter_seeds={seeds}")
    print("=" * 60)

    # ---- Collect features ONCE (deterministic in data_seed) ----
    set_full_determinism(args.data_seed)
    print("\n=== Step 1/4: Collect FetchReach trajectories ===")
    images, task_targets = collect_fetch_data(args.n_episodes, args.max_steps)
    print(f"  task target T dim: {task_targets.shape[1]} (= desired_goal + observation)")
    print(f"  total frames: {len(images)}")

    print(f"\n=== Step 2/4: Extract Theia features (N={len(images)}) ===")
    feats_d, tokens_d = extract_theia_features(
        images, device=args.device, return_tokens=True,
    )
    N, D = feats_d.shape
    print(f"  Theia feature shape: ({N}, {D})   "
          f"tokens shape: {tuple(tokens_d.shape)}")

    print(f"\n=== Step 3/4: Use raw Theia features (D=Q={cfg.Q}) and build target T ===")
    assert feats_d.shape[1] == cfg.Q, \
        f"Theia dim {feats_d.shape[1]} != cfg.Q={cfg.Q}; set cfg.Q accordingly."
    s_all = feats_d
    t_all = torch.from_numpy(task_targets).float()
    print(f"  s1 shape: {tuple(s_all.shape)},  T shape: {tuple(t_all.shape)}")

    # ---- Train splitter for each seed ----
    per_seed_masks   = []    # List[Tensor(Q,)] booleans
    per_seed_Q1      = []
    per_seed_top_idx = []
    all_histories    = []    # List[Dict]; one per seed, for cross-seed plotting
    last_splitter    = None

    for si, seed in enumerate(seeds):
        print(f"\n=== Step 4/4: Train IB splitter  "
              f"[seed {si + 1}/{len(seeds)} = {seed}] ===")
        set_full_determinism(seed)
        splitter, mask_star, history = train_ib_splitter(
            s_all, t_all,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            tau_init=args.tau_init,
            tau_min=args.tau_min,
            beta_ib=args.beta_ib,
            device=device,
        )
        Q1 = int(mask_star.sum().item())
        per_seed_masks.append(mask_star.bool().cpu())
        per_seed_Q1.append(Q1)
        per_seed_top_idx.append(
            torch.where(mask_star > 0.5)[0].sort().values.tolist()
        )
        all_histories.append(history)
        last_splitter = splitter

    # ---- Aggregate across seeds ----
    stacked = torch.stack(per_seed_masks)           # (K, Q)
    core_mask  = stacked.all(dim=0)                 # intersection (booleans)
    pool_mask  = stacked.any(dim=0)                 # union
    vote_count = stacked.float().sum(dim=0)         # (Q,) in [0, K]
    K = len(seeds)

    # per-seed pairwise IoU
    ious = []
    for i in range(K):
        for j in range(i + 1, K):
            a, b = per_seed_masks[i], per_seed_masks[j]
            ious.append(((a & b).sum().float() /
                         (a | b).sum().float()).item())

    Q1_core = int(core_mask.sum())
    Q1_pool = int(pool_mask.sum())

    print("\n" + "=" * 60)
    print("Multi-seed aggregation")
    print(f"  per-seed Q1:       {per_seed_Q1}")
    print(f"  pairwise IoU:      "
          + ("{:.3f} (mean)".format(sum(ious)/len(ious)) if ious else "-"))
    if ious:
        print(f"                     min={min(ious):.3f}  max={max(ious):.3f}")
    print(f"  Q1_core  (all {K} runs kept) = {Q1_core}")
    print(f"  Q1_pool  (any run kept)     = {Q1_pool}")
    print("=" * 60)

    # ---- Save aggregated checkpoint (core mask is the canonical m*) ----
    final_mask = core_mask.float()
    top_idx_core = torch.where(final_mask > 0.5)[0].sort().values.tolist()
    ckpt = {
        # canonical outputs
        "mask_star":     final_mask,
        "top_indices":   top_idx_core,
        "Q":             cfg.Q,
        "Q1_learned":    Q1_core,
        "Q2_learned":    cfg.Q - Q1_core,
        "beta_ib":       args.beta_ib,
        "target_dim":    int(t_all.shape[1]),
        "theia_dim":     int(D),
        "n_samples":     int(N),
        # Stage-1 Theia features (time-ordered, episodes back-to-back) for
        # env-side calibration of the 6 compute_I_per_slot bin-edge sets.
        # `s_stage1` (N, Q)      — flat pooled features; unchanged, kept for
        #                          any downstream script that still wants the
        #                          1-D signal.
        # `tokens_stage1` (N, Hf, Wf, Q) — 2D token grid; required by the new
        #                          2D-entropy (eq 12) calibration path.
        "s_stage1":      s_all.detach().cpu(),
        "tokens_stage1": _subsample_tokens(tokens_d, args.tokens_cap),
        "max_steps":     args.max_steps,
        # multi-seed diagnostics
        "seeds":             seeds,
        "data_seed":         args.data_seed,
        "per_seed_masks":    stacked,               # (K, Q) bool
        "per_seed_Q1":       per_seed_Q1,
        "per_seed_top_idx":  per_seed_top_idx,
        "vote_count":        vote_count,            # (Q,) int
        "core_mask":         core_mask.float(),     # == mask_star
        "pool_mask":         pool_mask.float(),
        "pairwise_iou":      ious,
        # per-seed training histories (for cross-seed mean ± std plotting)
        "all_histories":     all_histories,
        # artefacts from the LAST seed (for re-instantiating critic if needed)
        "theta_last_seed":   last_splitter.theta.detach().cpu(),
        "critic_last_seed":  last_splitter.critic.state_dict(),
    }
    torch.save(ckpt, args.save_path)

    print("\n=== Done ===")
    print(f"  CANONICAL mask (intersection of {K} seeds):")
    print(f"    Q1 = {Q1_core} / {cfg.Q}  (Q2 = {cfg.Q - Q1_core})")
    print(f"    first 16 core coords: {top_idx_core[:16]}")
    print(f"  saved to: {args.save_path}")

    # ---- Plot training curves (mean +/- std across seeds) + votes histogram ----
    plot_path = os.path.splitext(args.save_path)[0] + "_curves.png"
    plot_training_curves(all_histories, plot_path, beta_ib=args.beta_ib,
                         Q=cfg.Q, Q1_final=Q1_core, seeds=seeds)
    print(f"  curves saved to: {plot_path}  "
          f"(mean +/- std across {K} seeds)")

    if K > 1:
        votes_path = os.path.splitext(args.save_path)[0] + "_votes.png"
        plot_vote_histogram(vote_count, votes_path, K=K, Q1_core=Q1_core,
                            Q1_pool=Q1_pool, beta_ib=args.beta_ib)
        print(f"  votes histogram: {votes_path}")

    # ---- Export training history to Excel (last seed's raw curves) ----
    excel_path = os.path.splitext(args.save_path)[0] + "_history.xlsx"
    export_history_xlsx(all_histories[-1], excel_path, beta_ib=args.beta_ib,
                        Q=cfg.Q, Q1_final=Q1_core)
    print(f"  history saved to: {excel_path}  (last-seed training)")


_JOURNAL_RC = {
    # Times-New-Roman-metric font (Liberation Serif is the standard Linux
    # drop-in replacement; visually/metrically equivalent on paper).
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "Liberation Serif",
                         "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    # Journal-body-adjacent sizes (IEEE/Nature convention: figure text
    # 1-2pt smaller than body).
    "font.size":        9,
    "axes.titlesize":   9,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "legend.fontsize":  8,
    "figure.titlesize": 10,
    # Finer lines / thinner spines match typeset figures.
    "axes.linewidth":   0.6,
    "lines.linewidth":  1.2,
    "xtick.major.width":0.6,
    "ytick.major.width":0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    # IEEE/Nature convention: full box + inward-pointing ticks on all 4 sides.
    "xtick.direction":  "in",
    "ytick.direction":  "in",
    "xtick.top":        True,
    "ytick.right":      True,
    "legend.frameon":   False,
    "savefig.dpi":      300,
    "pdf.fonttype":     42,   # TrueType (editable in Illustrator; required
    "ps.fonttype":      42,   # by many journal submission systems).
}


def plot_vote_histogram(vote_count, save_path, K, Q1_core, Q1_pool, beta_ib):
    """Show how many seeds kept each coordinate; core / pool marked."""
    import matplotlib.pyplot as plt
    plt.rcParams.update(_JOURNAL_RC)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))                 # 1-col width
    vc = vote_count.cpu().numpy()
    counts = [(int((vc == k).sum())) for k in range(K + 1)]
    ax.bar(range(K + 1), counts, color="#1f77b4",
           edgecolor="k", linewidth=0.5)
    for x, c in enumerate(counts):
        if c > 0:
            ax.text(x, c, f"{c}", ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("votes (# seeds selecting coord)")
    ax.set_ylabel("# coords")
    ax.set_title(f"Cross-seed voting  ($K$={K}, $\\beta_{{IB}}$={beta_ib})\n"
                 f"core = {Q1_core},  pool = {Q1_pool}")
    ax.set_xticks(range(K + 1))
    ax.grid(alpha=0.3, axis="y", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_history_xlsx(history, save_path, beta_ib, Q, Q1_final):
    """Dump the four-panel training history into an xlsx file.

    Four sheets mirror the four plot panels:
      (a) total loss          -> sheet 'loss'
      (b) MI bounds           -> sheet 'mutual_info'
      (c) Q1 evolution        -> sheet 'cardinality'
      (d) training schedule   -> sheet 'schedule'
    Plus a 'summary' sheet with scalar meta-info.
    """
    import pandas as pd

    ep = history["epoch"]
    loss_raw = history["loss"]
    I_cmp    = history["I_compression"]
    I_task   = history["I_task_lb"]
    soft     = history["soft_card"]
    hard     = history["hard_card"]
    cw       = history["cw"]
    tau      = history["tau"]

    df_loss = pd.DataFrame({
        "epoch": ep,
        "loss_raw": loss_raw,
        "loss_ema_0.02": _ema(loss_raw, alpha=0.02).tolist(),
    })
    df_mi = pd.DataFrame({
        "epoch": ep,
        "I_compression_raw": I_cmp,
        "I_compression_ema": _ema(I_cmp, alpha=0.02).tolist(),
        "I_task_lb_raw": I_task,
        "I_task_lb_ema": _ema(I_task, alpha=0.02).tolist(),
    })
    df_card = pd.DataFrame({
        "epoch": ep,
        "hard_card_Q1": hard,
        "soft_card_raw": soft,
        "soft_card_ema": _ema(soft, alpha=0.02).tolist(),
    })
    df_sched = pd.DataFrame({
        "epoch": ep,
        "compression_weight": cw,
        "gumbel_tau": tau,
    })
    df_summary = pd.DataFrame({
        "key": ["Q", "Q1_final", "beta_IB", "total_epochs",
                "final_loss", "final_I_compression", "final_I_task_lb",
                "final_soft_card", "final_hard_card"],
        "value": [Q, Q1_final, beta_ib, len(ep),
                  loss_raw[-1], I_cmp[-1], I_task[-1],
                  soft[-1], hard[-1]],
    })

    with pd.ExcelWriter(save_path, engine="openpyxl") as w:
        df_summary.to_excel(w, sheet_name="summary",      index=False)
        df_loss.to_excel(   w, sheet_name="loss",         index=False)
        df_mi.to_excel(     w, sheet_name="mutual_info",  index=False)
        df_card.to_excel(   w, sheet_name="cardinality",  index=False)
        df_sched.to_excel(  w, sheet_name="schedule",     index=False)


def _ema(x, alpha=0.02):
    """Exponential moving average for visually-smoothed trend line."""
    import numpy as np
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def _stack_histories(histories, key):
    """Stack per-seed time series for `key` into (K, T) array, EMA-smoothed
    per seed so the mean/std reflect genuine cross-seed variance rather
    than mini-batch noise that averages out anyway."""
    arr = np.stack([_ema(h[key], alpha=0.02) for h in histories], axis=0)
    return arr  # (K, T)


def plot_training_curves(histories, save_path, beta_ib, Q, Q1_final, seeds):
    """Four-panel summary: loss, mutual info, cardinality, schedule.
    Each curve = cross-seed mean (solid) + +/-1 std band (shaded).
    Each seed's series is EMA-smoothed (alpha=0.02) first so the band
    reflects true seed-to-seed variance, not mini-batch noise."""
    import matplotlib.pyplot as plt
    plt.rcParams.update(_JOURNAL_RC)

    K = len(histories)
    ep = np.asarray(histories[0]["epoch"])
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.8))        # 2-col width
    fig.suptitle(
        f"IB splitter training ($Q$={Q}, $\\beta_{{IB}}$={beta_ib}, "
        f"learned $Q_1$={Q1_final}, $K$={K} seeds)"
    )

    def band(ax, key, color, label):
        arr = _stack_histories(histories, key)      # (K, T)
        mu, sd = arr.mean(axis=0), arr.std(axis=0)
        ax.fill_between(ep, mu - sd, mu + sd, color=color,
                        alpha=0.22, linewidth=0)
        ax.plot(ep, mu, color=color, label=label)

    for ax in axes.flat:
        ax.grid(alpha=0.3, linewidth=0.4)

    # (a) Loss
    ax = axes[0, 0]
    band(ax, "loss", "#111", r"mean $\pm$ 1 std (K=5)")
    ax.set_xlabel("epoch"); ax.set_ylabel("IB loss")
    ax.set_title(r"(a) total loss $\widehat{\mathcal{L}}_{IB}$")
    ax.legend(loc="best")

    # (b) MI bounds
    ax = axes[0, 1]
    band(ax, "I_compression", "#d62728",
         r"$I_{\mathrm{comp}} = \|m\|_1 / Q$")
    band(ax, "I_task_lb", "#1f77b4",
         r"$I_{\mathrm{task}}^{\mathrm{NCE}}$")
    ax.set_xlabel("epoch"); ax.set_ylabel("mutual-info estimate")
    ax.set_title(r"(b) MI bounds")
    ax.legend(loc="best")

    # (c) Cardinality -- both hard Q1 and soft |m|_1 get their own band
    ax = axes[1, 0]
    band(ax, "hard_card", "#2ca02c",
         r"hard $Q_1 = \|\mathbf{1}\{\theta>0\}\|_0$")
    band(ax, "soft_card", "#9467bd",
         r"soft $\|m\|_1$")
    ax.axhline(Q1_final, color="#2ca02c", ls=":", alpha=0.6,
               label=f"canonical $Q_1$={Q1_final}")
    ax.set_xlabel("epoch"); ax.set_ylabel("cardinality")
    ax.set_title(r"(c) $Q_1$ evolution")
    ax.legend(loc="best")

    # (d) Schedule -- deterministic across seeds, no band
    ax = axes[1, 1]
    ax.plot(ep, histories[0]["cw"], color="#ff7f0e",
            label=r"$\lambda_{\mathrm{cw}}$")
    ax.plot(ep, histories[0]["tau"], color="#8c564b",
            label=r"Gumbel $\tau$")
    ax.set_xlabel("epoch"); ax.set_ylabel("value")
    ax.set_title(r"(d) training schedule")
    ax.legend(loc="best")

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
