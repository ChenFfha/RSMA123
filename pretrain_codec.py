"""
pretrain_codec.py -- Offline joint-training of the three channel codec pairs
used by RSMAWNCSEnv, with AWGN injected at random SNR so the codec learns a
noise-robust encoding (DeepJSCC-style).

Stream layout (aligned with the splitter mask m*):
    enc_11/dec_11  :  s_{1,1} in R^{Q1}  <->  code in R^L
    enc_12/dec_12  :  s_{1,2} in R^{Q2}  <->  code in R^L
    enc_2/dec_2    :  s_2     in R^Q     <->  code in R^L
where s_{1,1} = s1[:, top_idx], s_{1,2} = s1[:, bot_idx] and s_2 = s2.

After training the codec is *frozen* and used by:
  - fit_eps_vs_L.py  (fit per-stream epsilon(gamma) with this SAME codec)
  - RSMAWNCSEnv      (runtime encode/decode in step())
so the Gompertz parameters in config.EPSILON_PARAMS match what the RL
agent actually experiences.

Usage:
  python pretrain_codec.py \
      --splitter_ckpt checkpoints/ib_splitter.pt \
      --save_path     checkpoints/codec.pt \
      --epochs 20
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import config as cfg
from codec import SemanticCodecSet


# SNR sampling range for training: covers the region where RSMA SIC operates.
SNR_DB_MIN = -5.0
SNR_DB_MAX = 25.0


def _add_awgn(x: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
    """AWGN with per-sample SNR. x is already power-normalised to E[||x||^2]=L."""
    snr_lin = 10.0 ** (snr_db / 10.0)                          # (B,)
    sigma = torch.sqrt(1.0 / snr_lin).view(-1, 1)               # (B, 1)
    return x + sigma * torch.randn_like(x)


def _cosine_loss(s, s_hat):
    return 1.0 - F.cosine_similarity(s, s_hat, dim=-1).mean()


def train_one_stream(
    enc: nn.Module,
    dec: nn.Module,
    data: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    mse_weight: float,
    cos_weight: float,
    device: torch.device,
    log_prefix: str = "",
):
    """Joint-train (enc, dec) as an AWGN autoencoder on `data`."""
    enc.train(); dec.train()
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=lr)

    N = data.shape[0]
    data = data.to(device)

    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        epoch_loss = 0.0
        epoch_cos = 0.0
        n_batches = 0
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            s = data[idx]                                        # (B, D)
            B = s.shape[0]

            snr_db = (torch.rand(B, device=device)
                      * (SNR_DB_MAX - SNR_DB_MIN) + SNR_DB_MIN)

            s_bar = enc(s)                                       # (B, L)
            s_bar_rx = _add_awgn(s_bar, snr_db)
            s_hat = dec(s_bar_rx)                                # (B, D)

            mse = F.mse_loss(s_hat, s)
            cos_l = _cosine_loss(s, s_hat)
            loss = mse_weight * mse + cos_weight * cos_l

            opt.zero_grad(); loss.backward(); opt.step()

            epoch_loss += loss.item()
            epoch_cos += 1.0 - cos_l.item()
            n_batches += 1

        # Eval at fixed SNR=15 dB for a stable progress print
        enc.eval(); dec.eval()
        with torch.no_grad():
            eval_snr = torch.full((min(N, 512),), 15.0, device=device)
            s_eval = data[:min(N, 512)]
            s_hat_eval = dec(_add_awgn(enc(s_eval), eval_snr))
            eval_cos = F.cosine_similarity(s_eval, s_hat_eval, dim=-1).mean().item()
        enc.train(); dec.train()
        print(f"  {log_prefix} epoch {ep + 1:3d}/{epochs}  "
              f"loss={epoch_loss / n_batches:.4f}  "
              f"train_cos={epoch_cos / n_batches:.4f}  "
              f"eval_cos@15dB={eval_cos:.4f}")

    enc.eval(); dec.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splitter_ckpt", type=str, required=True,
                    help="pretrain_splitter checkpoint (provides mask_star + "
                         "s_stage1). Must have been saved with our updated "
                         "pretrain_splitter.py so the 's_stage1' field exists.")
    ap.add_argument("--save_path", type=str,
                    default="checkpoints/codec.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mse_weight", type=float, default=1.0)
    ap.add_argument("--cos_weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)

    save_dir = os.path.dirname(args.save_path) or "."
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 60)
    print("Channel codec pre-training (AWGN autoencoder, DeepJSCC)")
    print(f"  device={device}  seed={args.seed}")
    print(f"  SNR training range: [{SNR_DB_MIN}, {SNR_DB_MAX}] dB")
    print("=" * 60)

    # --- Load splitter artefacts ---
    ckpt = torch.load(args.splitter_ckpt, map_location="cpu",
                      weights_only=False)
    if "s_stage1" not in ckpt:
        raise RuntimeError(
            f"splitter checkpoint {args.splitter_ckpt!r} has no 's_stage1'. "
            "Re-run pretrain_splitter.py so the Stage-1 features get saved.")
    mask_star = ckpt["mask_star"].float()
    s_stage1 = ckpt["s_stage1"].float()                # (N, Q)
    Q1 = int(mask_star.sum().item())
    Q2 = cfg.Q - Q1
    top_idx = (mask_star > 0.5).nonzero(as_tuple=True)[0]
    bot_idx = (mask_star <= 0.5).nonzero(as_tuple=True)[0]

    print(f"\nLoaded splitter ckpt: Q={cfg.Q}, Q1={Q1}, Q2={Q2}, "
          f"L={cfg.L_MAX}, N_stage1={s_stage1.shape[0]}")

    # Stage-1 was collected for plant 1 only (single FetchReach rollout); we
    # reuse it for plant 2 as well, matching load_splitter_ckpt_for_env.
    # For ref mode we train on the raw stream samples; for diff mode we
    # train on per-step residuals Δs = s[1:] - s[:-1]. Episode boundaries
    # inject a few outlier pairs but they're absorbed by the codec's
    # distribution matching -- negligible for quantile/MSE targets.
    s11_ref  = s_stage1[:, top_idx].contiguous()
    s12_ref  = s_stage1[:, bot_idx].contiguous()
    s2_ref   = s_stage1.contiguous()
    s11_diff = s11_ref[1:] - s11_ref[:-1]
    s12_diff = s12_ref[1:] - s12_ref[:-1]
    s2_diff  = s2_ref[1:]  - s2_ref[:-1]

    # --- Build a fresh codec set sized by Q1/Q2 from this checkpoint ---
    cfg.Q1 = Q1; cfg.Q2 = Q2
    codec = SemanticCodecSet().to(device)

    # --- Train all six (stream, mode) pairs independently ---
    training_plan = [
        ("11", "ref",  Q1,    s11_ref),
        ("11", "diff", Q1,    s11_diff),
        ("12", "ref",  Q2,    s12_ref),
        ("12", "diff", Q2,    s12_diff),
        ("2",  "ref",  cfg.Q, s2_ref),
        ("2",  "diff", cfg.Q, s2_diff),
    ]
    for stream, mode, D, data in training_plan:
        enc = codec.enc(stream, mode)
        dec = codec.dec(stream, mode)
        print(f"\n--- Stream s_{stream}  mode={mode}  "
              f"(D={D}  ->  L={cfg.L_MAX})  N={data.shape[0]} ---")
        train_one_stream(
            enc, dec, data,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            mse_weight=args.mse_weight, cos_weight=args.cos_weight,
            device=device, log_prefix=f"[{stream}_{mode}]",
        )

    # --- Freeze + save ---
    for p in codec.parameters():
        p.requires_grad = False

    out = {
        "codec_state_dict": codec.state_dict(),
        "Q":  cfg.Q,
        "Q1": Q1,
        "Q2": Q2,
        "L":  cfg.L_MAX,
        "snr_db_range": [SNR_DB_MIN, SNR_DB_MAX],
        "mse_weight":   args.mse_weight,
        "cos_weight":   args.cos_weight,
        "epochs":       args.epochs,
        "splitter_ckpt": os.path.abspath(args.splitter_ckpt),
    }
    torch.save(out, args.save_path)
    print(f"\n=== Saved codec checkpoint to: {args.save_path} ===")


if __name__ == "__main__":
    main()
