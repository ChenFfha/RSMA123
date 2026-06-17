"""
Per-stream codec training under Approach A (Scheme A in paper Eq (3)-(5)):
three encoders with *different* input dims (Q_1, Q_2, Q) all mapping to the
SAME L. For each stream we sweep L in LS, train (enc, dec) as an AWGN
autoencoder, then fit a logistic epsilon(gamma). Produces one epsilon-SNR
plot and one loss plot per stream.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from codec import ChannelEncoder, ChannelDecoder


SNR_DB_TRAIN = (-10.0, 25.0)
SNR_DB_EVAL = np.linspace(-10.0, 25.0, 36)
# L is shared across all three RSMA streams (Eq (6)); K_k = L/Q_k differs
# per stream because Q_k differs (Q_1=69, Q_2=315, Q=384).
LS = [400, 450, 768, 960, 1152]
EPOCHS = 500
BATCH_SIZE = 256
LR = 1e-3
MSE_W, COS_W = 1.0, 0.5
REF_PERIOD = 50    # runtime schedule (not used during ref-only fitting);
                   # keep in sync with config.REF_PERIOD

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def add_awgn(x, snr_db):
    snr_lin = 10.0 ** (snr_db / 10.0)
    sigma = torch.sqrt(1.0 / snr_lin).view(-1, 1)
    return x + sigma * torch.randn_like(x)


def train_one(L, data, epochs=EPOCHS, log_prefix=""):
    Q = data.shape[1]
    enc = ChannelEncoder(input_dim=Q, L=L).to(device)
    dec = ChannelDecoder(output_dim=Q, L=L).to(device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=LR)
    N = data.shape[0]
    data = data.to(device)
    loss_hist = []
    cos_hist = []
    enc.train(); dec.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        ep_loss = 0.0; ep_cos = 0.0; n_batches = 0
        for i in range(0, N, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            s = data[idx]
            B = s.shape[0]
            snr_db = torch.rand(B, device=device) * (SNR_DB_TRAIN[1] - SNR_DB_TRAIN[0]) + SNR_DB_TRAIN[0]
            s_bar = enc(s)
            s_bar_rx = add_awgn(s_bar, snr_db)
            s_hat = dec(s_bar_rx)
            mse = F.mse_loss(s_hat, s)
            cos_l = 1.0 - F.cosine_similarity(s, s_hat, dim=-1).mean()
            loss = MSE_W * mse + COS_W * cos_l
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item()
            ep_cos += 1.0 - cos_l.item()
            n_batches += 1
        loss_hist.append(ep_loss / n_batches)
        cos_hist.append(ep_cos / n_batches)
        if (ep + 1) % 100 == 0 or ep == 0:
            with torch.no_grad():
                enc.eval(); dec.eval()
                snr_eval = torch.full((min(N, 512),), 15.0, device=device)
                s_eval = data[:min(N, 512)]
                s_hat = dec(add_awgn(enc(s_eval), snr_eval))
                c = F.cosine_similarity(s_eval, s_hat, dim=-1).mean().item()
                enc.train(); dec.train()
            print(f"  {log_prefix} ep {ep + 1:4d}/{epochs}  "
                  f"loss={loss_hist[-1]:.4f}  train_cos={cos_hist[-1]:.4f}  "
                  f"cos@15dB={c:.4f}")
    enc.eval(); dec.eval()
    return enc, dec, np.array(loss_hist), np.array(cos_hist)


@torch.no_grad()
def sweep_snr(enc, dec, data, snr_dbs, mu, n_samples=2000, reps=3):
    """For each SNR, compute centered cosine similarity over a sample of `data`.

    eps = cos(s - mu, s_hat - mu), averaged over samples.
    Subtracting the (frozen) training mean mu kills the "decoder fallback
    to mean" shortcut that inflated raw cos to ~0.97 at low SNR, while
    preserving cos's direction-sensitive semantics that matter for the
    downstream soft-fusion weighting (Eq (23)).
    """
    results = []
    s = data[:n_samples].to(device)
    mu = mu.to(device)
    s_centered = s - mu
    for snr_db in snr_dbs:
        reps_vals = []
        for _ in range(reps):
            snr = torch.full((s.shape[0],), float(snr_db), device=device)
            s_hat = dec(add_awgn(enc(s), snr))
            eps = F.cosine_similarity(s_centered, s_hat - mu, dim=-1).mean()
            reps_vals.append(float(eps.item()))
        results.append(float(np.mean(reps_vals)))
    return np.array(results)


def gompertz(gamma_db, A1, A2, b, c):
    """Asymmetric-S fidelity function, eq (16) Gompertz form.
    eps(gamma_dB) = A1 + (A2 - A1) * exp(-b * exp(-c * gamma_dB))
    Bounded in [A1, A2]; better fits 'fast rise + slow saturation'
    curves than symmetric logistic."""
    return A1 + (A2 - A1) * np.exp(-b * np.exp(-c * gamma_db))


def build_ref_diff_mixture(s_stream: torch.Tensor,
                           period: int = REF_PERIOD) -> torch.Tensor:
    """Produce the per-slot data the channel actually sees at runtime:
        t % period == 0  -> x(t) = s(t)            (reference keyframe)
        else             -> x(t) = s(t) - s(t-1)   (differential residual)

    t=0 is forced to ref (no previous frame). The resulting tensor has the
    same shape as `s_stream` and the ref/diff ratio is ~1:(period-1).
    """
    N = s_stream.shape[0]
    out = s_stream.clone()                        # ref row for t=0
    t = torch.arange(N, device=s_stream.device)
    is_diff = (t % period != 0) & (t >= 1)        # True for diff slots
    out[is_diff] = s_stream[is_diff] - s_stream[is_diff.nonzero().squeeze(-1) - 1]
    return out


def run_stream(stream_key, data_stream, Q_label, label_tex):
    """Train + eval codec for one RSMA stream, save its own eps/loss plots.

    We fit eps on the REFERENCE-mode distribution only (raw s_k features).
    Rationale: eps(gamma) is supposed to capture the channel-protection
    effect K_k = L/Q_k (more symbols per semantic dim -> more robust to
    noise). Mixing in diff samples muddles this because the IB splitter
    chose low-variance coords for s_{1,1}, making Delta s_{1,1} tiny and
    its measured eps driven by signal-energy rather than K_k. Paper
    Eq (16) already assumes a single eps per sub-stream that applies to
    both modes, so fitting on ref alone is consistent.

    Args:
        stream_key: short tag used in output filenames, e.g. "s11","s12","s2".
        data_stream: (N, Q_k) time-ordered tensor of stream samples s_k(t).
        Q_label: integer dim used in titles/legends.
        label_tex: LaTeX-formatted stream name for plot titles.
    """
    Q = data_stream.shape[1]
    assert Q == Q_label, f"Q mismatch: data has {Q}, expected {Q_label}"

    # Reference-mode fit: the raw feature stream, no residual mixing.
    data = data_stream.contiguous()
    mu = data.mean(dim=0)                              # per-stream mean (Q,)
    var_per_dim = (data - mu).pow(2).mean().item()     # scalar, for logging

    print(f"\n{'#' * 60}")
    print(f"# Stream {stream_key}  ({label_tex}, Q={Q})  N={data.shape[0]} (ref-only)")
    print(f"# ||mu||={mu.norm().item():.3f}  var_per_dim={var_per_dim:.4f}")
    print(f"# Ls={LS}, epochs={EPOCHS}")
    print(f"# SNR train={SNR_DB_TRAIN}, eval=[{SNR_DB_EVAL.min():.0f},"
          f"{SNR_DB_EVAL.max():.0f}]")
    print(f"{'#' * 60}")

    results = {}
    for L in LS:
        print(f"\n=== [{stream_key}] L={L} (K=L/Q={L/Q:.3f}) ===")
        enc, dec, loss_hist, cos_hist = train_one(
            L, data, log_prefix=f"[{stream_key} L={L}]")
        eps_vals = sweep_snr(enc, dec, data, SNR_DB_EVAL, mu)
        # Clip strictly-negative values to 0 for the fit (decoder worse
        # than the mean predictor is practically "eps=0").
        eps_for_fit = np.clip(eps_vals, 0.0, 1.0)
        # Gompertz params: A1, A2 in [0,1]; b > 0 controls vertical shift;
        # c > 0 controls rise rate.
        p0 = [max(0.01, eps_for_fit.min()),
              min(0.999, eps_for_fit.max()), 3.0, 0.3]
        popt, _ = curve_fit(
            gompertz, SNR_DB_EVAL, eps_for_fit, p0=p0,
            bounds=([0.0, 0.5, 0.001, 0.001], [1.0, 1.0, 50.0, 5.0]),
            maxfev=20000,
        )
        print(f"  eps range: [{eps_vals.min():.3f}, {eps_vals.max():.3f}]")
        print(f"  fit A1={popt[0]:.4f} A2={popt[1]:.4f} "
              f"B={popt[2]:.4f} C={popt[3]:.4f}")
        results[L] = {"snr_db": SNR_DB_EVAL.tolist(),
                      "eps": eps_vals.tolist(),
                      "gompertz": popt.tolist(),
                      "loss_hist": loss_hist.tolist(),
                      "cos_hist":  cos_hist.tolist()}

    # --- eps vs SNR plot ---
    markers = ["o", "s", "+", "^", "*", "D"]
    colors = plt.cm.viridis(np.linspace(0.0, 0.85, len(LS)))
    snr_fine = np.linspace(SNR_DB_EVAL.min(), SNR_DB_EVAL.max(), 300)

    fig, ax = plt.subplots(figsize=(7, 5))
    for L, color, mk in zip(LS, colors, markers):
        r = results[L]
        ax.plot(SNR_DB_EVAL, r["eps"], mk, color="#1f4e9e",
                markersize=7, markerfacecolor="none", markeredgewidth=1.0,
                label=f"L = {L}  (K={L / Q:.2f})")
        ax.plot(snr_fine, gompertz(snr_fine, *r["gompertz"]),
                "-", color="#d62728", lw=1.2, alpha=0.9)
    ax.set_xlabel(r"SNR, $\gamma$ (dB)")
    ax.set_ylabel(r"$\epsilon(\gamma) = \cos(s-\mu,\,\hat s-\mu)$")
    ax.set_title(
        rf"$\epsilon(\gamma)$ vs SNR for different $L$  ({label_tex}, $Q$={Q})")
    ax.grid(alpha=0.3)
    # Auto-fit y-axis to data with 5% padding on each side so the family
    # structure is readable whether A1..A2 spans (0,1) or a narrower band.
    eps_arr = np.array([results[L]["eps"] for L in LS])
    ylo = max(0.0, eps_arr.min() - 0.05)
    yhi = min(1.0, eps_arr.max() + 0.05)
    ax.set_ylim(ylo, yhi)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([0], [0], color="#d62728", lw=1.2,
                              label="Logistic regression"))
    labels.append("Logistic regression")
    ax.legend(handles=handles, labels=labels, loc="lower right", fontsize=9)
    fig.tight_layout()
    out_png = f"epsilon_fit_{stream_key}_vs_L.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"saved: {out_png}")
    plt.close(fig)

    # --- loss / train-cos plot ---
    fig2, (axA, axB) = plt.subplots(1, 2, figsize=(12, 4))
    for L, color in zip(LS, colors):
        r = results[L]
        xs = np.arange(1, len(r["loss_hist"]) + 1)
        axA.plot(xs, r["loss_hist"], color=color,
                 label=f"L={L} (K={L / Q:.2f})", lw=1.1)
        axB.plot(xs, r["cos_hist"], color=color,
                 label=f"L={L} (K={L / Q:.2f})", lw=1.1)
    axA.set_xlabel("Epoch")
    axA.set_ylabel("Training loss (MSE + 0.5·(1-cos))")
    axA.set_yscale("log"); axA.grid(alpha=0.3)
    axA.legend(fontsize=8, loc="upper right")
    axA.set_title(rf"Codec training loss ({label_tex}, $Q$={Q})")
    axB.set_xlabel("Epoch"); axB.set_ylabel("Train cosine similarity")
    axB.grid(alpha=0.3); axB.legend(fontsize=8, loc="lower right")
    axB.set_title(r"Train-time cosine (avg over SNR $\in$[-20,30] dB)")
    axB.set_ylim(0.0, 1.02)
    fig2.tight_layout()
    loss_png = f"codec_loss_{stream_key}.png"
    fig2.savefig(loss_png, dpi=150, bbox_inches="tight")
    print(f"saved: {loss_png}")
    plt.close(fig2)

    # --- Excel export: every curve in the two plots backed by raw data ---
    _export_results_to_excel(stream_key, Q, results)

    return results


def _export_results_to_excel(
    stream_key: str,
    Q: int,
    results: dict,
) -> None:
    """Dump everything the two PNGs show into one .xlsx (5 sheets).

    Sheets:
      eps_vs_SNR_measured  raw eps measurements at SNR_DB_EVAL per L.
      eps_vs_SNR_gompertz  Gompertz-predicted curve on a fine 300-pt grid per L
                            (same red lines the plot draws).
      gompertz_params       one row per L with A1, A2, B, C, and K = L/Q.
      loss_history          per-epoch training loss per L (log-scale axis).
      cos_history           per-epoch train-time cosine similarity per L.
    """
    import pandas as pd

    Ls = sorted(results.keys())
    snr_grid = np.asarray(results[Ls[0]]["snr_db"])
    snr_fine = np.linspace(snr_grid.min(), snr_grid.max(), 300)

    # Sheet 1: measured eps vs SNR
    meas = {"SNR_dB": snr_grid}
    for L in Ls:
        meas[f"eps_measured_L={L}"] = np.asarray(results[L]["eps"])
    meas_df = pd.DataFrame(meas)

    # Sheet 2: Gompertz-fitted eps on the fine grid
    fit = {"SNR_dB_fine": snr_fine}
    for L in Ls:
        fit[f"eps_gompertz_L={L}"] = gompertz(snr_fine, *results[L]["gompertz"])
    fit_df = pd.DataFrame(fit)

    # Sheet 3: fit params per L
    params_df = pd.DataFrame([
        {"L": L,
         "K_ratio": L / Q,
         "A1": results[L]["gompertz"][0],
         "A2": results[L]["gompertz"][1],
         "B":  results[L]["gompertz"][2],
         "C":  results[L]["gompertz"][3]}
        for L in Ls
    ])

    # Sheet 4/5: training curves (epoch-indexed, one column per L)
    max_epochs = max(len(results[L]["loss_hist"]) for L in Ls)

    def _pad(v, n):  # epoch counts are equal under current cfg, but be safe
        a = np.asarray(v, dtype=float)
        if len(a) == n:
            return a
        out = np.full(n, np.nan)
        out[:len(a)] = a
        return out

    loss_df = pd.DataFrame(
        {f"loss_L={L}": _pad(results[L]["loss_hist"], max_epochs) for L in Ls}
    )
    loss_df.insert(0, "epoch", np.arange(1, max_epochs + 1))

    cos_df = pd.DataFrame(
        {f"train_cos_L={L}": _pad(results[L]["cos_hist"], max_epochs) for L in Ls}
    )
    cos_df.insert(0, "epoch", np.arange(1, max_epochs + 1))

    out_xlsx = f"epsilon_fit_{stream_key}_vs_L.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        meas_df.to_excel(xw, sheet_name="eps_vs_SNR_measured", index=False)
        fit_df.to_excel(xw, sheet_name="eps_vs_SNR_gompertz", index=False)
        params_df.to_excel(xw, sheet_name="gompertz_params", index=False)
        loss_df.to_excel(xw, sheet_name="loss_history", index=False)
        cos_df.to_excel(xw, sheet_name="cos_history", index=False)
    print(f"saved: {out_xlsx}  (stream={stream_key}, Q={Q}, "
          f"{len(Ls)} L values × {len(snr_grid)} SNR points)")


def rewrite_config_epsilon_params(
    eps_per_stream: dict,
    config_path: str = "config.py",
) -> None:
    """Overwrite the `EPSILON_PARAMS = { ... }` block in config.py in-place.

    `eps_per_stream` must have keys "11", "12", "2" with inner dicts
    containing float A1, A2, B, C (Gompertz coefficients).
    """
    with open(config_path, "r") as f:
        lines = f.readlines()

    start = None
    for i, line in enumerate(lines):
        if (line.lstrip().startswith("EPSILON_PARAMS")
                and "=" in line and "{" in line):
            start = i
            break
    if start is None:
        raise RuntimeError(
            f"Could not find 'EPSILON_PARAMS = {{' in {config_path}")

    depth = lines[start].count("{") - lines[start].count("}")
    end = start
    while depth > 0 and end + 1 < len(lines):
        end += 1
        depth += lines[end].count("{") - lines[end].count("}")
    if depth != 0:
        raise RuntimeError(
            f"Unbalanced braces scanning EPSILON_PARAMS in {config_path}")

    new_block = ["EPSILON_PARAMS = {\n"]
    for s in ("11", "12", "2"):
        p = eps_per_stream[s]
        key = f'"{s}":'
        new_block.append(
            f'    {key:<6} {{"A1": {p["A1"]:.6f}, "A2": {p["A2"]:.6f}, '
            f'"B": {p["B"]:.6f}, "C": {p["C"]:.6f}}},\n'
        )
    new_block.append("}\n")

    with open(config_path, "w") as f:
        f.writelines(lines[:start] + new_block + lines[end + 1:])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--update_config", action="store_true",
                    help="After fitting, rewrite config.EPSILON_PARAMS with "
                         "the L=450 Gompertz fit (A1, A2, B, C) per sub-stream.")
    ap.add_argument("--config_path", type=str, default="config.py")
    args = ap.parse_args()

    torch.manual_seed(42); np.random.seed(42)
    print(f"device={device}")

    ckpt = torch.load("checkpoints/ib_splitter.pt", map_location="cpu",
                      weights_only=False)
    s_stage1 = ckpt["s_stage1"].float()
    mask_star = ckpt["mask_star"].float()
    top_idx = (mask_star > 0.5).nonzero(as_tuple=True)[0]
    bot_idx = (mask_star <= 0.5).nonzero(as_tuple=True)[0]
    Q_full = s_stage1.shape[1]
    Q1 = top_idx.numel()
    Q2 = bot_idx.numel()
    print(f"Q={Q_full} (Theia), Q1={Q1}, Q2={Q2}, "
          f"N_stage1={s_stage1.shape[0]}, Ls={LS}, epochs={EPOCHS}")

    s11_data = s_stage1[:, top_idx].contiguous()        # (N, Q1)
    s12_data = s_stage1[:, bot_idx].contiguous()        # (N, Q2)
    s2_data  = s_stage1.contiguous()                    # (N, Q)

    stream_specs = [
        ("s11", s11_data, Q1,     r"$s_{1,1}$ ref"),
        ("s12", s12_data, Q2,     r"$s_{1,2}$ ref"),
        ("s2",  s2_data,  Q_full, r"$s_2$ ref"),
    ]

    all_results = {}
    for key, data, Q_k, label in stream_specs:
        all_results[key] = run_stream(key, data, Q_k, label)

    # Dump the full per-stream JSON
    out = {stream: {str(L): v for L, v in per_L.items()}
           for stream, per_L in all_results.items()}
    with open("epsilon_fit_vs_L.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved: epsilon_fit_vs_L.json")

    # ---- Excel dump: one tidy workbook alongside the JSON ----
    # Sheet per stream with (snr_db, eps_L400, eps_L450, ...) + a summary
    # sheet of the Gompertz fits (A1, A2, B, C, R^2) across (stream, L).
    try:
        import pandas as pd
        xlsx_path = "epsilon_fit_vs_L.xlsx"
        summary_rows = []
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            for stream, per_L in all_results.items():
                snr = np.asarray(next(iter(per_L.values()))["snr_db"])
                cols = {"snr_db": snr}
                for L, r in sorted(per_L.items()):
                    cols[f"eps_L{L}"] = np.asarray(r["eps"])
                    A1, A2, B, C = r["gompertz"]
                    eps_clip = np.clip(np.asarray(r["eps"]), 0.0, 1.0)
                    ss_tot = ((eps_clip - eps_clip.mean()) ** 2).sum() or 1.0
                    pred = gompertz(snr, A1, A2, B, C)
                    r2 = 1.0 - ((eps_clip - pred) ** 2).sum() / ss_tot
                    summary_rows.append({
                        "stream": stream, "L": L, "K": L / (69 if stream == "s11"
                                                            else 315 if stream == "s12"
                                                            else 384),
                        "A1": A1, "A2": A2, "B": B, "C": C, "R_squared": r2,
                    })
                pd.DataFrame(cols).to_excel(xw, sheet_name=stream, index=False)
            pd.DataFrame(summary_rows).to_excel(xw, sheet_name="gompertz_fits",
                                                index=False)
        print(f"saved: {xlsx_path}")
    except ImportError:
        print("  (pandas/openpyxl unavailable; skipped xlsx dump)")

    # Optional: rewrite config.EPSILON_PARAMS with the L=450 Gompertz fit.
    if args.update_config:
        CANONICAL_L = 450
        key_map = {"s11": "11", "s12": "12", "s2": "2"}
        eps_per_stream = {}
        for sk, cfg_key in key_map.items():
            popt = all_results[sk][CANONICAL_L]["gompertz"]
            eps_per_stream[cfg_key] = {
                "A1": float(popt[0]), "A2": float(popt[1]),
                "B":  float(popt[2]), "C":  float(popt[3]),
            }
        rewrite_config_epsilon_params(eps_per_stream, args.config_path)
        print(f"rewrote EPSILON_PARAMS (L={CANONICAL_L}) in: {args.config_path}")


if __name__ == "__main__":
    main()
