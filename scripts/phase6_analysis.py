"""Phase 6 - error analysis on the stress-test results (no training).

Usage: python scripts/phase6_analysis.py --data <dir with landmarks/, index.csv, audit/>
                                         --results <results_stress dir> --out <dir>

Writes CSV tables plus phase6_report.md:
  A. clean accuracy per held-out signer and method
  B. per-class errors and confusions (tempobis.report.error_analysis)
  C. signer profile: framing, timing and hand-visibility statistics
  D. signer 3: per-class recall and top confusions vs the other folds
  E. feature shift of each signer against the rest, per feature group
  F. natural signing speed vs correctness (within-signer duration quartiles)
  G. are augmented copies near-duplicates after normalisation? (uniform vs motion-aware)
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

from tempobis import features as F
from tempobis import temporal as tm
from tempobis.dataset import GLOSSES
from tempobis.landmarks import load_landmarks
from tempobis.report import METHOD_LABELS, error_analysis

warnings.filterwarnings("ignore", message="An input array is constant")
CFG_T = dict(length=32, motion_alpha=0.3, motion_smooth=5, trim_quantiles=[0.02, 0.98])
MAIN = ["uniform", "motion_aware", "uniform_fullaug"]


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    df = df.reset_index()
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        rows.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                      for v in r) + " |")
    return "\n".join(rows)


def load_predictions(res: Path) -> pd.DataFrame:
    frames = []
    for f in sorted((res / "predictions").glob("*.npz")):
        fold, rest = f.stem.split("_seed")
        seed, method = rest.split("_", 1)
        with np.load(f) as z:
            frames.append(pd.DataFrame({"video_id": z["video_id"], "y_true": z["y_true"], "y_pred": z["y_pred"],
                                        "fold": fold, "seed": int(seed), "method": method}))
    p = pd.concat(frames, ignore_index=True)
    p["correct"] = p.y_true == p.y_pred
    p["signer"] = p.video_id.str.extract(r"signer(\d+)")[0].astype(int)
    return p


def video_profile(raw: dict, x: np.ndarray) -> dict:
    w, h = float(raw["width"]), float(raw["height"])
    pose = raw["pose"]
    ls, rs = pose[:, 11, :2], pose[:, 12, :2]
    sw_px = np.nanmedian(np.linalg.norm((ls - rs) * [w, h], axis=1))
    mid_y = np.nanmedian((ls[:, 1] + rs[:, 1]) / 2)
    N = len(x)
    a, b = tm.active_segment(x)
    act = np.zeros(N, bool); act[a:b + 1] = True
    det = {k: ~np.isnan(raw[k][:, 0, 0]) for k in ("lhand", "rhand")}
    any_det = det["lhand"] | det["rhand"]
    wy = F.wrist_heights(x)
    return dict(width=w, height=h, frames=N, shoulder_px=sw_px, shoulder_frac_w=sw_px / w,
                shoulder_mid_y=mid_y, core_frames=b - a + 1, active_frac=act.mean(),
                hand_det_active=any_det[act].mean(),
                hand_det_rest=any_det[~act].mean() if (~act).any() else np.nan,
                lhand_rate=det["lhand"].mean(), rhand_rate=det["rhand"].mean(),
                rest_wrist_y=float(np.max(np.percentile(wy, 90, axis=0))),
                flag_rest=x[~act, -2:].mean() if (~act).any() else np.nan)


def main(data: Path, res: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rep = ["# TempoBIS — Phase 6 error analysis", "",
           f"Results: `{res}` · predictions are clean (speed 1.0×), all folds and seeds.", ""]

    # ---------------------------------------------------------------- A
    r = pd.read_csv(res / "results.csv")
    clean = r[(r.factor == 1.0) & (r.perturbation == r.perturbation.iloc[0])]
    A = clean.pivot_table(index="test_signer", columns="method", values="accuracy").round(3)
    A.to_csv(out / "A_clean_acc_by_signer.csv")
    rep += ["## A. Clean accuracy per held-out signer (mean of 3 seeds)", "", md_table(A), ""]

    # ---------------------------------------------------------------- B
    stats = data / "landmark_stats.csv"
    rep += ["## B. Per-class errors", ""]
    for m in MAIN:
        txt = error_analysis(res, m, GLOSSES, stats if stats.exists() else None, top_k=10)
        (out / f"B_error_analysis_{m}.md").write_text(txt, encoding="utf-8")
        rep += [txt.replace("# Error analysis", f"### {METHOD_LABELS.get(m, m)} —"), ""]

    # ---------------------------------------------------------------- C
    idx = pd.read_csv(data / "index.csv")
    audit = data / "audit" / "audit_videos.csv"
    fps = pd.read_csv(audit).set_index("video_id")["fps"] if audit.exists() else None
    prof, seqs = [], {}
    for v in idx.video_id:
        raw = load_landmarks(data / "landmarks" / f"{v}.npz")
        x = F.frame_features(raw)
        seqs[v] = x
        prof.append({"video_id": v, **video_profile(raw, x)})
    P = pd.DataFrame(prof).merge(idx[["video_id", "signer", "label"]], on="video_id")
    if fps is not None:
        P["fps"] = P.video_id.map(fps)
        P["core_s"] = P.core_frames / P.fps
    P.to_csv(out / "C_video_profile.csv", index=False)
    cols = ["shoulder_px", "shoulder_frac_w", "shoulder_mid_y", "rest_wrist_y", "frames", "core_frames",
            "active_frac", "hand_det_active", "hand_det_rest", "lhand_rate", "flag_rest"] + \
           (["core_s", "fps"] if fps is not None else [])
    C = P.groupby("signer")[cols].median().round(3)
    C["res_1080p_frac"] = P.groupby("signer").height.apply(lambda s: (s >= 1080).mean()).round(2)
    C.to_csv(out / "C_signer_profile.csv")
    rep += ["## C. Signer profile (medians per signer)", "",
            "`shoulder_frac_w` = shoulder width / image width (framing: smaller = signer further away). "
            "`hand_det_rest` = hand detected while the wrists are down. `flag_rest` = mean detection flags "
            "outside the active segment (what the model sees there). `rest_wrist_y` in shoulder widths "
            "below the shoulders.", "", md_table(C), ""]

    # ---------------------------------------------------------------- D
    pred = load_predictions(res)
    pm = pred[pred.method.isin(["uniform", "motion_aware"])]
    rec = pm.groupby(["y_true", pm.signer == 3]).correct.mean().unstack()
    rec.columns = ["other_signers", "signer3"]
    rec.index = [GLOSSES[i] for i in rec.index]
    rec["gap"] = rec.signer3 - rec.other_signers
    D = rec.sort_values("gap").round(2)
    D.to_csv(out / "D_signer3_recall_by_class.csv")
    w3 = pm[(pm.signer == 3) & ~pm.correct]
    conf = (w3.groupby(["y_true", "y_pred"]).size().sort_values(ascending=False).head(12)
            .reset_index(name="count"))
    conf["true"] = conf.y_true.map(lambda i: GLOSSES[i]); conf["pred"] = conf.y_pred.map(lambda i: GLOSSES[i])
    conf = conf[["true", "pred", "count"]]
    conf.to_csv(out / "D_signer3_confusions.csv", index=False)
    predicted = w3.y_pred.map(lambda i: GLOSSES[i]).value_counts().head(8)
    rep += ["## D. Signer 3 (uniform + motion-aware, 3 seeds)", "",
            f"Classes with recall < 0.2 for signer 3: {int((D.signer3 < 0.2).sum())}/{len(D)} "
            f"(other signers: {int((D.other_signers < 0.2).sum())}).", "",
            "Recall per class (worst gap first):", "", md_table(D.head(15), "{:.2f}"), "",
            "Top confusions (true → predicted):", "", md_table(conf.set_index("true"), "{}"), "",
            "Most frequent wrong predictions (a few 'sink' classes = systematic shift):", "",
            md_table(predicted.rename("count").to_frame(), "{}"), ""]

    # ---------------------------------------------------------------- E
    X = np.stack([tm.uniform(seqs[v], 32) for v in idx.video_id])                 # (V, 32, 100)
    groups = {"pose": slice(0, F.N_POSE * 2), "lhand": slice(F.N_POSE * 2, (F.N_POSE + F.N_HAND) * 2),
              "rhand": slice((F.N_POSE + F.N_HAND) * 2, F.N_POINTS * 2), "flags": slice(F.N_POINTS * 2, F.FEAT_DIM)}
    phases = {"rest (first+last 4 steps)": np.r_[0:4, 28:32], "core (steps 8-23)": np.r_[8:24]}
    rows = []
    sig = idx.signer.to_numpy()
    for s in sorted(np.unique(sig)):
        for ph, steps in phases.items():
            Xi = X[:, steps]
            for g, sl in groups.items():
                a, b = Xi[sig == s][..., sl].reshape(-1, sl.stop - sl.start), Xi[sig != s][..., sl].reshape(-1, sl.stop - sl.start)
                sd = b.std(0) + 1e-6
                rows.append({"signer": s, "phase": ph, "group": g,
                             "mean_abs_z": float(np.mean(np.abs(a.mean(0) - b.mean(0)) / sd))})
    E = pd.DataFrame(rows).pivot_table(index=["phase", "signer"], columns="group", values="mean_abs_z").round(2)
    E.to_csv(out / "E_feature_shift.csv")
    rep += ["## E. Feature shift of each signer vs all others", "",
            "Mean |difference of means| / std of the other signers, per feature group, on uniform-resampled "
            "features. Large values in the rest phase = framing/visibility differences rather than signing.", "",
            md_table(E, "{:.2f}"), ""]

    # ---------------------------------------------------------------- F
    pv = pred.groupby(["method", "video_id"]).correct.mean().reset_index()
    pv = pv.merge(P[["video_id", "signer", "core_frames"] + (["core_s"] if fps is not None else [])], on="video_id")
    speed_col = "core_s" if fps is not None else "core_frames"
    pv["speed_q"] = pv.groupby(["method", "signer"])[speed_col].transform(
        lambda s: pd.qcut(s.rank(method="first"), 4, labels=["Q1 fastest", "Q2", "Q3", "Q4 slowest"]))
    Ft = pv[pv.method.isin(MAIN)].pivot_table(index="speed_q", columns="method", values="correct",
                                              observed=True).round(3)
    Ft.to_csv(out / "F_acc_by_natural_speed.csv")
    corr = pv[pv.method.isin(MAIN)].groupby("method").apply(
        lambda d: d.groupby("signer").apply(lambda g: g[speed_col].corr(g.correct, method="spearman")).mean())
    rep += ["## F. Natural signing speed vs clean accuracy", "",
            f"Videos split into quartiles of signing-segment duration ({speed_col}) **within each signer**, "
            "so signer difficulty does not leak in.", "", md_table(Ft), "",
            "Mean within-signer Spearman ρ(duration, correct): " +
            ", ".join(f"{METHOD_LABELS.get(m, m)} {v:+.3f}" for m, v in corr.items()), ""]

    # ---------------------------------------------------------------- G
    rng = np.random.default_rng(0)
    vids = rng.choice(idx.video_id.to_numpy(), min(300, len(idx)), replace=False)
    lab = idx.set_index("video_id").label
    Gr = []
    for norm in ("uniform", "motion_aware"):
        Z = {v: tm.normalize(seqs[v], norm, CFG_T) for v in vids}
        d_aug = [np.abs(tm.normalize(tm.random_tempo(seqs[v], rng), norm, CFG_T) - Z[v]).mean()
                 for v in vids for _ in range(2)]
        pairs = rng.choice(len(vids), (600, 2))
        same, diff = [], []
        for i, j in pairs:
            if i == j:
                continue
            d = np.abs(Z[vids[i]] - Z[vids[j]]).mean()
            (same if lab[vids[i]] == lab[vids[j]] else diff).append(d)
        Gr.append({"normalisation": norm, "aug_vs_original": np.mean(d_aug),
                   "same_class_pair": np.mean(same) if same else np.nan, "diff_class_pair": np.mean(diff),
                   "aug / same-class": np.mean(d_aug) / np.mean(same) if same else np.nan})
    G = pd.DataFrame(Gr).set_index("normalisation").round(4)
    G.to_csv(out / "G_aug_duplicate_check.csv")
    rep += ["## G. Are augmented copies near-duplicates after normalisation?", "",
            "Mean |Δ| between a normalised video and a normalised random_tempo copy of it (core/warp/hold, "
            "0.25–4×), compared with distances between two different videos.", "", md_table(G, "{:.4f}"), ""]

    text = "\n".join(rep)
    (out / "phase6_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="phase6")
    a = ap.parse_args()
    main(Path(a.data), Path(a.results), Path(a.out))
