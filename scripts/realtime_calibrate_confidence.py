"""Calibrate the real-time localizer's channel confidence and feature fit on held-out insertions.

The real-time tools (the Open Ephys Probe Localizer, the SpikeGLX viewer) report, for every
estimate, its feature fit against the range of correctly localized IBL recordings and, for every
channel, the probability that its estimated Cosmos / Beryl region is the right one
(:mod:`ephysatlas.realtime.quality`). This script fits both on the held-out (test) insertions of
the channel model's release, localized from their plan by the same localizer
(``run_alignment_heldout.py --methods ephys_only --ephys-only-features lf_ap_no_detection``):

- per channel whose histology position is in the brain: the region agreement at its estimated
  position and whether its estimated region is the histology one; ``P(correct) = logistic(a + b
  agreement)`` per level (cross-validated by insertion in the report);
- per insertion: the median feature fit at the estimate (its 10th / 50th / 90th / 95th
  percentiles are the reference range shown live).

Writes ``channel_confidence.json`` in the localizer's fit directory (where the pipeline and
``export_localizer_bundle.py`` read it) and ``channel_confidence_report.txt`` next to it.

Usage::

    python scripts/realtime_calibrate_confidence.py
    python scripts/realtime_calibrate_confidence.py --heldout-dir <results>/alignment/heldout_1.0.0_lf_ap_no_detection
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ephysatlas.unit_level_encoder.config import DEFAULT_RESULTS_DIR

# %% User settings (each can also be given on the command line; see --help) ----------------------
FEATURE_SET = "lf_ap_no_detection"
SIGMA_UM, N_SHELLS, N_DIRS = 250.0, 8, 16  # region agreement offsets (as in the plugin)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--channel-revision", default=None, help="Hub tag (default: the package's)")
    parser.add_argument("--feature-set", default=FEATURE_SET)
    parser.add_argument(
        "--heldout-dir",
        type=Path,
        default=None,
        help="run_alignment_heldout.py output (default: heldout_<revision>_<feature set>)",
    )
    parser.add_argument("--vintage", default=None, help="feature release (default: the model's)")
    args = parser.parse_args()

    from iblatlas.atlas import AllenAtlas
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold

    from ephysatlas.alignment import ChannelModel, EphysOnlyLocalizer
    from ephysatlas.alignment.data import ChannelDataset
    from ephysatlas.realtime.quality import (
        CALIBRATION_FILE,
        Calibration,
        agreement_offsets_um,
        bin_fit,
        region_labels,
        shell_radii_um,
    )

    cm = ChannelModel(revision=args.channel_revision) if args.channel_revision else ChannelModel()
    ba = AllenAtlas()
    localizer = EphysOnlyLocalizer(cm, ba, feature_set=args.feature_set)
    heldout = args.heldout_dir or (
        DEFAULT_RESULTS_DIR / "alignment" / f"heldout_{cm.revision}_{args.feature_set}"
    )
    files = sorted((heldout / "results" / "ephys_only").glob("*.npz"))
    if not files:
        parser.error(f"no ephys_only results in {heldout}")
    dataset = ChannelDataset.load(args.vintage or cm.data_vintage, exclude_pids=[])
    labels = region_labels(ba)
    offsets = agreement_offsets_um(SIGMA_UM, N_SHELLS, N_DIRS)
    region_id = np.asarray(ba.regions.id)
    nu, n_feat = float(localizer.params["nu"]), len(localizer.feature_names)
    metrics = pd.read_csv(heldout / "alignment_metrics.csv")
    metrics = metrics[metrics.method == "ephys_only"].set_index("pid")
    print(f"[calibrate] {len(files)} held-out insertions in {heldout}", flush=True)

    rows, ins, skipped = [], [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        pid = str(z["pid"])
        try:
            truth = np.asarray(dataset.probe(pid)["human_xyz"], dtype=np.float64)
        except KeyError:
            skipped.append((pid, "not in the release"))
            continue
        est = np.asarray(z["channel_xyz"], dtype=np.float64)
        if truth.shape != est.shape:
            skipped.append((pid, f"{len(truth)} histology vs {len(est)} estimated channels"))
            continue
        recorded = np.asarray(z["recorded"], dtype=np.float64)
        boc = np.asarray(z["diag_bin_channel_index"])
        fb = bin_fit(localizer, recorded, np.asarray(z["trace_xyz"], dtype=np.float64))
        fb_plan = bin_fit(localizer, recorded, np.asarray(z["diag_init_xyz"], dtype=np.float64))
        if pid in metrics.index:  # the fit is the likelihood's residual: they must agree
            lik = float((0.5 * (nu + n_feat) * np.log1p(n_feat * fb / (nu - 2.0))).sum())
            ref = float(metrics.loc[pid, "likelihood_sum"])
            if abs(lik - ref) > 1e-3 * max(1.0, abs(ref)):
                skipped.append((pid, f"fit inconsistent with the run ({lik:.3f} vs {ref:.3f})"))
                continue
        valid = np.asarray(z["valid"], dtype=bool) & np.isfinite(truth).all(1) & (boc >= 0)
        r_est = {lv: labels.rows(est, lv) for lv in ("Cosmos", "Beryl")}
        r_true = {lv: labels.rows(truth, lv) for lv in ("Cosmos", "Beryl")}
        use = valid & (r_true["Cosmos"] >= 0) & (region_id[np.clip(r_true["Cosmos"], 0, None)] != 0)
        agree = {lv: labels.agreement(est, lv, offsets) for lv in ("Cosmos", "Beryl")}
        dist = np.linalg.norm(est - truth, axis=1) * 1e6
        for c in np.flatnonzero(use):
            rows.append(dict(
                pid=pid, channel=int(c), fit=fb[boc[c]], dist_um=dist[c],
                cosmos_ok=r_est["Cosmos"][c] == r_true["Cosmos"][c],
                beryl_ok=r_est["Beryl"][c] == r_true["Beryl"][c],
                cosmos_agree=agree["Cosmos"][c], beryl_agree=agree["Beryl"][c],
            ))
        if use.any():
            ins.append(dict(
                pid=pid, fit_median=float(np.median(fb)), fit_plan_median=float(np.median(fb_plan)),
                median_distance_um=float(np.median(dist[use])),
                cosmos_acc=float(np.mean(r_est["Cosmos"][use] == r_true["Cosmos"][use])),
                beryl_acc=float(np.mean(r_est["Beryl"][use] == r_true["Beryl"][use])),
            ))
    ch, ins = pd.DataFrame(rows), pd.DataFrame(ins)
    print(f"[calibrate] {len(ch)} channels of {len(ins)} insertions; skipped {len(skipped)}", flush=True)

    groups = ch.pid.to_numpy()
    cal, lines = {}, [f"held-out run: {heldout}", f"model: {cm.revision} ({localizer.model_commit}), "
                      f"feature set {args.feature_set}", ""]
    for lv in ("cosmos", "beryl"):
        x, y = ch[f"{lv}_agree"].to_numpy(), ch[f"{lv}_ok"].to_numpy().astype(int)
        pcv = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(x, y, groups):
            m = LogisticRegression(C=1e6).fit(x[tr, None], y[tr])
            pcv[te] = m.predict_proba(x[te, None])[:, 1]
        m = LogisticRegression(C=1e6).fit(x[:, None], y)
        cal[lv] = dict(a=float(m.intercept_[0]), b=float(m.coef_[0, 0]))
        ch[f"{lv}_conf_cv"] = pcv
        g = ch.groupby("pid").agg(pred=(f"{lv}_conf_cv", "mean"), obs=(f"{lv}_ok", "mean"))
        lines += [
            f"{lv}: P(correct) = logistic({cal[lv]['a']:.4f} + {cal[lv]['b']:.4f} * agreement)",
            f"  channels {len(y)}, accuracy {y.mean():.3f}; cross-validated (5 folds by insertion) "
            f"AUC {roc_auc_score(y, pcv):.3f}, Brier {brier_score_loss(y, pcv):.4f} "
            f"(constant {brier_score_loss(y, np.full(len(y), y.mean())):.4f})",
            f"  per insertion: expected vs observed accuracy Spearman {spearmanr(g.pred, g.obs)[0]:.2f}, "
            f"median |difference| {np.median(np.abs(g.pred - g.obs)):.3f}",
        ]
    q = ins.fit_median.quantile([0.1, 0.5, 0.9, 0.95])
    lines += [
        "",
        "feature fit (median over the depth bins), held-out insertions: "
        + ", ".join(f"{int(p * 100)}%: {v:.3f}" for p, v in q.items()),
        f"  at the plan: median {ins.fit_plan_median.median():.3f}; Spearman of the estimate's fit "
        f"with its median distance to the histology {spearmanr(ins.fit_median, ins.median_distance_um)[0]:.2f}",
    ] + [f"skipped {p}: {why}" for p, why in skipped]
    calibration = Calibration(
        sigma_um=SIGMA_UM,
        radii_um=shell_radii_um(SIGMA_UM, N_SHELLS).tolist(),
        n_dirs=N_DIRS,
        calibration=cal,
        fit_reference=dict(p10=float(q[0.1]), p50=float(q[0.5]), p90=float(q[0.9]), p95=float(q[0.95])),
        n_insertions=int(len(ins)),
        n_channels=int(len(ch)),
        extra=dict(
            model_commit=str(localizer.model_commit),
            feature_set=args.feature_set,
            heldout_run=heldout.name,
        ),
    )
    path = calibration.save(Path(localizer.fit_dir) / CALIBRATION_FILE)
    (path.parent / "channel_confidence_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"[calibrate] wrote {path}")
    print(json.dumps(calibration.to_dict(), indent=1))


if __name__ == "__main__":
    main()
