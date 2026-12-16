"""Save each estimate as the Open Ephys Probe Localizer does.

One folder per localization session, named ``<YYYY-MM-DD_HH-MM-SS>_<probe>_<stream>``
(:func:`session_dir_name`) under ``<recording folder>/Probe Localizer/``, holding

- ``channels.csv``: the latest estimate, one row per channel, top of the probe first: position in
  IBL coordinates (µm from bregma; x ML right +, y AP anterior +, z DV up +) and in Allen CCF
  coordinates (µm; AP, DV, ML, as iblatlas ``AllenAtlas.xyz2ccf``), Cosmos and Beryl region with
  its confidence, and the feature fit of the channel's depth bin;
- ``localization.json``: the latest update: probe, plan, model, feature fit (estimate, plan and the
  held-out reference range), expected accuracy, score and trajectory;
- ``updates.csv``: one line per update.

``localization.json`` and ``channels.csv`` are rewritten at each update (through a temporary file,
so a reader never sees half a file); ``updates.csv`` gets one line. The columns and keys are those
of the plugin's ``Source/Localization/LocalizationExport.cpp`` (format ``probe-localizer/1``), so
the same tools read both; the Python engine adds ``engine`` and ``channel_model``.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

FORMAT = "probe-localizer/1"
FOLDER = "Probe Localizer"
CHANNEL_COLUMNS = (
    "row,channel,electrode,depth_um,valid,x_um,y_um,z_um,ccf_ap_um,ccf_dv_um,ccf_ml_um,"
    "cosmos_id,cosmos_acronym,cosmos_confidence,beryl_id,beryl_acronym,beryl_confidence,bin_fit"
)
UPDATE_COLUMNS = (
    "time,snippets,update_seconds,feature_fit,plan_feature_fit,expected_accuracy_cosmos,"
    "expected_accuracy_beryl,score,theta_deg,phi_deg,length_um,top_x_um,top_y_um,top_z_um,"
    "deepest_x_um,deepest_y_um,deepest_z_um"
)
COORDINATES = (
    "xyz: IBL, um from bregma (x ML right +, y AP anterior +, z DV up +); "
    "ccf: Allen CCF, um (AP, DV, ML), as iblatlas AllenAtlas.xyz2ccf"
)


def _squash(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", s.lower())


def _legal(s: str) -> str:
    s = re.sub(r'[ |/\\:]', lambda m: "_" if m.group() in " |" else "-", s)
    return re.sub(r'[<>"?*\x00-\x1f]', "", s).strip(". ")


def session_dir_name(probe: str, stream: str = "", when: Optional[float] = None) -> str:
    """``<YYYY-MM-DD_HH-MM-SS>_<probe>_<stream>``: the probe is left out when the stream's name
    contains it, spaces and ``|`` become ``_``, ``/ \\ :`` become ``-``."""
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(when))
    parts = [] if (stream and _squash(probe) and _squash(probe) in _squash(stream)) else [probe]
    parts += [stream] if stream else []
    return "_".join([stamp] + [_legal(p) for p in parts if p])


def ccf_ap_dv_ml(xyz_um: np.ndarray) -> np.ndarray:
    """``[..., 3]`` Allen CCF (AP, DV, ML; µm) of IBL positions (µm), as ``AllenAtlas.xyz2ccf``
    (bregma at CCF ML 5739, AP 5400, DV 332 µm)."""
    p = np.asarray(xyz_um, dtype=np.float64)
    return np.stack([5400.0 - p[..., 1], 332.0 - p[..., 2], 5739.0 + p[..., 0]], axis=-1)


def _num(v, decimals: int) -> str:
    v = float(v)
    return f"{v:.{decimals}f}" if np.isfinite(v) else ""


def _var(v, decimals: int):
    v = float(v)
    return round(v, decimals) if np.isfinite(v) else None


def _triple(p, decimals: int) -> list:
    return [_var(v, decimals) for v in p]


def _replace_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def save_update(
    session_dir,
    update,
    localizer,
    *,
    probe: str,
    stream: str = "",
    serial_number: str = "",
    plan_file: str = "",
    plan_probe: str = "",
    plan_format: str = "",
    region_level: str = "Cosmos",
    standard_channels: bool = True,
) -> Path:
    """Write one update (an :class:`~ephysatlas.realtime.online.Update`) of a session (module
    doc). ``update.quality`` gives the fit and the confidence; without it those stay empty.
    ``standard_channels``: the localizer's rows are the channels of a standard Neuropixels 1.0
    (bank 0: row r is channel and electrode 383 - r); else those columns stay empty (the rows
    are positions along the shank, ``updates.npz`` maps them to the recorded channels).
    Returns the session folder."""
    from .quality import Calibration

    out = Path(session_dir)
    out.mkdir(parents=True, exist_ok=True)
    res, q = update.result, update.quality
    now = datetime.now().astimezone().isoformat(timespec="milliseconds")
    um = np.asarray(res.channel_xyz, dtype=np.float64) * 1e6
    C = len(um)
    nan3 = np.full(3, np.nan)
    top, tip = (um[0], um[-1]) if C else (nan3, nan3)
    valid = np.asarray(res.valid, dtype=bool)
    boc = np.asarray(res.diagnostics.get("bin_channel_index", np.full(C, -1)))
    regions = localizer.brain_atlas.regions
    identity = bool(standard_channels)

    lines = [CHANNEL_COLUMNS]
    ccf = ccf_ap_dv_ml(um)
    for r in range(C):
        ch = C - 1 - r
        fit = q.bin_fit[boc[r]] if (q is not None and boc[r] >= 0) else np.nan
        cells = [str(r), str(ch) if identity else "", str(ch) if identity else "",
                 _num(20.0 * (ch // 2) + 20.0, 0), "1" if valid[r] else "0"]
        cells += [_num(v, 1) for v in um[r]] + [_num(v, 1) for v in ccf[r]]
        for level in ("Cosmos", "Beryl"):
            row = int(q.rows[level][r]) if q is not None else -1
            ok = row >= 0
            cells += [str(int(regions.id[row])) if ok else "",
                      str(regions.acronym[row]) if ok else "",
                      _num(q.confidence[level][r], 3) if q is not None else ""]
        cells.append(_num(fit, 4))
        lines.append(",".join(cells))

    d = res.diagnostics
    nan = float("nan")
    ref = (q.fit_reference if q is not None else None) or {}
    fit = q.fit if q is not None else nan
    plan_fit = q.plan_fit if q is not None else nan
    acc = q.expected_accuracy if q is not None else {"Cosmos": nan, "Beryl": nan}
    cal = Calibration.for_localizer(localizer)
    cm = localizer.channel_model
    doc = dict(
        format=FORMAT,
        time=now,
        probe=probe,
        display_stream=stream,
        probe_serial_number=serial_number,
        ap_stream=stream,
        lf_stream=stream,
        snippets=int(update.n_snippets),
        update_seconds=_var(update.localize_s, 2),
        plan_file=str(plan_file or ""),
        plan_probe=str(plan_probe or ""),
        plan_format=str(plan_format or ""),
        bundle="",
        engine="python",
        channel_model=dict(
            revision=str(getattr(cm, "revision", "") or ""),
            commit=str(getattr(localizer, "model_commit", "") or ""),
            data_vintage=str(getattr(cm, "data_vintage", "") or ""),
        ),
        feature_set=str(localizer.feature_set),
        displayed_region_level=region_level,
        feature_fit=dict(
            estimate=_var(fit, 4),
            plan=_var(plan_fit, 4),
            heldout_ibl_p10=_var(ref.get("p10", nan), 4),
            heldout_ibl_median=_var(ref.get("p50", nan), 4),
            heldout_ibl_p90=_var(ref.get("p90", nan), 4),
        ),
        expected_accuracy=dict(
            cosmos=_var(acc["Cosmos"], 4), beryl=_var(acc["Beryl"], 4)
        ),
        confidence_calibration=cal.describe() if cal is not None else "none",
        score=_var(d.get("score", nan), 5),
        kept_incumbent=bool(d.get("kept_incumbent", False)),
        trajectory=dict(
            top_channel_xyz_um=_triple(top, 1),
            deepest_channel_xyz_um=_triple(tip, 1),
            top_channel_ccf_apdvml_um=_triple(ccf_ap_dv_ml(top), 1),
            deepest_channel_ccf_apdvml_um=_triple(ccf_ap_dv_ml(tip), 1),
            theta_deg=_var(d.get("theta_deg", nan), 3),
            phi_deg=_var(d.get("phi_deg", nan), 3),
            length_um=_var(d.get("length_um", nan), 1),
            bin_centres_xyz_um=[
                _triple(p, 1) for p in np.asarray(res.trace_xyz, dtype=np.float64) * 1e6
            ],
        ),
        coordinates=COORDINATES,
        channels="channels.csv",
    )
    line = ",".join(
        [now, str(int(update.n_snippets)), _num(update.localize_s, 2), _num(fit, 4),
         _num(plan_fit, 4), _num(acc["Cosmos"], 4), _num(acc["Beryl"], 4),
         _num(d.get("score", nan), 5), _num(d.get("theta_deg", nan), 3),
         _num(d.get("phi_deg", nan), 3), _num(d.get("length_um", nan), 1)]
        + [_num(v, 1) for v in top] + [_num(v, 1) for v in tip]
    )
    updates = out / "updates.csv"
    if not updates.exists():
        updates.write_text(UPDATE_COLUMNS + "\n", encoding="utf-8", newline="\n")
    with open(updates, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
    _replace_text(out / "channels.csv", "\n".join(lines) + "\n")
    _replace_text(out / "localization.json", json.dumps(doc, indent=1))
    return out
