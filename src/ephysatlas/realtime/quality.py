"""How good an estimate is: the feature fit and the calibrated channel confidence.

The same measures as the Open Ephys Probe Localizer (``EphysOnlyLocalizer::binFit`` /
``addConfidence`` in its ``Source/Localization/Realtime``), so that both tools report the same
numbers:

- **feature fit** of each depth bin at a trajectory, ``f_b = |W (x_b - mu_r) - W G(p_b)|^2 / F``:
  the mean squared whitened residual of the localizer's features, without the plan prior. The
  estimate's fit is its median over the bins; the plan's, the same at the planned seed
  trajectory. Lower is better; the calibration holds its range on held-out IBL insertions.
- **region agreement** of a channel: the share of 128 fixed positions around its estimated
  position (8 shells at the chi(3) quantiles ``(i + 0.5) / 8`` of an isotropic Gaussian of
  ``sigma_um`` = 250 µm, times 16 Fibonacci directions: offset ``k`` at shell ``k // 16``,
  ``z = 1 - (2 (k % 16) + 1) / 16``, azimuth ``k`` times the golden angle) whose region is the
  channel's, read from region label volumes on a 50 µm grid (:class:`RegionLabels`, those of the
  plugin's bundle).
- **confidence** of a channel's region: ``P = 1 / (1 + exp(-(a + b agreement)))`` per level
  (Cosmos, Beryl), fitted on held-out insertions localized with the same model and feature set
  (``scripts/realtime_calibrate_confidence.py``); 0 for channels without a signal. The
  **expected accuracy** of an estimate is the mean confidence of the channels with a signal
  estimated inside the brain: the expected share of them in the right region.

The calibration is stored with the localizer's fit (``fit_dir/channel_confidence.json``,
:data:`CALIBRATION_FILE`) and copied into the bundle's manifest (``channel_confidence``). A fit
without one uses :data:`BUILTIN_CALIBRATION`, the plugin's built-in constants (``ChannelConfidenceModel``
in ``EphysOnlyLocalizer.hpp``): 195 held-out insertions localized with the 2026_W45 model.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

CALIBRATION_FILE = "channel_confidence.json"  # in the localizer's fit_dir
SIGMA_UM = 250.0
N_SHELLS = 8
N_DIRS = 16
LABEL_STEP_UM = 50.0
LEVELS = ("Cosmos", "Beryl")


def agreement_offsets_um(
    sigma_um: float = SIGMA_UM, n_shells: int = N_SHELLS, n_dirs: int = N_DIRS
) -> np.ndarray:
    """``[n_shells * n_dirs, 3]`` the offsets (µm) of the region agreement (module doc)."""
    return _offsets(shell_radii_um(sigma_um, n_shells), n_dirs)


def _offsets(radii_um, n_dirs: int) -> np.ndarray:
    radii = np.asarray(radii_um, dtype=np.float64)
    k = np.arange(len(radii) * int(n_dirs))
    z = 1.0 - (2.0 * (k % n_dirs) + 1.0) / n_dirs
    rho = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * k
    return radii[k // n_dirs, None] * np.column_stack([rho * np.cos(phi), rho * np.sin(phi), z])


def shell_radii_um(sigma_um: float = SIGMA_UM, n_shells: int = N_SHELLS) -> np.ndarray:
    """``[n_shells]`` radii: the chi(3) quantiles ``(i + 0.5) / n_shells`` times ``sigma_um``."""
    from scipy.stats import chi2

    return sigma_um * np.sqrt(chi2.ppf((np.arange(n_shells) + 0.5) / n_shells, 3))


def region_rows(regions, ids) -> np.ndarray:
    """Rows of the iblatlas region table (``brain_atlas.regions``) of Allen region ids (as
    ``BrainAtlas.get_labels`` and :func:`ephysatlas.alignment.geometry.region_ids` return them);
    0 (void) for ids not in the table."""
    ids = np.asarray(ids).astype(np.int64)
    table = np.asarray(regions.id).astype(np.int64)
    order = np.argsort(table, kind="stable")
    pos = np.clip(np.searchsorted(table[order], ids), 0, len(table) - 1)
    found = table[order][pos] == ids
    void = int(np.flatnonzero(table == 0)[0]) if (table == 0).any() else 0
    return np.where(found, order[pos], void)


class RegionLabels:
    """Cosmos and Beryl regions on a regular grid over the atlas, as rows of the region table: the
    bundle's ``labels_cosmos.npy`` / ``labels_beryl.npy``. A position reads its nearest grid
    node (clipped to the grid), as ``LocalizerBundle::regionAt`` does; both hemispheres.

    Args:
        origin_m: ``[3]`` position of node ``(0, 0, 0)`` (m; x ML, y AP, z DV).
        step_um: Grid spacing.
        volumes: ``{"Cosmos": [nx, ny, nz], "Beryl": ...}`` region rows.
        regions: The iblatlas region table the rows refer to (``brain_atlas.regions``).
    """

    def __init__(self, origin_m, step_um: float, volumes: dict, regions):
        self.origin_m = np.asarray(origin_m, dtype=np.float64)
        self.step_um = float(step_um)
        self.volumes = {k: np.asarray(v) for k, v in volumes.items()}
        self.regions = regions
        self.shape = np.array(self.volumes[LEVELS[0]].shape)

    @classmethod
    def from_atlas(cls, brain_atlas, step_um: float = LABEL_STEP_UM) -> "RegionLabels":
        """Built from ``brain_atlas`` (an iblatlas ``AllenAtlas``) over its whole volume."""
        from ephysatlas.alignment.geometry import region_ids

        bc = brain_atlas.bc
        lims = [np.sort(np.asarray(lim, dtype=np.float64)) for lim in (bc.xlim, bc.ylim, bc.zlim)]
        step = float(step_um) * 1e-6
        axes = [np.arange(lo, hi + 0.5 * step, step) for lo, hi in lims]
        X, Y, Z = np.meshgrid(*axes, indexing="ij")
        xyz = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float32)
        volumes = {
            level: region_rows(brain_atlas.regions, region_ids(brain_atlas, xyz, level))
            .reshape(X.shape)
            .astype(np.uint16)
            for level in LEVELS
        }
        return cls([a[0] for a in axes], step_um, volumes, brain_atlas.regions)

    def rows(self, xyz_m, level: str) -> np.ndarray:
        """``[...]`` region rows at positions ``[..., 3]`` (m); -1 for non-finite positions."""
        xyz = np.asarray(xyz_m, dtype=np.float64)
        ok = np.isfinite(xyz).all(axis=-1)
        i = np.rint((np.where(ok[..., None], xyz, 0.0) - self.origin_m) / (self.step_um * 1e-6))
        i = np.clip(i.astype(np.int64), 0, self.shape - 1)
        out = self.volumes[level][i[..., 0], i[..., 1], i[..., 2]].astype(np.int64)
        return np.where(ok, out, -1)

    def agreement(self, xyz_m, level: str, offsets_um: np.ndarray) -> np.ndarray:
        """``[C]`` share of the positions ``xyz_m + offsets`` in the region at ``xyz_m`` (0 for a
        non-finite position)."""
        xyz = np.asarray(xyz_m, dtype=np.float64).reshape(-1, 3)
        own = self.rows(xyz, level)
        around = self.rows(xyz[:, None, :] + np.asarray(offsets_um)[None] * 1e-6, level)
        out = (around == own[:, None]).mean(axis=1)
        return np.where(own >= 0, out, 0.0)


_LABEL_CACHE: dict = {}
_LABEL_LOCK = threading.Lock()


def region_labels(brain_atlas, step_um: float = LABEL_STEP_UM) -> RegionLabels:
    """:meth:`RegionLabels.from_atlas`, built once per atlas and spacing in this process (about
    10 s; thread-safe, so a thread can build it ahead of the first estimate)."""
    key = (id(brain_atlas), float(step_um))
    with _LABEL_LOCK:
        if key not in _LABEL_CACHE:
            _LABEL_CACHE[key] = RegionLabels.from_atlas(brain_atlas, step_um)
        return _LABEL_CACHE[key]


@dataclass
class Calibration:
    """The channel confidence's calibration and the feature fit's reference range (module doc):
    the content of ``channel_confidence.json``. ``builtin`` marks :data:`BUILTIN_CALIBRATION`."""

    sigma_um: float
    radii_um: list
    n_dirs: int
    calibration: dict  # {"cosmos": {"a", "b"}, "beryl": {"a", "b"}}
    fit_reference: dict  # {"p10", "p50", "p90", "p95"} of held-out insertions' fit
    n_insertions: int = 0
    n_channels: int = 0
    extra: dict = field(default_factory=dict)
    builtin: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        known = {
            "sigma_um", "radii_um", "n_shells", "n_dirs", "calibration", "fit_reference",
            "n_insertions", "n_channels",
        }
        return cls(
            sigma_um=float(d["sigma_um"]),
            radii_um=[float(r) for r in d["radii_um"]],
            n_dirs=int(d["n_dirs"]),
            calibration={k: dict(a=float(v["a"]), b=float(v["b"])) for k, v in d["calibration"].items()},
            fit_reference={k: float(v) for k, v in d["fit_reference"].items()},
            n_insertions=int(d.get("n_insertions", 0)),
            n_channels=int(d.get("n_channels", 0)),
            extra={k: v for k, v in d.items() if k not in known},
        )

    def to_dict(self) -> dict:
        return dict(
            sigma_um=self.sigma_um,
            n_shells=len(self.radii_um),
            n_dirs=self.n_dirs,
            radii_um=list(self.radii_um),
            calibration=self.calibration,
            fit_reference=self.fit_reference,
            n_insertions=self.n_insertions,
            n_channels=self.n_channels,
            **self.extra,
        )

    @classmethod
    def load(cls, path) -> Optional["Calibration"]:
        path = Path(path)
        if not path.exists():
            return None
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def for_localizer(cls, localizer, builtin: bool = True) -> Optional["Calibration"]:
        """The calibration in the localizer's fit directory; else :data:`BUILTIN_CALIBRATION`
        (None with ``builtin=False``)."""
        cal = cls.load(Path(localizer.fit_dir) / CALIBRATION_FILE)
        return cal if cal is not None or not builtin else BUILTIN_CALIBRATION

    def describe(self) -> str:
        """As the plugin's ``localization.json`` ``confidence_calibration``."""
        if self.builtin:
            return f"built-in: {self.n_insertions} held-out IBL insertions (2026_W45 model)"
        return f"{CALIBRATION_FILE}: {self.n_insertions} held-out IBL insertions"

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    def offsets_um(self) -> np.ndarray:
        """The offsets of the region agreement this calibration was fitted with."""
        return _offsets(self.radii_um, self.n_dirs)

    def confidence(self, agreement, level: str) -> np.ndarray:
        c = self.calibration[level.lower()]
        return 1.0 / (1.0 + np.exp(-(c["a"] + c["b"] * np.asarray(agreement, dtype=np.float64))))


def bin_fit(localizer, features: np.ndarray, trace_xyz_m: np.ndarray, prep: Optional[dict] = None) -> np.ndarray:
    """``[B]`` the feature fit of each depth bin of a recording at a trajectory (module doc).

    Args:
        localizer: The :class:`~ephysatlas.alignment.EphysOnlyLocalizer` that localized it.
        features: ``[C, F]`` the recorded features given to the localizer.
        trace_xyz_m: ``[B, 3]`` the trajectory at the bin centres (m, either hemisphere), e.g. an
            ``AlignmentResult.trace_xyz``.
        prep: The localizer's ``_prepare`` of ``features`` (computed when None).
    """
    from ephysatlas.alignment.ephys_only import DenseGrid, mirror_left

    if prep is None:
        prep = localizer._prepare(np.asarray(features, dtype=np.float64), "", wg=localizer.wg)
    tr = mirror_left(np.asarray(trace_xyz_m, dtype=np.float64) * 1e6, unit=1e6)
    ids, w, _ = localizer.grid.locate(tr)
    e = prep["wx"] - DenseGrid.interp(prep["wg"], ids, w)
    return (e * e).sum(axis=1) / e.shape[1]


def plan_trace_xyz_m(localizer, planned_xyz: np.ndarray, prep: dict) -> np.ndarray:
    """``[B, 3]`` the planned seed trajectory at the bin centres (m, left hemisphere): where the
    search from the plan starts."""
    from ephysatlas.alignment.ephys_only import planned_seed, trace_points

    seed, z_sign = planned_seed(np.asarray(planned_xyz, dtype=np.float64), localizer.anneal_cfg)
    trace, _ = trace_points(seed, prep["bins"].centers_um, z_sign, localizer.anneal_cfg)
    return np.asarray(trace, dtype=np.float64) * 1e-6


@dataclass
class Quality:
    """The quality of one estimate (module doc). Region rows are rows of the brain atlas's region
    table (-1 for a non-finite position)."""

    bin_fit: np.ndarray  # [B]
    fit: float
    plan_fit: float  # NaN without a plan
    rows: dict  # level -> [C]
    agreement: dict  # level -> [C]
    confidence: dict  # level -> [C] (NaN without a calibration; 0 for channels without signal)
    expected_accuracy: dict  # level -> float (NaN without a calibration)
    fit_reference: Optional[dict] = None  # p10 / p50 / p90 / p95 on held-out insertions


def estimate_quality(
    localizer,
    features: np.ndarray,
    result,
    planned_xyz: Optional[np.ndarray] = None,
    *,
    labels: Optional[RegionLabels] = None,
    calibration: Optional[Calibration] = None,
    channel_xyz: Optional[np.ndarray] = None,
    valid: Optional[np.ndarray] = None,
) -> Quality:
    """The feature fit, region agreement, confidence and expected accuracy of an estimate.

    Args:
        localizer: The localizer that made ``result``.
        features: ``[R, F]`` the features it localized.
        result: Its ``AlignmentResult`` (``trace_xyz``, ``channel_xyz``, ``valid``).
        planned_xyz: ``[R, 3]`` the plan it started from (m), or None.
        labels: Region labels (default: :func:`region_labels` of the localizer's atlas).
        calibration: Default :meth:`Calibration.for_localizer` (the plugin's built-in one when
            the fit has none).
        channel_xyz, valid: The positions (m) and signal flags of the channels to score, when
            not the localizer's rows (e.g. a probe's recorded channels, ``ProbeLayout.channel_xyz``).
    """
    from ephysatlas.alignment.ephys_only import valid_positions

    x = np.asarray(features, dtype=np.float64)
    prep = localizer._prepare(x, "", wg=localizer.wg)
    fb = bin_fit(localizer, x, result.trace_xyz, prep)
    finite = fb[np.isfinite(fb)]
    fit = float(np.median(finite)) if len(finite) else float("nan")
    plan_fit = float("nan")
    if planned_xyz is not None and valid_positions(np.asarray(planned_xyz)).sum() >= 2:
        pf = bin_fit(localizer, x, plan_trace_xyz_m(localizer, planned_xyz, prep), prep)
        pf = pf[np.isfinite(pf)]
        plan_fit = float(np.median(pf)) if len(pf) else float("nan")
    if calibration is None:
        calibration = Calibration.for_localizer(localizer)
    labels = labels or region_labels(localizer.brain_atlas)
    xyz = np.asarray(result.channel_xyz if channel_xyz is None else channel_xyz, dtype=np.float64)
    ok = np.asarray(result.valid if valid is None else valid, dtype=bool)
    offsets = (
        calibration.offsets_um() if calibration is not None else agreement_offsets_um()
    )
    rows, agree, conf, acc = {}, {}, {}, {}
    region_id = np.asarray(labels.regions.id)
    for level in LEVELS:
        r = labels.rows(xyz, level)
        a = labels.agreement(xyz, level, offsets)
        rows[level], agree[level] = r, a
        if calibration is None:
            conf[level] = np.full(len(xyz), np.nan)
            acc[level] = float("nan")
            continue
        c = np.where(ok, calibration.confidence(a, level), 0.0)
        in_brain = ok & (r >= 0) & (region_id[np.clip(r, 0, None)] != 0)
        conf[level] = c
        acc[level] = float(c[in_brain].mean()) if in_brain.any() else 0.0
    return Quality(
        bin_fit=fb,
        fit=fit,
        plan_fit=plan_fit,
        rows=rows,
        agreement=agree,
        confidence=conf,
        expected_accuracy=acc,
        fit_reference=dict(calibration.fit_reference) if calibration is not None else None,
    )


# The plugin's built-in calibration (``ChannelConfidenceModel``): 195 held-out insertions of the
# 2026_W45 model, the 27 features without spike detection.
BUILTIN_CALIBRATION = Calibration(
    sigma_um=SIGMA_UM,
    radii_um=[
        160.70381161374527, 244.11911608590856, 303.869144897578, 357.7726356583062,
        412.0140579608043, 471.99318646136703, 547.3930969853428, 676.1686428258547,
    ],
    n_dirs=N_DIRS,
    calibration=dict(
        cosmos=dict(a=-2.4405439438804435, b=4.777211280502682),
        beryl=dict(a=-2.381062762465125, b=4.043585621367401),
    ),
    fit_reference=dict(
        p10=0.48889440410923757, p50=0.7578719759986198, p90=1.2150300177235898,
        p95=1.3340368237464246,
    ),
    n_insertions=195,
    n_channels=72840,
    builtin=True,
)
