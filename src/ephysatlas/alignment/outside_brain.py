"""Channels outside the brain.

A probe that is not inserted all the way has its top channels outside the brain, where they record
saline, agar or air rather than tissue. The published alignment methods place every channel in
the brain, so such a probe is pulled millimetres too deep. This module gives the alignment methods
a way to place channels outside the brain when the recording says so:

- :class:`OutsideDetector` -- the probability that each channel is outside the brain, from the
  recording alone: a logistic regression on the channel model's standardised features and their
  running median along the probe (``WINDOW`` channels), trained on the lab alignments of the
  model release's training insertions (a channel is outside when the lab places it in the void;
  channels the export pins to one point are left out). :func:`fit_outside_detector` fits it and
  :func:`load_outside_detector` reads it back from the localizer's fit directory.
- :class:`OutsideBrain` -- the detector and the settings, passed to
  :func:`~ephysatlas.alignment.histology.align_histology` and
  :class:`~ephysatlas.alignment.ephys_only.EphysOnlyLocalizer`.

Histology auto-alignment (``align_histology(..., outside_brain=...)``): the traced track is
extended ``extension_um`` above its top. The detector's probability is combined with a prior from
the histology alone (the tip at the deepest histology pick, the channels stacked above it at the
probe's pitch, the brain surface where the track enters the brain; a logistic ramp of width
``geometry_ramp_um``): their log-odds add, after the log-odds of the detector's training outside
fraction are taken out of the detector's (``base_rate_correction``; the detector was trained where
about 2% of channels are outside, and the prior already says where outside is likely). One
dynamic time warping places every channel: on a sample inside the brain a channel costs the
published feature cost (in units of the median cost over the traced track) plus
``weight * -log(1 - p)``; above the brain surface or below the brain it costs ``weight * -log p``.
The deepest channel pays ``tip_lambda`` per 100 µm beyond ``tip_tolerance_um`` from the expected
tip (``tip_offset_um`` from the deepest pick). The published step penalties and rigid fallback are
kept, so a probe with no evidence of channels outside is aligned as before, up to the tip term.

Ephys-only localization (``EphysOnlyLocalizer(..., outside_brain=...)``): each 100 µm depth bin
gets the mean log-odds of its channels (optionally combined with a prior from the planned
trajectory, ``plan_geometry``; off by default). A bin at a point inside the brain costs its
likelihood term plus ``ephys_only_weight * u * -log(1 - p_b)``; a bin outside costs
``ephys_only_weight * u * -log p_b + ephys_only_floor * u`` and no likelihood or lattice term;
``u`` is the probe's median likelihood term over bins and lattice voxels. Only bins above the
trajectory's first bin inside the brain may be outside (``ephys_only_top_only``): a probe is
not inserted all the way, it does not leave the brain at its tip.

Settings were chosen on development probes (IBL validation insertions, Petersen-lab probes of
training mice, and those probes withdrawn synthetically by 60 to 240 channels) before any test
probe was scored, with the detector trained on IBL insertions only. Histology: ``weight`` 1 with
the base-rate correction, the histology prior and the tip term (a wider tip band, 500 or 800 µm,
and the feature cost below the brain did no better). Ephys-only: ``ephys_only_weight`` 0.25,
outside only above the brain and a floor of 0.5 ``u`` per bin outside, without the plan prior:
of the variants that kept the IBL validation probes no worse than the published method, the
lowest mean distance (the plan prior, a weight of 0.5 and a floor of 1 did no better).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

# Running-median window (channels) of the detector inputs.
WINDOW = 11
# Inverse L2 regularisation of the detector's logistic regression.
C_REG = 0.1
# More than this many channels at one exact position: pinned past the traced track by the export.
PIN_MIN = 8
# Detector file in the fit directory.
DETECTOR_FILE = "outside_detector.json"
# Trace sampling of the histology track (µm).
TRACE_STEP_UM = 10.0


@dataclass
class OutsideBrainConfig:
    """Settings of the outside-aware alignment (chosen on development probes).

    Attributes:
        weight: Histology: ``a``, the weight of the outside evidence, in units of the median
            feature cost.
        extension_um: Histology: length added above the top of the traced track.
        geometry_ramp_um: Width of the logistic ramp of the geometric prior around the surface.
        histology_geometry: Histology: combine the detector with the prior from the histology.
        tip_offset_um: Histology: expected tip position relative to the deepest histology pick,
            along the track (negative = above it; median lab tip - deepest pick on development
            probes).
        tip_tolerance_um: Histology: no tip penalty within this distance of the expected tip.
        tip_lambda: Histology: penalty per 100 µm beyond the tolerance, in median-cost units.
        prior_tip_offset_um: Histology: where the histology prior puts the deepest channel,
            relative to the deepest histology pick (negative = above it).
        detector_weight: Histology: weight of the detector's log-odds when it is combined with
            the histology prior (0 = the prior alone).
        base_rate_correction: Histology: remove the detector's training base rate (the log-odds
            of the training outside fraction) before adding the prior's log-odds, so that
            "outside is rare" is not counted twice.
        outside_below_brain: Histology: trace samples below the brain's deepest sample count as
            outside (True), or keep the feature cost as in the published method (False: only
            the extension above the brain is outside).
        ephys_only_weight: Ephys-only: ``a``, in units of the probe's median likelihood term.
        ephys_only_top_only: Ephys-only: only bins above the first bin inside the brain may be
            outside (a bin past the bottom of the brain keeps the inside cost).
        ephys_only_floor: Ephys-only: a fixed cost per bin outside, in units of ``u``.
        plan_geometry: Ephys-only: combine the detector with the prior from the planned
            trajectory (the planned channels above the brain).
        plan_ramp_um: Ephys-only: width of the plan prior's ramp around the plan's surface.
    """

    weight: float = 1.0
    extension_um: float = 4000.0
    geometry_ramp_um: float = 300.0
    histology_geometry: bool = True
    tip_offset_um: float = -200.0
    tip_tolerance_um: float = 300.0
    tip_lambda: float = 10.0
    prior_tip_offset_um: float = 0.0
    detector_weight: float = 1.0
    base_rate_correction: bool = True
    outside_below_brain: bool = True
    ephys_only_weight: float = 0.25
    ephys_only_top_only: bool = True
    ephys_only_floor: float = 0.5
    plan_geometry: bool = False
    plan_ramp_um: float = 300.0


def logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(q) - np.log1p(-q)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def combine(
    p_detector: np.ndarray,
    p_prior: np.ndarray,
    detector_weight: float = 1.0,
    base_rate: Optional[float] = None,
) -> np.ndarray:
    """Detector and prior as independent evidence: their log-odds add.

    Args:
        detector_weight: Weight of the detector's log-odds (0 = the prior alone).
        base_rate: The detector's training outside fraction; its log-odds are removed from the
            detector's before the prior's are added (the detector's posterior already carries
            the training base rate). None: no correction.
    """
    lg = logit(p_detector)
    if base_rate is not None:
        lg = lg - float(logit(np.asarray(base_rate)))
    return sigmoid(logit(p_prior) + detector_weight * lg)


def running_median(x: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """``[C, F]`` centred running median along the rows (shorter windows at the ends)."""
    x = np.asarray(x, dtype=np.float64)
    h = window // 2
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.median(x[max(0, i - h) : i + h + 1], axis=0)
    return out


def detector_inputs(recorded_std: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """``[C, 2F]``: the standardised features (NaN as 0) and their running median."""
    x = np.nan_to_num(np.asarray(recorded_std, dtype=np.float64))
    return np.hstack([x, running_median(x, window)])


def pinned_mask(xyz: np.ndarray, pin_min: int = PIN_MIN) -> np.ndarray:
    """Channels that share their exact position with more than ``pin_min`` others."""
    xyz = np.round(np.asarray(xyz, dtype=np.float64), 9)
    _, inverse, counts = np.unique(xyz, axis=0, return_inverse=True, return_counts=True)
    return counts[np.asarray(inverse).reshape(-1)] > pin_min


@dataclass
class OutsideDetector:
    """Per-channel probability of being outside the brain (logistic regression).

    Attributes:
        feature_names: The channel model's features, in its order (the inputs are their
            standardised values and running medians).
        mean, scale: Input standardisation ``[2F]``.
        coef: ``[2F]`` weights; ``intercept`` the bias.
        window: Running-median window (channels).
        info: Training summary (probes, channels, outside fraction).
    """

    feature_names: list
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    window: int = WINDOW
    info: dict = field(default_factory=dict)

    def predict(self, recorded_std: np.ndarray) -> np.ndarray:
        """``[C]`` probability that each channel is outside the brain.

        Args:
            recorded_std: ``[C, F]`` the channel model's standardised recorded features
                (``ChannelModel.standardize``), row order (top first).
        """
        x = detector_inputs(recorded_std, self.window)
        z = (x - self.mean) / self.scale
        return sigmoid(z @ self.coef + self.intercept)

    @classmethod
    def fit(
        cls,
        recorded_std: Sequence[np.ndarray],
        outside: Sequence[np.ndarray],
        use: Sequence[np.ndarray],
        feature_names: Sequence[str],
        window: int = WINDOW,
        C: float = C_REG,
    ) -> "OutsideDetector":
        """Fit on probes: per probe ``[C, F]`` standardised features, ``[C]`` outside labels and
        ``[C]`` channels to use."""
        from sklearn.linear_model import LogisticRegression

        X = np.concatenate(
            [detector_inputs(x, window)[u] for x, u in zip(recorded_std, use)]
        )
        y = np.concatenate([np.asarray(o, bool)[u] for o, u in zip(outside, use)])
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale == 0] = 1.0
        clf = LogisticRegression(C=C, max_iter=3000).fit((X - mean) / scale, y)
        return cls(
            feature_names=list(feature_names),
            mean=mean,
            scale=scale,
            coef=clf.coef_[0].astype(np.float64),
            intercept=float(clf.intercept_[0]),
            window=int(window),
            info=dict(
                n_probes=len(recorded_std),
                n_channels=int(len(y)),
                outside_fraction=float(y.mean()),
                C=float(C),
            ),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("mean", "scale", "coef"):
            d[k] = np.asarray(d[k], dtype=float).tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "OutsideDetector":
        d = dict(d)
        for k in ("mean", "scale", "coef"):
            d[k] = np.asarray(d[k], dtype=np.float64)
        return cls(**d)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "OutsideDetector":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def training_labels(
    channel_model, recorded: np.ndarray, human_xyz: np.ndarray, brain_atlas
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(recorded_std [C, F], outside [C], use [C])`` of one training insertion: outside = the lab
    places the channel in the void; used = a signal, a lab position, not pinned."""
    from .geometry import region_ids, valid_xyz_mask
    from .histology import valid_channels

    recorded = np.asarray(recorded, dtype=np.float64)
    human = np.asarray(human_xyz, dtype=np.float64)
    ok = valid_xyz_mask(human)
    outside = np.zeros(len(human), bool)
    if ok.any():
        outside[ok] = region_ids(brain_atlas, human[ok], "Cosmos") == 0
    use = valid_channels(recorded) & ok & ~pinned_mask(human)
    return channel_model.standardize(recorded), outside, use


def fit_outside_detector(
    channel_model,
    dataset,
    brain_atlas,
    *,
    pids: Optional[Sequence[str]] = None,
    fit_dir: Optional[Path] = None,
) -> OutsideDetector:
    """Fit the detector on the release's training insertions (or ``pids``) and save it.

    Args:
        channel_model: :class:`~ephysatlas.alignment.models.ChannelModel`.
        dataset: :class:`~ephysatlas.alignment.data.ChannelDataset` (features in the release's
            feature order; the model's features are selected by name).
        brain_atlas: ``iblatlas.atlas.AllenAtlas``.
        pids: Training insertions; default: the model's ``train`` split.
        fit_dir: Where to save ``outside_detector.json``; default: the ephys-only localizer's
            fit directory of the model.
    """
    from ephysatlas.spatial_encoder.utils import FEATURE_LIST

    from .data import split_pids
    from .ephys_only import default_fit_dir

    pids = list(pids) if pids is not None else split_pids(channel_model, "train")
    have = set(map(str, dataset.pids))
    cols = [list(FEATURE_LIST).index(f) for f in channel_model.features]
    xs, ys, us = [], [], []
    for pid in map(str, pids):
        if pid not in have:
            continue
        pr = dataset.probe(pid)
        x, y, u = training_labels(
            channel_model,
            np.asarray(pr["features"])[:, cols],
            pr["human_xyz"],
            brain_atlas,
        )
        xs.append(x)
        ys.append(y)
        us.append(u)
    if not xs:
        raise ValueError("none of the training insertions is in the dataset")
    det = OutsideDetector.fit(xs, ys, us, channel_model.features)
    det.info["model_commit"] = str(getattr(channel_model, "model_commit", ""))
    det.save(
        Path(fit_dir or default_fit_dir(channel_model.model_commit)) / DETECTOR_FILE
    )
    return det


def load_outside_detector(
    channel_model, fit_dir: Optional[Path] = None
) -> OutsideDetector:
    """The detector saved by :func:`fit_outside_detector` for this model."""
    from .ephys_only import default_fit_dir

    path = Path(fit_dir or default_fit_dir(channel_model.model_commit)) / DETECTOR_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"no outside-brain detector at {path}; fit it with fit_outside_detector()"
        )
    det = OutsideDetector.load(path)
    if list(det.feature_names) != list(channel_model.features):
        raise ValueError(
            f"{path} was fitted on other features than the channel model's"
        )
    return det


@dataclass
class OutsideBrain:
    """What the alignment methods need to place channels outside the brain.

    Attributes:
        detector: The fitted :class:`OutsideDetector`.
        brain_atlas: ``iblatlas.atlas.AllenAtlas`` (which positions are inside the brain).
        config: :class:`OutsideBrainConfig`.
    """

    detector: OutsideDetector
    brain_atlas: object
    config: OutsideBrainConfig = field(default_factory=OutsideBrainConfig)

    def p_outside(self, recorded_std: np.ndarray) -> np.ndarray:
        return self.detector.predict(recorded_std)

    _inside_flat: Optional[np.ndarray] = field(default=None, repr=False)

    def inside_brain(self, xyz_m: np.ndarray) -> np.ndarray:
        """``[N]`` positions (m) inside the brain (atlas label not void); outside the volume is
        outside."""
        if self._inside_flat is None:
            self._inside_flat = (np.asarray(self.brain_atlas.label) != 0).ravel()
        xyz = np.asarray(xyz_m, dtype=np.float64).reshape(-1, 3)
        ok = np.isfinite(xyz).all(axis=1)
        out = np.zeros(len(xyz), bool)
        if ok.any():
            out[ok] = self._inside_flat[self.brain_atlas._lookup(xyz[ok], mode="clip")]
        return out


# -------------------------------------------------------------------------------------------------
# Histology auto-alignment
# -------------------------------------------------------------------------------------------------


def extend_trace(
    trace_xyz: np.ndarray, extension_um: float, step_um: float = TRACE_STEP_UM
) -> tuple[np.ndarray, int]:
    """``(trace with extension_um more above its top, number of samples added)``, along the
    direction of the trace's top 500 µm."""
    t = np.asarray(trace_xyz, dtype=np.float64)
    k = min(len(t) - 1, int(500 / step_um))
    u = t[0] - t[k]
    u /= max(np.linalg.norm(u), 1e-12)
    n = int(round(extension_um / step_um))
    above = t[0] + np.outer(np.arange(n, 0, -1) * step_um * 1e-6, u)
    return np.vstack([above, t]).astype(np.float32), n


def tip_index(trace_xyz: np.ndarray, tip_xyz: np.ndarray) -> int:
    """Index of the trace sample nearest ``tip_xyz`` (the deepest histology pick)."""
    d = np.linalg.norm(
        np.asarray(trace_xyz, np.float64) - np.asarray(tip_xyz, np.float64)[None],
        axis=1,
    )
    return int(np.argmin(d))


def deepest_pick(picks_xyz: np.ndarray) -> np.ndarray:
    """The histology pick with the lowest z (m)."""
    p = np.asarray(picks_xyz, dtype=np.float64)
    return p[int(np.argmin(p[:, 2]))]


def histology_geometry_prior(
    n_channels: int,
    valid: np.ndarray,
    j_tip: int,
    j_surface: int,
    samples_per_channel: float,
    ramp_samples: float,
) -> np.ndarray:
    """``[C]`` prior that each channel is above the brain surface, from the histology alone: the
    deepest valid channel at the deepest pick (trace sample ``j_tip``), the others stacked above
    it at the probe's pitch; logistic ramp of ``ramp_samples`` around the surface sample."""
    rows = np.flatnonzero(valid)
    last = rows[-1] if len(rows) else n_channels - 1
    j = j_tip - (last - np.arange(n_channels)) * samples_per_channel
    return sigmoid((j_surface - j) / ramp_samples)


def outside_cost(
    feature_cost: np.ndarray,
    p_rows: np.ndarray,
    inside: np.ndarray,
    n_ext: int,
    weight: float,
    *,
    j_tip: Optional[int] = None,
    tip_offset_samples: float = -20.0,
    tip_tolerance_samples: float = 30.0,
    tip_lambda: float = 10.0,
    outside_below: bool = True,
) -> np.ndarray:
    """``[R, n_ext + L]`` the outside-aware cost of the valid rows on the extended trace.

    Args:
        feature_cost: ``[R, L]`` squared feature distances on the traced track.
        p_rows: ``[R]`` probability that each row is outside the brain.
        inside: ``[L]`` traced samples inside the brain.
        n_ext: Samples added above the trace.
        weight: ``a``.
        j_tip: Extended-trace index of the deepest histology pick (no tip term when None).
        outside_below: Samples below the brain's deepest sample count as outside; False: they
            keep the feature cost (only the samples above the brain are outside).
    """
    c_track = np.asarray(feature_cost, dtype=np.float64)
    scale = float(np.median(c_track))
    scale = scale if scale > 0 else 1.0
    n_rows, L = c_track.shape
    inside_ext = np.concatenate([np.zeros(n_ext, bool), np.asarray(inside, bool)])
    ib = np.flatnonzero(inside_ext)
    first, last = (ib[0], ib[-1]) if len(ib) else (n_ext, n_ext + L - 1)
    inner = np.zeros(n_ext + L, bool)
    inner[first : (last + 1 if outside_below else None)] = True
    q = np.clip(np.asarray(p_rows, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    c = np.empty((n_rows, n_ext + L))
    c[:, n_ext:] = c_track / scale
    c[:, inner] += (weight * -np.log1p(-q))[:, None]
    c[:, ~inner] = (weight * -np.log(q))[:, None]
    if j_tip is not None and tip_lambda > 0:
        j = np.arange(n_ext + L)
        over = np.clip(
            np.abs(j - (j_tip + tip_offset_samples)) - tip_tolerance_samples, 0, None
        )
        c[-1] += tip_lambda * over / 10.0
    return c


def rigid_from_cost(cost: np.ndarray) -> tuple[int, int, list]:
    """Best constant shift of the rows along the samples (mean cost of the diagonal)."""
    c = np.asarray(cost, dtype=np.float64)
    n, m = c.shape
    best_k, best = 0, np.inf
    rows = np.arange(n)
    for k in range(0, m - n + 1):
        v = c[rows, k + rows]
        mv = v.mean() if np.all(np.isfinite(v)) else np.inf
        if mv < best:
            best, best_k = mv, k
    return best_k, best_k + n - 1, [(i, best_k + i) for i in range(n)]


# -------------------------------------------------------------------------------------------------
# Ephys-only localization
# -------------------------------------------------------------------------------------------------


def plan_geometry_prior(
    inside_planned: np.ndarray, spacing_um: float, ramp_um: float
) -> np.ndarray:
    """``[C]`` prior that each channel is above the brain from the plan alone: the top run of
    planned channels outside the brain ends at row ``k``; logistic ramp of ``ramp_um`` around it."""
    inside_planned = np.asarray(inside_planned, bool)
    k = int(np.argmax(inside_planned)) if inside_planned.any() else len(inside_planned)
    r = np.arange(len(inside_planned))
    return sigmoid((k - 0.5 - r) * spacing_um / ramp_um)


def bin_probabilities(
    p_channels: np.ndarray, channel_idx: Sequence[np.ndarray]
) -> np.ndarray:
    """``[B]`` probability of each depth bin: the mean log-odds of its channels."""
    lg = logit(p_channels)
    return np.clip(
        np.array([sigmoid(lg[rows].mean()) for rows in channel_idx]), 1e-4, 1.0 - 1e-4
    )
