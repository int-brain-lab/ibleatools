"""Probe alignment and localization with the Ephys Atlas models.

Three ways to place a Neuropixels probe's recording channels in the brain:

- :func:`align_histology` -- along the probe's reconstructed histology trace, by warping the
  recorded channel features onto the channel-level model's predictions along the trace;
- :func:`align_histology_with_units` -- the same, adding the spike-sorted units' likelihood
  under the unit-level model to the cost;
- :class:`EphysOnlyLocalizer` (:func:`localize_ephys_only` for a single probe) -- without
  histology: search the brain for the trajectory whose predicted features best explain the
  recording (Student-t likelihood + planned-trajectory prior).

Both histology methods and the ephys-only localizer take ``outside_brain``
(:class:`OutsideBrain`, :mod:`.outside_brain`) to let channels lie outside the brain when the
recording says so, instead of pulling a partly inserted probe deeper.

All return an :class:`AlignmentResult`, scored against a reference alignment by
:func:`alignment_metrics` and drawn by :func:`plot_alignment_result`. Long-running calls take a
``progress(fraction, message)`` callback. Models load from the Hugging Face Hub
(:class:`ChannelModel`, :class:`UnitModel`); :mod:`.runner` runs many probes offline.
"""

from .ephys_only import (
    EphysOnlyLocalizer,
    PlannedTrajectoryUnavailable,
    localize_ephys_only,
)
from .histology import align_histology
from .outside_brain import (
    OutsideBrain,
    OutsideBrainConfig,
    OutsideDetector,
    fit_outside_detector,
    load_outside_detector,
)
from .metrics import alignment_metrics, result_metrics
from .models import (
    CHANNEL_MODEL_REPO_ID,
    CHANNEL_MODEL_REVISION,
    UNIT_MODEL_REPO_ID,
    UNIT_MODEL_REVISION,
    VINTAGE,
    ChannelModel,
    UnitModel,
)
from .plotting import plot_alignment_result
from .progress import ProgressCallback, print_progress
from .result import METHOD_LABELS, AlignmentResult
from .unit_cost import align_histology_with_units

__all__ = [
    "AlignmentResult",
    "CHANNEL_MODEL_REPO_ID",
    "CHANNEL_MODEL_REVISION",
    "ChannelModel",
    "EphysOnlyLocalizer",
    "METHOD_LABELS",
    "OutsideBrain",
    "OutsideBrainConfig",
    "OutsideDetector",
    "PlannedTrajectoryUnavailable",
    "ProgressCallback",
    "UNIT_MODEL_REPO_ID",
    "UNIT_MODEL_REVISION",
    "UnitModel",
    "VINTAGE",
    "align_histology",
    "align_histology_with_units",
    "alignment_metrics",
    "fit_outside_detector",
    "load_outside_detector",
    "localize_ephys_only",
    "plot_alignment_result",
    "print_progress",
    "result_metrics",
]
