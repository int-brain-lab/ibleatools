"""Inputs of the insertion quality control: every insertion of a feature release (its recording
and its human-aligned positions) and the mouse of each."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ephysatlas.spatial_encoder.utils import FEATURE_GROUPS


def default_results_dir(vintage: str) -> Path:
    from ephysatlas.unit_level_encoder.config import DEFAULT_RESULTS_DIR

    return Path(DEFAULT_RESULTS_DIR) / "qc" / vintage


def default_data_dir() -> Path:
    from ephysatlas.unit_level_encoder.config import DEFAULT_DATA_DIR

    return Path(DEFAULT_DATA_DIR)


@dataclass
class QCDataset:
    """Every insertion of a feature release, channel arrays in row order (top of the probe first).

    Attributes:
        pids: ``[N]`` insertion ids.
        features: ``[N, C, F]`` channel features (feature units), ``feature_names`` order.
        human_xyz, planned_xyz: ``[N, C, 3]`` human-aligned and planned channel positions (m).
        channel_labels: ``[N, C]`` bad-channel labels (0 good, 1 dead, 2 noisy, 3 outside).
        probe_model: ``[N]`` probe model (``3A``, ``PRB_1_4_0480_1``, ...).
    """

    pids: np.ndarray
    features: np.ndarray
    human_xyz: np.ndarray
    planned_xyz: np.ndarray
    channel_labels: np.ndarray
    probe_model: np.ndarray
    feature_names: list

    @property
    def probe_family(self) -> np.ndarray:
        """``3A`` or ``NP1`` per insertion."""
        return np.where(self.probe_model == "3A", "3A", "NP1")

    def component_index(self, component: str) -> np.ndarray:
        names = FEATURE_GROUPS[component]
        return np.array([self.feature_names.index(f) for f in names])

    def index(self, pid: str) -> int:
        return int(np.flatnonzero(self.pids == str(pid))[0])

    @classmethod
    def load(cls, vintage: str, data_dir: Optional[Path] = None) -> "QCDataset":
        """Load every insertion of ``vintage`` (``ea_active``, ``agg_full``), none excluded."""
        from ephysatlas.alignment.data import ChannelDataset
        from ephysatlas.spatial_encoder.utils import FEATURE_LIST

        data_dir = Path(data_dir or default_data_dir())
        ds = ChannelDataset.load(vintage, data_dir=data_dir, exclude_pids=[])
        channels = pd.read_parquet(
            data_dir / "ea_active" / vintage / "agg_full" / "channels.pqt"
        )
        features = pd.read_parquet(
            data_dir / "ea_active" / vintage / "agg_full" / "raw_ephys_features.pqt",
            columns=["channel_labels"],
        )
        channels = channels.join(features, how="left")
        labels = np.zeros(ds.human_xyz.shape[:2], dtype=np.int8)
        models = []
        for i, pid in enumerate(ds.pids):
            ch = channels.loc[pid].sort_index(ascending=False)  # row order: top first
            xyz = ch[["x", "y", "z"]].to_numpy(float)
            if not np.allclose(xyz, ds.human_xyz[i], atol=1e-7, equal_nan=True):
                raise ValueError(
                    f"{pid}: channel order differs from the feature arrays"
                )
            labels[i] = np.nan_to_num(ch["channel_labels"].to_numpy(float)).astype(
                np.int8
            )
            models.append(str(ch["probe_model"].iloc[0]))
        return cls(
            pids=ds.pids.astype(str),
            features=ds.features.astype(np.float32),
            human_xyz=ds.human_xyz.astype(np.float64),
            planned_xyz=ds.planned_xyz.astype(np.float64),
            channel_labels=labels,
            probe_model=np.asarray(models),
            feature_names=list(FEATURE_LIST),
        )


def insertion_mice(
    pids,
    project: str = "ibl_neuropixel_brainwide_01",
    data_dir: Optional[Path] = None,
    label: Optional[str] = None,
) -> dict:
    """The mouse of each insertion, for the swap test.

    Read from the ``subject`` column of the project's probe details
    (:func:`ephysatlas.data.download_probe_details`, public S3 bucket).

    Parameters
    ----------
    pids : iterable of str
        Insertion ids.
    project : str, optional
        Project of the probe details.
    data_dir : Path, optional
        Local data root, defaults to :func:`default_data_dir`.
    label : str, optional
        Release of the probe details, defaults to ``ephysatlas.data.CELLS_AGGREGATES_LABEL``.

    Returns
    -------
    dict
        ``{pid: subject}``; insertions missing from the probe details are left out.
    """
    from ephysatlas.data import CELLS_AGGREGATES_LABEL, download_probe_details

    root = data_dir or default_data_dir()
    label = label or CELLS_AGGREGATES_LABEL
    path = download_probe_details(root, project=project, label=label)
    table = pd.read_parquet(path)
    if "subject" not in table:  # local copy older than the subject column
        path = download_probe_details(
            root, project=project, overwrite=True, label=label
        )
        table = pd.read_parquet(path)
    table = table[["pid", "subject"]].dropna()
    known = dict(zip(table["pid"].astype(str), table["subject"].astype(str)))
    return {p: known[p] for p in map(str, pids) if p in known}
