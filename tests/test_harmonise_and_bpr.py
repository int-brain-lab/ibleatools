"""Unit tests for upstream filter harmonisation and BPR-only (FOOOF-on-BPR) extraction."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import neuropixel

from ibldsp.harmonise import DC_HIGHPASS, NP1_AP_HIGHPASS
from ephysatlas.feature_computation import (
    compute_features_from_raw,
    destripe_ap_lf,
)

FIXTURES = Path(__file__).parent / "fixtures"
LF_DATA = np.load(FIXTURES / "lf_destriped.npy").astype(np.float32)
FS_AP = 30000.0
FS_LF = 2500.0
GEOMETRY = neuropixel.trace_header(version=1)


def test_harmonise_matches_np1_and_np2_synthetic_spike():
    """A synthetic signal through NP1 (causal 300 Hz HP) vs NP2 (full band) matches after harmonise=True."""
    rng = np.random.default_rng(42)
    nc, ns = 32, 30000  # 1.0 s @ 30 kHz
    geom = {
        "x": np.tile([0.0, 32.0], nc // 2),
        "y": np.repeat(np.arange(nc // 2) * 20.0, 2),
        "sample_shift": np.zeros(nc),
        "shank": np.zeros(nc, dtype=int),
    }
    # Common source signal (pink noise + sharp biphasic spike on ch 8)
    s = rng.standard_normal((nc, ns)) * 1e-5
    t = np.arange(ns) / FS_AP
    spike = -1e-4 * np.exp(-0.5 * ((t - 0.5) / 0.00018) ** 2) + 0.5e-4 * np.exp(
        -0.5 * ((t - 0.50038) / 0.00028) ** 2
    )
    s[8] += spike

    f = np.fft.rfftfreq(ns, 1.0 / FS_AP)
    S = np.fft.rfft(s, axis=-1)
    raw_np1 = np.fft.irfft(
        S * DC_HIGHPASS.response(f) * NP1_AP_HIGHPASS.response(f), n=ns, axis=-1
    )
    raw_np2 = np.fft.irfft(S * DC_HIGHPASS.response(f), n=ns, axis=-1)

    # Without harmonise, causal phase shifts spike waveform on NP1 vs NP2
    ap1_raw, _ = destripe_ap_lf(
        raw_np1, None, fs_ap=FS_AP, geometry=geom, neuropixel_version=1, harmonise=False
    )
    ap2_raw, _ = destripe_ap_lf(
        raw_np2, None, fs_ap=FS_AP, geometry=geom, neuropixel_version=2, harmonise=False
    )
    # With harmonise=True, both converge to |H_target|^2
    ap1_h, _ = destripe_ap_lf(
        raw_np1, None, fs_ap=FS_AP, geometry=geom, neuropixel_version=1, harmonise=True
    )
    ap2_h, _ = destripe_ap_lf(
        raw_np2, None, fs_ap=FS_AP, geometry=geom, neuropixel_version=2, harmonise=True
    )

    sl = slice(14850, 15150)  # 10 ms around the spike
    r_before = float(np.corrcoef(ap1_raw[8, sl], ap2_raw[8, sl])[0, 1])
    r_after = float(np.corrcoef(ap1_h[8, sl], ap2_h[8, sl])[0, 1])
    assert r_after > 0.999, (
        f"Expected harmonised NP1/NP2 r > 0.999, got {r_after:.5f} (before={r_before:.5f})"
    )
    assert r_after > r_before + 0.02


def test_bpr_only_runs_fooof_directly_on_bpr():
    """With bpr_only=True, lf features (incl. FOOOF) run directly on BPR and match *_bpr columns."""
    with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
        df_std = compute_features_from_raw(
            raw_ap=None,
            raw_lf=LF_DATA,
            fs_lf=FS_LF,
            geometry=GEOMETRY,
            neuropixel_version=1,
            features_to_compute=["lf", "csd"],
            output_dir=Path(tmp1),
            harmonise=True,
            bpr_only=False,
        )
        df_bpr = compute_features_from_raw(
            raw_ap=None,
            raw_lf=LF_DATA,
            fs_lf=FS_LF,
            geometry=GEOMETRY,
            neuropixel_version=1,
            features_to_compute=["lf", "csd"],
            output_dir=Path(tmp2),
            harmonise=True,
            bpr_only=True,
        )

    # In bpr_only mode, rms_lf and psd_* MUST equal rms_lf_bpr and psd_*_bpr identically
    np.testing.assert_allclose(
        df_bpr["rms_lf"], df_bpr["rms_lf_bpr"], rtol=1e-6, atol=1e-12
    )
    for band in ("delta", "theta", "alpha", "beta", "gamma", "lfp"):
        np.testing.assert_allclose(
            df_bpr[f"psd_{band}"], df_bpr[f"psd_{band}_bpr"], rtol=1e-6, atol=1e-6
        )
        # And *_csd / *_bpr must match standard harmonised extraction identically!
        np.testing.assert_allclose(
            df_bpr[f"psd_{band}_csd"], df_std[f"psd_{band}_csd"], rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(
            df_bpr[f"psd_{band}_bpr"], df_std[f"psd_{band}_bpr"], rtol=1e-6, atol=1e-6
        )

    # FOOOF (aperiodic + residual) must be finite and distinct from raw LFP FOOOF
    assert np.isfinite(df_bpr["aperiodic_offset"]).all()
    assert np.isfinite(df_bpr["aperiodic_exponent"]).all()
    assert np.isfinite(df_bpr["psd_residual_theta"]).all()
    assert not np.allclose(df_bpr["aperiodic_offset"], df_std["aperiodic_offset"])
