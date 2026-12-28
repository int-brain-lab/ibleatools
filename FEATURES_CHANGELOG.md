# Features Changelog

The features are released when necessary with the following tag: yyyy_Www
2024_W50 means it has been released on the week 50 of 2024.

This file documents the changes to the features for supported feature versions.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [2026_W52]

### Added
- **Zero-phase NP1/NP2 analog filter harmonisation (`ibldsp.harmonise`)**:
  - Channel features: applied to both raw AP (`300 Hz` HPF + `0.5 Hz` DC HPF) and raw LF (`500 Hz` LPF + `0.5 Hz` DC HPF) before destriping, turning causal first-order front-end RC filters into matched zero-phase second-order responses $|H_t|^2$ across NP1 and NP2 (using nominal specification corners `300 / 500 / 0.5 Hz`).
  - Unit / cell aggregates (`cells_aggregates/2026_W52/`): post-extraction AP `300 Hz` harmonisation applied to stored 128-sample waveforms (zero-padded `n_pad=256`, no taper) for both NP1 (`ibl_neuropixel_brainwide_01`) and NP2 (`u19_proj1_multiareacom`), with recomputed harmonised waveform shape features (`raw__*` unharmonised backups preserved).
- **11 FOOOF-on-BPR (`*_bpr`) spectral parameterization columns** on channel features, computed directly on upstream Cadzow-denoised bipolar-referenced LFP (axial electric field, `V/m`) alongside the existing 7 `*_bpr` band-power columns:
  - Aperiodic / fit quality (5): `aperiodic_offset_bpr`, `aperiodic_exponent_bpr`, `decay_fit_error_bpr`, `decay_fit_r_squared_bpr`, `decay_n_peaks_bpr`
  - Residual band power (6): `psd_residual_delta_bpr`, `psd_residual_theta_bpr`, `psd_residual_alpha_bpr`, `psd_residual_beta_bpr`, `psd_residual_gamma_bpr`, `psd_residual_lfp_bpr`
- **`ModelBprFeatures` schema & `raw_lf_bpr` feature group**: extracted all `*_bpr` columns (7 band-power/RMS + 11 FOOOF-on-BPR) out of `ModelCsdFeatures` into a dedicated `ModelBprFeatures` class alongside `ModelLfFeatures`.
- Full NP2 multi-area communication cohort (`multi_area_comm`: 2,402 shanks channel features; `u19_proj1_multiareacom`: 2,219 shanks cell aggregates, without `clusters_good.stlfp.npy`).

### Changed
- **BPR (`*_bpr`) units changed from `A/m²` (`sigma=1/3`) to `V/m` (`sigma=1.0`, axial electric field along the probe)**:
  - `current_source_density(..., n=1, sigma=1.0, scale=True)` divides by within-column intercontact distance `dx` (`40 µm` NP1 / `15 µm` NP2) without multiplying by an assumed tissue conductivity `1/3 S/m`.
  - Relative to `2026_W50` (`sigma=1/3`), `rms_lf_bpr` and `psd_*_bpr` shift by exactly $+20\log_{10}(3) \approx +9.542\text{ dB}$, and `aperiodic_offset_bpr` shifts by $+2\log_{10}(3) \approx +0.954$; all other FOOOF-on-BPR metrics (`aperiodic_exponent_bpr`, `psd_residual_*_bpr`, `decay_fit_*_bpr`) and `*_csd` (`sigma=1/3`, `A/m³`) are unchanged.

### Recommended for Model Training (Drop Raw LFP Corpus)
- **Remove the entire raw LFP feature corpus (`ModelLfFeatures` / `raw_lf`: `rms_lf`, `psd_{delta,theta,alpha,beta,gamma,lfp}`, `aperiodic_{offset,exponent}`, `decay_{fit_error,fit_r_squared,n_peaks}`, `psd_residual_{delta,theta,alpha,beta,gamma,lfp}`) from model training** and replace it with `ModelBprFeatures` (`raw_lf_bpr`) + `ModelCsdFeatures` (`raw_lf_csd`) + AP/waveform features (e.g. `voltage_features_set(["raw_ap", "raw_lf_bpr", "raw_lf_csd", "waveforms"])`).
- Un-differenced LFP features are sensitive to referencing scheme (tip / external / ground / on-shank) and probe-generation differences between NP1 and NP2, whereas BPR (first spatial difference) and CSD (second spatial difference) cancel common-mode offsets.
- Raw LFP (`ModelLfFeatures`) columns are retained in the `2026_W52` parquet tables (`ea_active`: 1,049 NP1 probes; `multi_area_comm`: 2,402 NP2 shanks; same 67-feature schema) **strictly for backwards compatibility** with pre-`2026_W52` pipelines and `ModelDenoisedFeatures` — they are deprecated for training new models.
- `clusters_good.stlfp.npy` is optional in `ephysatlas.data.read_cells_features()` and omitted in `2026_W52` cell aggregates (both NP1 and NP2).

## [2026_W50]

### Changed
- Aligned channel features (`ea_active`, 1,049 insertions) and cell aggregates (`ibl_neuropixel_brainwide_01`, 1,041 insertions with units) to one consistent insertion set (dropping the 50 units-only NP2.4 insertions).
- Patched 8 insertions (3,072 channels) to match `SpikeSortingLoader.load_channels()` on internal Alyx, and placed every unit on its peak channel's `(x, y, z, atlas_id, acronym)`.
- Versioned `df_probe_details.pqt` inside `cells_aggregates/{label}/`.

## [2025_W51] (to be updated with actual week number)

### Added
- Two multi-channel waveform features (#123): `spatial_spread_um`, the amplitude-weighted mean distance of a waveform's neighbour channels from its peak channel, and `slowness_s_per_m`, the signed slowness (inverse apparent velocity, s/m -- reported as slowness rather than velocity since velocity blows up whenever the underlying fit's slope is near zero) of the waveform's propagation along the probe axis, from a weighted linear fit of per-channel cross-correlation pick time vs distance from the peak channel. Both nullable: NaN wherever too few neighbour channels have a usable pick.
- Per-channel standard deviations of the two features above (#127): `spatial_spread_um_std` and `slowness_s_per_m_std`, the spread of the per-spike values across the spikes detected on a channel, alongside the existing means. A large `slowness_s_per_m_std` next to a near-zero `slowness_s_per_m`, for instance, marks a channel whose mean is averaging over opposite-signed fits rather than one with genuinely simultaneous arrival. Sample standard deviation (ddof=1), computed over the spikes that have a usable value; nullable like the means, and NaN wherever fewer than two spikes on the channel qualify.

### Modified
- `*_csd_diff1` features renamed to `*_bpr` (bipolar referencing, first spatial difference of the LFP, A/m**2)
- CSD and BPR features: Cadzow denoising with the ibl-neuropixel 1.14 LFP defaults (Gavish-Donoho shrinkage, full grid for NP1), removing the seams at the spatial window boundaries
- Modified aggregation pipeline to replace NaN values with median after outlier treatment in `denoise_raw_features_data`

### Fixed
- Fixed spectral parameterization feature computation to handle edge cases where PSD sum is zero by returning NaN values for aperiodic and residual features

## [2025_W43]
  - Added bad alpha filtering in aggregation pipeline to improve data quality

## [2025_W39]

### Added
 - Added spectral parameterization features: New PSD decay analysis using the specparam library
     - Aperiodic component features:
        - aperiodic_offset: Y-intercept of the 1/f component
        - aperiodic_exponent: Slope of the aperiodic component
        - decay_fit_error: RMS error of spectral model fit
        - decay_fit_r_squared: Goodness of fit metric
        - decay_n_peaks: Number of detected periodic peaks
     - Residual power features: Residual power in various frequency bands after removing aperiodic component in the log space.
        - psd_residual_delta, psd_residual_theta, psd_residual_alpha, psd_residual_beta, psd_residual_gamma, psd_residual_lfp


## [2025_W28]

### Modified
- denoised dataframe applies denoising in log space for `rms_ap` (dB), `rms_lf` (dB) and `spike_count` (log2), and returns those features transformed accordingly.
- channels `x_target`, `y_target` and `z_target` have a pitch correction of 5 degrees applied to account for the difference between Allen reference and in-vivo head position.

### Added
- features list:
  - contain the `channel_labels` field with the ibl-neuropixel bad channel flag. 

## [2024_W50]

### Added
- features list:
    - alpha_mean
    - alpha_std
    - cor_ratio
    - depolarisation_slope
    - peak_time_secs
    - peak_val
    - polarity
    - psd_alpha
    - psd_alpha_csd
    - psd_beta
    - psd_beta_csd
    - psd_delta
    - psd_delta_csd
    - psd_gamma
    - psd_gamma_csd
    - psd_lfp
    - psd_lfp_csd
    - psd_theta
    - psd_theta_csd
    - recovery_slope
    - recovery_time_secs
    - repolarisation_slope
    - rms_ap
    - rms_lf
    - rms_lf_csd
    - spike_count
    - tip_time_secs
    - tip_val
    - trough_time_secs
    - trough_val
- channels list:
    - acronym
    - atlas_id
    - atlas_id_target
    - axial_um
    - lateral_um
    - x
    - x_target
    - y
    - y_target
    - z
    - z_target
