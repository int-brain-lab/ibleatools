# Features Changelog

The features are released when necessary with the following tag: yyyy_Www
2024_W50 means it has been released on the week 50 of 2024.

This file documents the changes to the features for supported feature versions.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [2026_W52]

### Added
- **Zero-phase NP1/NP2 analog filter harmonisation (`ibldsp.harmonise`)**:
  - Channel features: applied to both raw AP (`300 Hz` HPF + `0.5 Hz` DC HPF) and raw LF (`500 Hz` LPF + `0.5 Hz` DC HPF) before destriping, turning causal first-order front-end RC filters into matched zero-phase second-order responses $|H_t|^2$ across NP1 and NP2 (using nominal specification corners `300 / 500 / 0.5 Hz`).
  - Unit / cell aggregates (`cells_aggregates/2026_W52/`): AP `300 Hz` harmonisation applied after extraction to the stored 128-sample average waveforms (zero-padded `n_pad=256`, no taper), for NP1 (`ibl_neuropixel_brainwide_01`) and NP2 (`u19_proj1_multiareacom`, private bucket only):
    - Both waveform arrays are harmonised: the single-channel `clusters.waveforms_peak.npy` (all units) and the multi-channel `waveforms.voltage.npy` (every neighbourhood channel, indexed by `waveforms.table.pqt`). The unharmonised NP1 arrays are those of `2026_W50`.
    - Shape features recomputed on the harmonised waveforms, with the unharmonised values kept as `raw__*`: `spike_width_secs`, `predepolarisation_width_secs`, `spike_amplitude`, `peak_to_trough_ratio_log`, `tip_val`, `depolarisation_slope`, `repolarisation_slope`, `recovery_slope`, `invert_sign_peak`, and `spatial_spread` (NP2 only; the NP1 tables have no such column).
    - Also recomputed on the harmonised waveforms, without a `raw__*` copy (the unharmonised NP1 values are in `2026_W50`): `peak_to_trough_ratio`, `peak_to_trough_duration`, `half_peak_post_time_idx`, `half_peak_pre_time_idx`, `half_peak_post_val`, `half_peak_pre_val`, `half_peak_duration`, `recovery_val`. **The NP1 `clusters.table.pqt` and `clusters_good.table.pqt` were re-issued on 2026-12-28 for these 8 columns**, which held the unharmonised values in the files of 2026-12-27; copies downloaded before that need `overwrite=True`.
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

### Files
SHA-1 of the files on S3 on 2026-12-28, relative to `s3://ibl-brain-wide-map-public/aggregates/atlas/` (check with `shasum <file>`). The same files are in `s3://ibl-brain-wide-map-private/aggregates/atlas/`; folders marked *private* are only there.

`features/ea_active/2026_W52/agg_full/`

| File | Size | SHA-1 | Description |
|---|---|---|---|
| `channels.pqt` | 9.9 MB | `3a5592acdefa09bd280a2af27395ad10cb483b44` | Channel positions, regions and probe information. |
| `raw_ephys_features_denoised.pqt` | 213.2 MB | `b5fd7d962e71f92f9c86384e8425d39bd7fdc35f` | Channel features after outlier treatment and denoising along the probe. |

`features/multi_area_comm/2026_W52/agg_full/` (*private*)

| File | Size | SHA-1 | Description |
|---|---|---|---|
| `channels.pqt` | 4.1 MB | `121ab67654e1e47a37595636f95e8b0f75e455d2` | Channel positions, regions and probe information. |
| `raw_ephys_features_denoised.pqt` | 183.2 MB | `3cbed88e60a07896cebea8c7d03d19890efc67c9` | Channel features after outlier treatment and denoising along the probe. |

`projects/ibl_neuropixel_brainwide_01/cells_aggregates/2026_W52/`

| File | Size | SHA-1 | Description |
|---|---|---|---|
| `acgs_3d.times.npy` | 1.7 kB | `518dde7293809b90c4fc86cda85dd17d14e96a4d` | Time-bin centres of `clusters.acgs_3d.npy` (ms). |
| `acgs_log.times.npy` | 1.2 kB | `8a2cfbb186b5495f6b4371bb0ce5e62815f0830c` | Bin centres of `clusters.acgs_log.npy` (s). |
| `clusters.acgs_3d.npy` | 3.7 GB | `77ab308c801b45c6b6b767b98f8dbf7a51de5328` | Autocorrelogram by firing-rate decile, per unit (units × 10 × 201). |
| `clusters.acgs_log.npy` | 234.6 MB | `b0299b3c41df51f34c59d0a0f3a49aa6bcadef95` | Autocorrelogram on logarithmic bins, per unit (units × 128). |
| `clusters.table.pqt` | 243.1 MB | `0145162ba1772cb390077c78ae80075da8daed08` | All units, one row each: QC metrics, position and region, waveform shape features. |
| `clusters.waveforms_peak.npy` | 234.6 MB | `e99d3e13428ee5b1283247fddae816ff6b39591d` | Average waveform on the peak channel, per unit (units × 128 samples), harmonised. |
| `clusters_good.stpc.npy` | 34.7 MB | `fef0f74e2dd19a6ca45f90200c1dbbb120301a36` | Spike-triggered population coupling, per QC-passing unit (161 lags). |
| `clusters_good.table.pqt` | 36.2 MB | `203949d6e320dbd9585d5d88fabe62c21d5084b9` | Same table restricted to the units passing QC (`bitwise_fail == 0`). |
| `df_probe_details.pqt` | 91.4 kB | `0508dbc7ff5d87fd96f07a426167e233e95e1b8c` | One row per insertion: subject, probe and histology details. |
| `waveforms.table.pqt` | 11.6 MB | `087ad3578fcaa0f992d8519e940dccd40330be1f` | Index of `waveforms.voltage.npy`: `pid`, `cluster_id` and `abs_channel` of each trace. |
| `waveforms.voltage.npy` | 9.2 GB | `de48112ed3044c21b3366a0839891eaf0d25c504` | Average waveforms on every neighbourhood channel (traces × 128 samples), harmonised. |

`projects/u19_proj1_multiareacom/cells_aggregates/2026_W52/` (*private*)

| File | Size | SHA-1 | Description |
|---|---|---|---|
| `acgs_3d.times.npy` | 1.7 kB | `518dde7293809b90c4fc86cda85dd17d14e96a4d` | Time-bin centres of `clusters.acgs_3d.npy` (ms). |
| `acgs_log.times.npy` | 1.2 kB | `8a2cfbb186b5495f6b4371bb0ce5e62815f0830c` | Bin centres of `clusters.acgs_log.npy` (s). |
| `clusters.acgs_3d.npy` | 2.9 GB | `86559db4cbd89c87e53b09030bb1d81d007d135d` | Autocorrelogram by firing-rate decile, per unit (units × 10 × 201). |
| `clusters.acgs_log.npy` | 184.8 MB | `429f6dd6809d9e87bd782f0636015a81cd677391` | Autocorrelogram on logarithmic bins, per unit (units × 128). |
| `clusters.table.pqt` | 266.4 MB | `3c027b809ede38adf54bd806dd4ac18f470a9739` | All units, one row each: QC metrics, position and region, waveform shape features. |
| `clusters.waveforms_peak.npy` | 184.8 MB | `ccd732b4c55f334104791905c41f0ae8793fe3c6` | Average waveform on the peak channel, per unit (units × 128 samples), harmonised. |
| `clusters_good.stpc.npy` | 17.7 MB | `b7490e119a3c594b9d4093503c0b01db6da4e954` | Spike-triggered population coupling, per QC-passing unit (161 lags). |
| `clusters_good.table.pqt` | 25.3 MB | `f75fd8fd5f7de1284db3649c21c3f751951ad6e0` | Same table restricted to the units passing QC (`bitwise_fail == 0`). |
| `df_probe_details.pqt` | 0.1 MB | `e78d0678b9c697385b31c786a45cf67457427f78` | One row per insertion: subject, probe and histology details. |
| `waveforms.table.pqt` | 8.6 MB | `aa669d32418ad0bd71ef4703c6910425f706f1ae` | Index of `waveforms.voltage.npy`: `pid`, `cluster_id` and `abs_channel` of each trace. |
| `waveforms.voltage.npy` | 6.9 GB | `f4311e341a46e350779ba9150add2d667812c524` | Average waveforms on every neighbourhood channel (traces × 128 samples), harmonised. |

## [2026_W50]

### Changed
- Aligned channel features (`ea_active`, 1,049 insertions) and cell aggregates (`ibl_neuropixel_brainwide_01`, 1,041 insertions with units) to one consistent insertion set (dropping the 50 units-only NP2.4 insertions).
- Patched 8 insertions (3,072 channels) to match `SpikeSortingLoader.load_channels()` on internal Alyx, and placed every unit on its peak channel's `(x, y, z, atlas_id, acronym)`.
- Versioned `df_probe_details.pqt` inside `cells_aggregates/{label}/`.

### Files
SHA-1 of the files on S3 on 2026-12-28, relative to `s3://ibl-brain-wide-map-public/aggregates/atlas/` (check with `shasum <file>`). The same files are in `s3://ibl-brain-wide-map-private/aggregates/atlas/`; folders marked *private* are only there.

`encoding_volumes/ea_active/2026_W50/`

| File | Size | SHA-1 | Description |
|---|---|---|---|
| `brainwide_ephys_atlas_50um.npz` | 294.0 MB | `52ecc9455b0ded735070d6adabcb71426a1db45b` | Features predicted by the encoding model over the whole brain (50 µm). |
| `brainwide_ephys_edges_50um.npz` | 6.3 MB | `f85ff812a0ebccd438a408e718e6e828a9768056` | Electrophysiological boundaries of the predicted volume (50 µm). |

`features/ea_active/2026_W50/agg_full/`

| File | Size | SHA-1 | Description |
|---|---|---|---|
| `channels.pqt` | 9.9 MB | `54da7a6b8c6c01f0a262c9c14443de665369f206` | Channel positions, regions and probe information. |
| `df_all_cols_merged.pqt` | 184.7 MB | `9a1f2c539bcddd43931a53ce6388125ecb6b5131` | Denoised features merged with the channel table and region ids. |
| `raw_ephys_features.pqt` | 164.2 MB | `e5ccf7ec8e343224a0298b9d3612cd7a09108932` | Channel features before denoising. |
| `raw_ephys_features_denoised.pqt` | 174.8 MB | `2f9faf33264a22972a8a79ceaf03038fe2ef3177` | Channel features after outlier treatment and denoising along the probe. |
| `release_manifest.json` | 6.1 kB | `17d75c22b7966cc81acc43d71adfeec90d729484` | How the release was derived from `2026_W42`: patched channels, dropped insertions, row counts. |
| `snippets_df.pqt` | 0.3 MB | `1cc40ca7871a8a1875ecb5a62f683c7e0b60a286` | Provenance of each snippet that went into the features (software version, start time, duration). |

`projects/ibl_neuropixel_brainwide_01/cells_aggregates/2026_W50/`

| File | Size | SHA-1 | Description |
|---|---|---|---|
| `acgs_3d.times.npy` | 1.7 kB | `518dde7293809b90c4fc86cda85dd17d14e96a4d` | Time-bin centres of `clusters.acgs_3d.npy` (ms). |
| `acgs_log.times.npy` | 1.2 kB | `8a2cfbb186b5495f6b4371bb0ce5e62815f0830c` | Bin centres of `clusters.acgs_log.npy` (s). |
| `clusters.acgs_3d.npy` | 3.7 GB | `77ab308c801b45c6b6b767b98f8dbf7a51de5328` | Autocorrelogram by firing-rate decile, per unit (units × 10 × 201). |
| `clusters.acgs_log.npy` | 234.6 MB | `b0299b3c41df51f34c59d0a0f3a49aa6bcadef95` | Autocorrelogram on logarithmic bins, per unit (units × 128). |
| `clusters.table.pqt` | 236.2 MB | `0d727425ae4f49073a2e735893b63b901e218825` | All units, one row each: QC metrics, position and region, waveform shape features. |
| `clusters.waveforms_peak.npy` | 234.6 MB | `b3c373d0c18107a718738f1481166db45416816e` | Average waveform on the peak channel, per unit (units × 128 samples), not harmonised. |
| `clusters_good.stlfp.npy` | 54.0 MB | `17cfe06de79a832621187466eeff21c40a659567` | Spike-triggered LFP, per QC-passing unit (250 lags). |
| `clusters_good.stpc.npy` | 215.8 MB | `a6d886d5c1dbafc5ee07e519852e0b8a0e303eb1` | Spike-triggered population coupling, per QC-passing unit (1000 lags). |
| `clusters_good.table.pqt` | 35.0 MB | `8aa25264f7b9bee3aa893bb66a9b998df2b12ee6` | Same table restricted to the units passing QC (`bitwise_fail == 0`). |
| `df_probe_details.pqt` | 91.4 kB | `0508dbc7ff5d87fd96f07a426167e233e95e1b8c` | One row per insertion: subject, probe and histology details. |
| `waveforms.table.pqt` | 11.6 MB | `087ad3578fcaa0f992d8519e940dccd40330be1f` | Index of `waveforms.voltage.npy`: `pid`, `cluster_id` and `abs_channel` of each trace. |
| `waveforms.voltage.npy` | 9.2 GB | `680125e9eb94b2fa83616f96f6f6019bd8d641b1` | Average waveforms on every neighbourhood channel (traces × 128 samples), not harmonised. |

Not versioned with a release:

| File | Size | SHA-1 | Description |
|---|---|---|---|
| `projects/ibl_neuropixel_brainwide_01/histology_picks.json` | 0.9 MB | `d7450fe698c0c2b9489578a61f1277aa3a806d8e` | Traced probe tracks, one list of picks per insertion (µm). |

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
