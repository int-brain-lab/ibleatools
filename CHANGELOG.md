# Changelog

This file documents the changes to the features for supported feature versions.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `alignment.ephys_only`: an ephys-only feature set without spike detection, `EphysOnlyLocalizer(feature_set="lf_ap_no_detection")`, which leaves out `alpha_mean`, `alpha_std` and `spike_count` (27 LF and AP features), for recordings whose features come from the raw LF and AP bands alone, as in real-time acquisition. Each feature set has its own fit (`default_fit_dir(model_commit, feature_set)`: `<model_commit>_lf_ap_no_detection`); the default `lf_ap` set and its fit are unchanged. `scripts/run_alignment_heldout.py --ephys-only-features`. On the 196 test insertions of 2026_W45: median channel distance 536 µm, Cosmos 0.74, Beryl 0.35, against 504 µm, 0.75 and 0.37 with the 30 features and 754 µm, 0.57 and 0.21 for the planned trajectory (T = 40 for both feature sets)
- `ephysatlas.realtime`: real-time probe localization during acquisition. `features` computes the snippet features exactly as the release does (`reference_features`, `aggregate_snippets`), `plan` writes and reads the planned trajectory as an `ephysatlas-plan/1` JSON (`plan_from_release`, `plan_from_alyx`, `plan_from_trajectory`), `bundle.export_localizer_bundle` exports a fitted localizer as plain arrays for the C++ port in the Open Ephys Probe Viewer plugin (with a self-test), `sources` reads 5 s snippets from SpikeGLX files or a running SpikeGLX (`SpikeGLXSource`, through the SpikeGLX SDK), `online.OnlinePipeline` localizes after every snippet with a pool of feature workers, and `viewer.LocalizationViewer` shows the features, regions and tilted coronal and sagittal slices live. Scripts: `export_localizer_bundle.py`, `realtime_viewer.py`, `realtime_replay.py`, `realtime_evaluate.py`, `realtime_prepare_recordings.py`, `realtime_select_pids.py`, `realtime_plan_robustness.py`, `realtime_cpp_replay.py` and `realtime_compare_engines.py` (the plugin's C++ engine scored as the Python one)
- `ephysatlas.realtime`: localization without a planned trajectory and Pinpoint plans, as in the Open Ephys plugin. `whole_brain.localize_without_plan` scores ~230,000 straight trajectories over the whole brain (every other lattice node, 10-30° from vertical in 5 steps, every 30° of azimuth), anneals the five best that are at least 1 mm apart (mean bin distance) under the plan prior without its centre and direction terms (`NoPlanPrior`) and keeps the best (about 9 s); `OnlinePipeline(planned_xyz=None)` uses it at every update and `realtime_viewer.py --sglx` without `--plan` (or `--no-plan`) shows it, with the candidates of each update on the console. `plan.plan_from_pinpoint` reads one probe of a Pinpoint v5 experiment file (allen_mouse, or qiu2018_mouse scaled to the CCF as iblatlas' MRITorontoAtlas), as the plugin does (within 0.01 µm), and `load_plan` and `realtime_viewer.py --plan ... --plan-probe NAME` take such files. On the first 20 test insertions of 2026_W45: median channel distance 658 µm without a plan, against 485 µm from the plan and 907 µm for the plan itself. `docs/how-to/localize-probe-spikeglx.qmd`: installing and running the SpikeGLX localizer
- `ephysatlas.realtime.whole_brain`: a direction prior for the search without a plan. `DirectionPrior` is the plan prior's direction term (the Student-t of the angle, fitted `nu` and `s`) as a mixture over the true axes of the model's training insertions (`training_axes`, cached as `train_axes.npz` in the localizer's fit directory); it is added to every scanned trajectory and, through `NoPlanPrior(..., direction)`, to the refinement, and the search covers 2-35° from vertical in 7 steps (~320,000 trajectories). `WholeBrainConfig.direction_weight` (default 1), `min_angle_deg`, `max_angle_deg` (2, 35; `None` = the localizer's 10-30°) and `n_thetas` (7); `direction_weight=0, min_angle_deg=10, max_angle_deg=30, n_thetas=5` is the previous search. Without cached axes and without the feature release the search runs without the prior and warns. The weight and range were chosen on the validation insertions of a channel model retrained without the 34 test mice of LFPformer (Dey et al., NeurIPS 2026): on their 119 test probes the mean channel distance went from 1,083 to 963 µm and the median angle to the true axis from 20° to 8°. The Open Ephys plugin's search does not have the prior yet
- `ephysatlas.realtime.probe.ProbeLayout`: the real-time localizer runs on other probes than a standard Neuropixels 1.0 (Neuropixels 2.0 single- and four-shank, quad base, other banks or channel maps), one shank at a time (`realtime_viewer.py --shank`, default the shank with the most channels), from SpikeGLX's site map (`getGeomMap`) or a `.meta`. The shank's channel features are resampled by height onto the localizer's 10 µm rows over the span they record, the annealer's probe length is scaled to that span, a probe without an LF band gets it from its wideband signal (1 kHz low-pass, decimated to 2.5 kHz, `lf_from_wideband`) and the destriping uses the probe's ADC order. `FileReplaySource` and `SpikeGLXSource` read only the shank's channels and need no LF band; plans are read as the line of the shank (`ProbeLayout.plan_rows`), `plan_from_pinpoint` reads Neuropixels 2.0 probes (one position per contact row of the shank, `heights_um`, kept by `save_plan`) and saved runs hold the position of every recorded channel (`recorded_channel_xyz`). A standard Neuropixels 1.0 is processed exactly as before (bit-identical). Accuracy on other probes has not been measured
- `ephysatlas.realtime.quality`: the feature fit of an estimate (per depth bin, `|W (x_b - mu_r) - W G(p_b)|^2 / F`, its median at the estimate and at the plan) and the calibrated confidence of each channel's Cosmos / Beryl region (agreement of 128 positions around it, logistic calibration) with the expected accuracy, the same measures as the Open Ephys Probe Localizer; `Calibration` reads `channel_confidence.json` from the localizer's fit directory, else the plugin's built-in 2026_W45 calibration. `scripts/realtime_calibrate_confidence.py` fits it on a held-out run
- `ephysatlas.realtime.export.save_update`: every update saved as the plugin saves it (`channels.csv`, `localization.json`, `updates.csv`, format `probe-localizer/1`) in `<folder>/Probe Localizer/<date>_<time>_<probe>_<stream>/`; `realtime_viewer.py` writes it in SpikeGLX's data folder live (`--session-root` overrides it) and shows the fit and expected accuracy. `SpikeGLXSource.data_dir`, `run_name`, `serial_number`
- `ephysatlas.realtime.online.keep_best`: the pipeline keeps the current estimate unless the new search scores better than it re-scored on the new features (`OnlineConfig.keep_best`, default on), as the plugin does; `Update.quality`, and `updates.csv` gains `kept_incumbent`, `feature_fit`, `plan_feature_fit` and the expected accuracies
- `bundle.export_localizer_bundle` writes the atlas midline (`midline_x_um`), the whole-brain search's settings with the training axes of its direction prior (`whole_brain`, `train_axes.npy`), the confidence calibration when the fit has one (`channel_confidence`) and the self-test's feature fit and region agreement (`result_bin_fit`, `result_region_agreement`), all read by the plugin

### Fixed
- `alignment.ephys_only`: all-zero placeholder channels of a plan (and of the histology positions in the fit) are dropped before the positions are folded onto the left hemisphere (`mirror_left_valid`): folding about the midline moved (0, 0, 0) to x = -88 µm, where it passed for a channel and pulled the planned seed (`planned_seed`), the plan prior's reference (`PlanPrior.reference`) and the fit's bin means toward bregma. No plan or histology of the 2026_W50 release has placeholder channels, so the released fits and results do not change
- `ephysatlas.realtime`: positions fold onto the left hemisphere about the atlas midline (`hemispheres.MIDLINE_X`) in the whole-brain search, as in `alignment.ephys_only`; the bundle's region label volumes, the viewer's region colours and `realtime_select_pids.py` convert the Allen ids that `geometry.region_ids` now returns to rows of the region table; `export_localizer_bundle.py` reads `ChannelModel.data_vintage`
- `whole_brain.localize_without_plan`: without the training axes (no cached `train_axes.npz` and no feature release) the search runs as tuned without the direction prior (10-30°, 5 angles; `NO_DIRECTION_PRIOR`, `effective_config`) instead of the prior's wider range without the prior

## [1.1.1] - 2026-12-12

### Added
- `CITATION.cff`, for the Zenodo archive of each release

### Changed
- Requires `iblatlas>=1.3.2`
- The region decoders `1.0.0`, the versions `models.DECODER_VERSIONS` defaults to, are published, trained on `2026_W50`. The documentation and examples use them and the `2026_W50` release (#198)

## [1.1.0] - 2026-12-11

### Changed
- **Breaking.** `df_probe_details.pqt` is versioned with the cells aggregates: `download_probe_details` and `read_probe_details` take `label` and read `projects/{project}/cells_aggregates/{label}/df_probe_details.pqt`, on S3 and locally. The unversioned `projects/{project}/df_probe_details.pqt` was moved to `cells_aggregates/2026_W42/`. `download_project_data` passes its `label` to both, and `qc.data.insertion_mice` takes `label` (#195)
- The defaults move to the `2026_W50` release, whose units sit on their channels and whose insertions are the same for features and units (1,049): `FEATURES_LABEL`, `CELLS_AGGREGATES_LABEL` and `VOLUMES_LABEL` are `2026_W50`, and the published models default to `1.0.0`, trained on it (`models.DECODER_VERSIONS`, `alignment.models`, `unit_level_encoder.config`) (#195)

## [1.0.1] - 2026-12-10

### Added
- `LICENSE` file (MIT, as declared in `pyproject.toml`)
- The README lists the four published models, including `ea-encoder-unit` and `ea-decoder-channel-transformer`

### Fixed
- `features.denoise_shank` returned NaN when more than half of the grid was 0 (TV weight 0); it now skips the denoising in that case (#193)

## [1.0.0] - 2026-12-02

### Added
- `ephysatlas.data.get_s3()`: the bucket the atlas aggregates are read from, the public IBL bucket, read anonymously (#188, #191)
- `ephysatlas.data.download_histology_picks`: the traced probe tracks of a project's insertions (Alyx `xyz_picks`), `projects/{project}/histology_picks.json` (#188)
- `df_probe_details.pqt` has a `subject` column (the mouse), in `ModelProbeDetails` (#188)
- `FEATURES_LABEL` (`2026_W42`) and `VOLUMES_LABEL` (`2026_W46`), the published releases, as the defaults of `download_tables` and of the volume downloads (#188)

### Changed
- **Breaking.** Every download function reads the public S3 bucket without an account and no longer takes `one` (`download_tables`, `download_probe_details`, `download_cells_features`, `download_project_data`, `download_lfp_features`, `download_encoding_volume`, `download_edges_volume`, `list_available_projects`, `list_available_labels`, `get_latest_label`); the private bucket is no longer read. No function creates a `ONE` instance any more (`_project_s3`, `alignment.load_probe`, `spatial_encoder.utils.LoadInsertionData`) (#188, #191)
- `alignment.data.HistologyTraces` reads the published tracks; Alyx is queried only for insertions that are not published, and only with a `one`. `build_probe_confidence_datasets` and the histology bank take `one=None` (#188)
- `unit_level_encoder.prepare_data.prepare_latest_cells_encoder_data` drops `one_base_url` (and the CLI `--one-base-url`) (#188, #191)
- `download_lfp_features` / `read_lfp_features` use the lfpack v05 archives (`lf_compressed_v05_*_all.h5`, 1,099 insertions) (#188)
- `download_tables` defaults to `2026_W42` (was `2024_W50`) (#188)
- `qc.data.insertion_mice` reads the mice from the probe details' `subject` column instead of Alyx; it takes `project` and `data_dir` instead of `cache` and `chunk` (#188, #191)

### Fixed
- `EphysTransformer` and `EphysDenoiser` work with scikit-learn 1.9 (`fit_transform` crashed); the `scikit-learn<1.9` pin is removed (#190)

## [0.17.1] - 2026-11-27

### Fixed
- Channel-model prediction with neighbour draws (the release default) is about as fast as in 0.15.0 again: 0.16.0 recomputed the distance of every channel in the radius and sorted all of them for each query, which made prediction about twice as slow. The predictions are unchanged. `ChannelNN.query_radius` takes `return_distance=True` to return the distances of its hits (#186)

## [0.17.0] - 2026-11-24

### Added
- The snippet extractor supports Neuropixels NHP long (NP1030, NP1 family: recorded LF required) and quad-base (NP2020/NP2021, NP2 family: LF derived from AP) probes, split per shank or unsplit. `neuropixel_version` stores the probe family (1 or 2), as listed in `ephysatlas.snippet_extractor.NEUROPIXEL_FAMILY` (#179)
- A missing LF file of an NP1-family probe stops extraction with a message explaining why LF can't be derived from its high-pass filtered AP (#179)
- `ibleatools-snippets --alignment prev_alignments.json --channel-index channels.rawInd.npy` computes the channels missing from `channel_locations.json` (e.g. dropped by Kilosort 2) from the alignment, as the alignment GUI does. `examples/snippet_extraction_petersen.py` shows it on a Petersen lab session (#184)

### Changed
- The snippet extractor's check that the `channel_locations.json` entries belong to the right channels allows only a lateral mirror and a shift per shank, instead of any affine map, which accepted entries off by one channel on NP2 shanks or in reverse order (#184)

### Fixed
- `psd_alpha` and `psd_alpha_csd` were set to NaN on every channel by the outlier treatment (#180)

## [0.16.0] - 2026-11-20

### Changed
- **Breaking.** Every published model is tagged by its version (`X.Y.Z`) and its manifest says what is what: `model_version` (the Hub tag) and `data_vintage` (the `YYYY_Www` feature release it was trained on) replace `vintage`, which held the data release for three models and the release tag for the unit model. `meta_from_manifest` returns `MODEL_VERSION` and `DATA_VINTAGE`, and `ChannelModel.vintage` is now `ChannelModel.data_vintage`, read from the manifest with no fallback. `ephysatlas.models.DECODER_VINTAGES` is now `DECODER_VERSIONS`, `0.0.1` for both region decoders
- **Breaking.** `unit_level_encoder.Config.vintage`, which was used as the Hub revision of the channel model, is now `Config.channel_model_revision` (default `0.0.1`); `prepare_latest_cells_encoder_data` takes `channel_model_revision` (CLI `--channel-model-revision`) and records it in the prepared-data manifest instead of `context_vintage`, so data prepared before is prepared again once

### Fixed
- `SpatialEncoder` with `neighbour_draws`: the candidates are ordered by distance, then bank index, before the random draws. Channels sit on a grid, so many candidates are equally far from a query, and the neighbour search listed them in an order that differs between machines; the draws therefore picked different neighbours on different machines, and `ea-encoder-channel` `0.0.1` failed its `selftest` everywhere but on the machine that packaged it

## [0.15.0] - 2026-11-16

### Added
- Snippet files store `format_version` (`ephysatlas.snippet_extractor.FORMAT_VERSION`, now 1) on each recording: an integer that increases when the layout of a recording group changes in a way a reader has to handle. Recordings written by 0.14.0 have no such attribute and use layout 1

### Changed
- **Breaking.** `download_encoding_volume` and `download_edges_volume` default to `label="2026_W46"` (previously `2026_W42`), the volume predicted by `ea-encoder-channel` `0.0.1` on the same 50 um grid. Pass `label="2026_W42"` for the previous volume

### Fixed
- Schema metadata and docs for the spectral-parameterisation features had the wrong units (all given as dB rel. V²/Hz): `aperiodic_exponent` is the dimensionless exponent *n* of P ∝ 1/fⁿ, `aperiodic_offset` and `decay_fit_error` are in log₁₀(V²/Hz) (the error is a mean absolute error, not RMS), and `psd_residual_*` are in dB relative to the aperiodic fit. Values are unchanged

## [0.14.0] - 2026-11-16

### Added
- `ephysatlas.snippet_extractor.extract_snippets` and `ibleatools-snippets`: pack raw SpikeGLX AP and recorded NP1/3A LF or converter-derived NP2 LF snippets, gains, geometry and original metadata into losslessly compressed HDF5 files. NP2 LF is made with `ibl-neuropixel`'s `NP2Converter.extract_lfp` from the AP samples around each snippet, and its filter coefficients are stored with it. Each recording has a name under `recordings/<name>`; later calls add recordings without replacing existing ones. Supports NP1.0, 3A and NP2.x, explicit or automatic snippet times, and temporary-file cleanup on extraction failure. `--channel-locations` and `--xyz-picks` convert the IBL alignment GUI's output `channel_locations.json` and the traced probe track `xyz_picks.json` (in the format the GUI reads) into the `Histology` contract (a Pydantic model with units and descriptions: channel positions in metres, Allen region ids and acronyms, the traced track). Entries are matched to channels by channel index, and their probe positions (`lateral`, `axial`) must map onto the recording's geometry by one affine transform per shank. `--histology-raw` stores small original histology files and `--trajectory` stores a planned insertion. See `docs/how-to/extract-snippets.qmd` and `examples/snippet_extraction_example.py`.
- `SnippetFileFeatureCalculator` and `list_recordings` in `ephysatlas.feature_calculators`: select a recording and shank, load stored AP/LF snippets in volts, and compute aggregated/denoised features over the stored windows. Stored anatomical coordinates and regions are exposed by `load_channel_metadata()`. Planned trajectories supply target coordinates.

## [0.13.0] - 2026-11-10

### Added
- `ephysatlas.qc`: automatic quality control of the insertions of a feature release, per insertion and per component (`alignment`, `lf`, `ap`, `waveform`; each `good`, `review` or `bad`). Only the data decide: no model, no auto-alignment and no manual label enters a decision. A probe's channels are reduced to 100 µm depth bins and compared with what the other insertions record in the same brain regions (`qc.regions.RegionReference`: the finest parcellation with at least eight other insertions, Allen, Beryl or Cosmos, the probe itself always left out), in MADs of each feature in each region. The tests (`qc.levels.TESTS`, `TRACK_TEST`, `FIXED_TESTS`) come in three groups: unusual for its regions (for the LF band, the AP band and the waveforms, the `level` of the band and its `shape` along the probe); more typical elsewhere (one measure of fit for all, how well the recording follows the profile expected along the probe, `qc.measures.fit`: `depth` and `sideways`, the scans of `qc.measures`, up to 2 mm along the probe and 1 mm sideways; `track`, the rank of its own track among the tracks of the other insertions, `qc.measures.TrackProfiles`; and `swap`, both probes of a mouse fitting better on each other's track); and a fifth of the channels dead or noisy. `qc.levels` turns the tests into MAD z-scores, calibrated on all insertions without any label or split, and five nested levels: L1 to L5, a band test beyond 7, 6, 5, 4.5 or 4, `depth` or `sideways` beyond 5, 4, 3.5, 3 or 2.5, `track` beyond 0.9, 0.8, 0.65, 0.55 or 0.45, or a failed `swap` or `channels` test; for 2026_W42, 44, 65, 93, 130 and 176 of the 1,049 insertions are bad. `qc.pipeline` runs the cached stages, including problems planted in a random sample of 150 insertions of the release (`fake_sources`), to compare what each level marks with and without a problem (`qc.levels.detection`), and `qc.cases` draws example insertions (`render_examples`). `scripts/build_pid_qc_filter.py` runs everything (`--stages`, `--level`, `--write-fixture`); it and the `ephysatlas.qc` functions that write one level default to L3, the level of the fixture
- `ephysatlas.fixtures.pid_qc_filter`: the QC labels of the 1,049 insertions of 2026_W42 at level L3 (bad when a band test is beyond 5, `depth` or `sideways` beyond 3.5, `track` beyond 0.65, or `swap` or `channels` fails): 93 bad (50 alignment, 22 LF only, 21 AP and/or waveform, 0 several bands) and 37 to review (bad at L4 only), with `excluded_pids(components, include_review)` and `qc_labels(pid)`
- `spatial_encoder.utils.LoadInsertionData`, `alignment.ChannelDataset.load` and `unit_level_encoder.prepare_data.prepare_latest_cells_encoder_data` take `exclude_pids`, the insertions to leave out, and `alignment.runner.RunSettings` passes it on. An empty list keeps every insertion
- Documentation: *How to leave out the insertions the QC flags* (`docs/how-to/exclude-flagged-insertions.qmd`) and an API section for `ephysatlas.qc`
- `alignment.runner.RunSettings.unit_prepared_data_dir` and `scripts/run_alignment_heldout.py --unit-prepared-data`: the prepared unit data of the unit-level model used for the unit evidence (default: its `Config.prepared_data_dir`); `--channel-revision` for the channel-level model's Hub tag
- `SpatialEncoder.predict` and `predict_xyz` take `trilinear_context` (interpolate the 200 µm context between voxels, leaving empty voxels out, `ContextAtlasManager.sample_context_trilinear_m`) and `neighbour_draws` (average random neighbour sets as the model was trained on, reproducibly, instead of the nearest ones). By default both are what the release says (`SpatialEncoder.prediction_options`, `config.prediction` of the manifest): `2026_W45` predicts this way, with 4 draws, and earlier releases predict as they were published. `ChannelModel` takes the same arguments

### Fixed
- Hemisphere mirroring is about the atlas midline, the plane of symmetry of the Allen CCF 44 µm left of bregma (`BrainAtlas.midline_x` of iblatlas 1.3.1, iblatlas#41), instead of about bregma (x = 0), which moved every right-hemisphere position by 88 µm (about 6% of the units changed Cosmos region). One implementation, `ephysatlas.hemispheres` (`MIDLINE_X`, `mirror_xyz_to_hemisphere`, `mirror_xyz_to_left`), replaces the copies in `spatial_encoder.utils`, `unit_level_encoder.data` and `prepare_data`, and `alignment.ephys_only.mirror_left` (which takes a `unit`, 1e6 for µm). The ephys-only localization folds its trajectory centre about the midline too (`alignment.ephys_only.left_x_um`), so a right-hemisphere probe starts from the mirror image of its planned trajectory, not one 88 µm off. The empty grid voxels of the channel-model training take the context of their mirrored position (the nearest voxel), like recorded channels, instead of a mirror in index space about the centre of the 200 µm grid, one voxel off the midline; `ContextAtlasManager.sample_context_numpy_i`, `mirror_x_indices_to_left` and `compute_grid_strides_200um` are removed. Models trained before this fix predict a right-hemisphere position as a position 88 µm away; they are superseded by the `0.0.1` releases
- The confidence model's training samples leave empty contexts (outside the context volumes, e.g. above the brain) at zero, as the channel model was trained and as `SpatialEncoder` predicts, instead of standardising them to `-mean / std` (`spatial_encoder.utils._sample_ctx_for_probe_xyz_std`)

### Changed
- IBL's own functions instead of re-implementations: region lookups through `BrainAtlas.get_labels` and `BrainRegions.get` / `id2acronym` (`spatial_encoder.utils.region_ids_from_xyz` and `alignment.geometry.region_ids` now return Allen ids, not row indices of the regions table; `xyz_to_region_ids` is removed), the probe axis of the QC through `iblatlas.atlas.Trajectory.fit`, the derived waveform features of the units through `ibldsp.waveforms.waveform_shape_features`, and the blank atlas slice of the alignment figures through `BrainAtlas.plot_cslice` / `plot_sslice` (0.01 s instead of 4 s and 1 GB; the faint tint of the brain interior is gone)
- `alignment.unit_cost.unit_cost_matrix` computes the likelihood of each unit at each trace sample once instead of once per channel row (about 15 times faster; identical costs), and `spatial_encoder.utils.NeighborCollate` filters a query's own probe out of its neighbour candidates without a Python loop (identical neighbours and random draws)
- The histology trace is the IBL histology track, `alignment.geometry.histology_track` (`ibllib.pipes.ephys_alignment.EphysAlignment.xyz_samples`, the track of the alignment GUI: lines fitted to the first and last quarter of the picks extend it to the top of the atlas and 200 µm below the brain, sampled every 10 µm; picks given bottom first are reversed, as the GUI fits the top line to the first points), for `alignment.HistologyTraces.trace`, both traces of the alignment runner and the traces of the confidence model's training (`spatial_encoder.utils._histology_trace_around_channels`: the channel positions, extended along the track every channel row, from the cached picks instead of one Alyx query per insertion). It replaces `alignment.geometry.resample_curve`, `order_top_to_bottom` and `extend_trace_to_brain`, which extended the picks linearly to the brain surface, and `ProbeConfidenceTrainConfig.extra_trace_channels_each_side`
- `spatial_encoder.utils.ContextAtlasManager` looks voxels up on iblatlas's 200 µm AGEA grid (`agea.load_atlas().bc`, the grid of the context volumes) instead of dividing the indices of a 25 µm `AllenAtlas` by 8, so it no longer loads the Allen volumes; `ContextAtlasManager.voxel_indices` gives the voxel of each (mirrored) position. `downsample_keys_from_xyz` and the unused voxel keys of `NeighborCollate` are removed
- The data loaders leave out the insertions the automatic QC marks bad by default (`pid_qc_filter.excluded_pids()`; for the unit loader, those bad for their alignment, AP band or waveforms), instead of the hand-curated `ephysatlas.fixtures.misaligned_pids`, which is kept for reference
- The models are tagged on the Hub by version (`0.0.1`, `0.1.0`, ...), the feature and data releases keeping their `YYYY_Www` vintages; `load_pretrained`'s warning and the docs say so. The alignment code (`alignment.CHANNEL_MODEL_REVISION`, `UNIT_MODEL_REVISION`, `unit_level_encoder.config.UNIT_MODEL_REVISION`) and the docs default to `0.0.1` of `ea-encoder-channel` and `ea-encoder-unit`, retrained with the fixes above and superseding `2026_W45`
- The models are trained without the insertions the QC marks bad; the feature release stays `VINTAGE = "2026_W42"`, and `ChannelModel.vintage` gives the feature release of a loaded model. The offline alignment outputs go to `heldout_<model tag>` and `dataset_<model tag>`
- Alignment scores are medians: the runner's summary (`alignment.runner.summarize`), its log line and the titles of `alignment.plotting.plot_alignment_result` give the channel distance of a probe as the median distance of its channels (`median_distance_um`), summarized by the median over probes, and the ephys-only fit chooses the likelihood temperature by the median over the validation probes of that distance (`alignment.ephys_only_fit.temperature_table`, which now reports medians). For the 2026_W44 fit the chosen temperature is unchanged (T = 40)
- The waveform shape remap of the channel features calls `ibldsp.waveforms.waveform_shape_features`, so the logic lives in one place. The unit encoder accepts cluster tables remapped with `ibldsp.waveforms.remap_waveform_shape_features`. Requires `ibl-neuropixel>=1.15.0`.
- Cells aggregates are versioned: `download_cells_features`, `download_project_data` and `read_cells_features` take a `label` (default `CELLS_AGGREGATES_LABEL = "2026_W42"`) and use `cells_aggregates/{label}/` on S3 and locally. `2026_W42` holds the cluster tables with the remapped waveform shape features and `coupling_delay` / `coupling_strength` (NaN for non-good units); the previous release, `2026_W23`, keeps only its cluster tables.

## [0.12.0] - 2026-10-27

### Added
- Figure functions in `ephysatlas.plots` for the figures of the documentation, which were drawn by code that lived only in the docs: `figure_features_heatmap` (z-scored features of one probe beside its histology, for one table or several on one scale, e.g. before and after denoising), `figure_predictions_along_probe` (histology, predicted region and class probabilities), `figure_voltage_snippets` (voltage images, through `ibldsp.plots.voltageshow`) and `figure_encoder_coronal` (the spatial encoder on a coronal plane), with the building blocks `plot_region_bar` and `plot_features_heatmap`. Every optional part has a `show_*` switch, the functions accept existing axes, and they return their axes by panel name. Example scripts in `examples/plot_*.py`, tests in `tests/test_plots.py`. `docs/figures/make_figures.py` and the Visualise pages now call them (#155)

### Changed
- Documentation moved from Sphinx to a [Quarto](https://quarto.org/) website, organised on the [Diátaxis](https://diataxis.fr/) framework (tutorial / how-to / reference / explanation). Same published URL: https://int-brain-lab.github.io/ibleatools. The API reference is now generated from the docstrings by `quartodoc` into `docs/api/` (git-ignored) instead of being hand-written, so it cannot go stale. `docs/source/**` (RST), `docs/Makefile` and `docs/make.bat` are removed; `.github/workflows/documentation.yaml` now runs `quartodoc build` + `quarto render`; the `docs` dependency group swaps the Sphinx packages for `quartodoc` + `griffe`. See `docs/README.txt` to build locally (#155)
- New documentation covering previously undocumented ground: computing features from non-IBL sources (local SpikeGLX files, NWB/DANDI, SpikeInterface-Zarr) via the `feature_calculators` classes; the aggregate-and-denoise step that produces the `raw_ephys_features_denoised.pqt` the published models consume; loading models from the Hugging Face Hub with `load_pretrained`; and plotting features along the probe, with figures rendered from the feature tables in `tests/fixtures/features/2025_W28/` (#155)
- Documentation brought up to the code and models of 0.11.0: new pages for the LF-only calculators (`LFPackFeatureCalculator`, `NumpyArrayFeatureCalculator`) and for the unit encoder; sections for multi-snippet aggregation (`compute_denoised_features`, `compute_aggregated_features`, `aggregate_snippets`, the table `attrs`, the 5-minute default margins and the short-recording route), the probe transformer, ephys edges (`download_edges_volume` and `ephysatlas.edges`) and the Cadzow parameters of the CSD (`cadzow_lfp_kwargs`, `CsdParams.cadzow_kwargs`); the lfpack v04 tiers ported from the Sphinx pages; `ephysatlas.edges` and `ephysatlas.alignment` in the API reference. Every example pins the `2026_W42` models and data and quotes real runs. Facts updated across the site: Python 3.12, the `*_bpr` columns and the CSD units (A/m³, A/m²), volts and spike rates, median aggregation, the waveform remap, four model families, the trajectory provenance fallback, and the DARTsort scratch default. The single-shank assumption of feature computation is documented, step by step, with a per-shank workaround for the LF families (#155)
- New documentation for reading the results as figures: a tutorial, *Which brain regions is my probe in?* (`docs/tutorials/where-is-my-probe.qmd`), that goes from a Neuropixels recording to a brain region per channel, checked against histology, in seven steps; and a **Visualise** section (`docs/visualise/`) with a gallery of every figure of the site and pages for features along the probe (moved from `how-to/plot-features-along-probe.qmd`), region predictions along the probe, raw and destriped voltage with the bad channels, and feature maps across the brain. The home page opens with a schematic of what ibleatools does, from a Neuropixels recording to per-channel features to brain regions (`docs/figures/overview.png`, drawn by `docs/figures/make_figures.py` from the test fixtures and the Allen atlas). The figures are pre-rendered in `docs/figures/`; `docs/README.txt` says how each one is regenerated (#155)

### Removed
- `config.yaml` and `config_template.yaml`, and the documentation of the config-file CLI workflow (#155)

### Fixed
- Documentation that referenced code which does not exist: `download_cell_features` / `read_cell_features` (renamed to `download_cells_features` / `read_cells_features` in 0.7.0) and `ephysatlas.data.load_raw_data` (never existed). The duplicated `load-cluster-features` page, the repeated `automodule` blocks that emitted every symbol 4-6 times, and the `automodule` pointed at the `AtlasReveal` *class* (which emitted nothing) are all gone. Docs now lead with `load_pretrained` rather than the deprecated `compute_features` / `infer_regions` (#155)
- The `ModelDenoisedFeatures` docstring said `denoise_raw_features_data` applies the waveform-shape remap; `aggregation.apply_waveform_remap` does, after denoising, called by `produce_output_dataframes` and `feature_calculators.aggregate_snippets` (#155)

## [0.11.0] - 2026-10-23

### Added
- `ephysatlas.data.download_edges_volume` downloads the ephys edges volume (`brainwide_ephys_edges_{res_um}um.npz`, published from 2026_W39 onwards) of an encoding volume vintage, with the same `label`, `project`, `res_um` and `overwrite` arguments as `download_encoding_volume`. The file has the encoding volume's layout: `ephys_atlas_vol` of shape `(ML, AP, DV, 1)`, 0 outside the brain mask, with `feature_names = ["ephys_edges"]` (#149)
- Multi-snippet, denoised features for every feature calculator, in `ephysatlas.feature_calculators`. `compute_aggregated_features(calculator, windows, options=None, on_overlap="raise", n_jobs=1)` computes the features of several `SnippetWindow`s of one recording with any `BaseFeatureCalculator` (in parallel with `n_jobs`), then aggregates them as `aggregation.produce_output_dataframes` does: per-channel median, TV denoising and waveform remap. It returns one table indexed by `(pid, channel)`; without `options.output_dir` the snippet files are written to a temporary folder that is removed afterwards (#152)
- `BaseFeatureCalculator.compute_denoised_features(n_snippets=5, duration_ap=5.0, duration_lf=5.0, options=None, n_jobs=1)`: the same in one call, with the snippets spread over the recording by `get_snippet_start_times` (#152)
- `get_snippet_start_times(recording_duration, n_snippets, snippet_duration, margin=300.0, method="stratified", seed=0, on_overlap="raise")`: snippet start times in whole seconds, the first and last `margin` seconds (5 minutes by default) excluded. `"stratified"` draws one seeded start in each of `n_snippets` equal bins, `"linspace"` spaces them evenly. `check_snippet_overlap(windows, on_overlap)` raises (or warns, with `"warn"`) when snippet windows overlap; a window spans the longer of its AP and LF durations (#152)
- `aggregate_snippets(results)`: the aggregation half of `compute_aggregated_features`, for snippets already computed by `compute_snippet`, e.g. to add snippets one at a time (#152)
- The aggregated table records how it was made in its `attrs`, which pandas saves in parquet files: `snippet_windows` (`pid`, `t_start`, `duration_ap` and `duration_lf` of every snippet), `features_version`, and the `ibleatools_distribution_version`, `ibleatools_git_commit_hash` and `ibleatools_git_is_dirty` of the code that computed the snippets (the git keys for editable installs only) (#152)
- `examples/feature_extraction_denoised.py`: denoised features of a SpikeGLX probe in one call, the `attrs`, and choosing the snippets (#152)
- `ephysatlas.models.DECODER_VINTAGES`: the default release (feature vintage) of each published channel-level region decoder, by Hugging Face repo id (`2026_W42` for both `int-brain-lab/ea-decoder-channel-xgboost` and `int-brain-lab/ea-decoder-channel-transformer`), which the alignment GUI loads unless another is chosen (#154)

### Changed
- `ephysatlas.edges.save_edges_volume` is the single edges writer and writes the layout published on S3 (and read by `download_edges_volume`): a single-feature `ephys_atlas_vol` of shape `(ML, AP, DV, 1)`, `feature_names=['ephys_edges']`, 0 outside the mask, plus the computation parameters as extra scalars. It previously wrote `ephys_edges_vol`, which `compute_edges_volume` therefore no longer produces. `aggregate` is `"median"` (default) or `"mean"` (#153)
- **Breaking.** `ephysatlas.data.download_encoding_volume` defaults to `label="2026_W42"` (previously `2026_W12`), the default of `download_edges_volume`, so the two default volumes share the same vintage and 50 um grid. Pass `label="2026_W12"` for the previous 25 um volume (#149)
- `features.__features_version__` is now a week label, `2026_W42` (was `2026.09.20`), in the same format as the model vintages: it matches the 2026_W42 models released in 0.10.0 (#152)
- `features.dart_subtraction_numpy` writes DARTsort's temporary output under `tempfile.gettempdir()/dartsort` (which honours `$TMPDIR`) when no `scratch_dir` is given, instead of trying the SDSC path `/scratch/dartsort/` first and logging a warning on every call where it could not be created. An explicit `scratch_dir` that cannot be created now raises `OSError` instead of silently falling back to the temp dir. The private `_setup_scratch_directory` helper is removed (#154)

### Fixed
- `ephysatlas.data.download_encoding_volume` and `download_edges_volume` raise `FileNotFoundError` when an explicit `res_um` is not on S3, instead of returning `None` (#149)
- `NwbFeatureCalculator` could not open any recording with spikeinterface >= 0.105.0, which no longer exports `NwbRecordingExtractor` from `spikeinterface.extractors`: `NwbSource.to_recording` raised a misleading `ImportError` asking to install the optional dependencies. It now uses `read_nwb_recording`, the public name of the same class (spikeinterface 0.104.9 to 0.105.3) (#152)
- `SpikeGLXFileFeatureCalculator`, `IBLPIDFeatureCalculator` and `LFPackFeatureCalculator` could not be pickled once their readers were opened (an open `.cbin` file handle, or an `h5py` file), so they failed in joblib workers (`n_jobs > 1`). The open readers are now left out when pickling and reopen on first use. `IBLPIDFeatureCalculator` still cannot be pickled because of its ONE client, so it needs `n_jobs=1` (#152)
- `aggregation.denoise_raw_features_data` raised `KeyError: 'channel_labels'` for features without bad-channel labels, e.g. an LF-only source with no stored labels (there is no AP band to detect them from). It now logs a warning and labels every channel good (0), as the feature computation already does (#152)
- `features.lf` ignored `decay_features=False` since #70, which dropped its `if decay_features:` guard when rebasing onto #68: `features.csd` also fitted the PSD decay (specparam) on its 250 Hz CSD and BPR traces. That cost about 2 s per snippet, logged `nperseg=2048 is greater than signal length` and "low r squared" warnings for every channel, and wrote 22 unused `*_csd` / `*_bpr` decay columns (`aperiodic_offset_csd`, ...) to each snippet's `csd_features.pqt`. `LfParams(decay_features=False)` had no effect either. The aggregated features are unchanged: those columns were dropped at aggregation (#154)

## [0.10.0] - 2026-10-21

### Added
- `ephysatlas.edges`: ephys edges, the local gradient of an encoding volume. `load_whitened_pcs` whitens the volume (PCs explaining 95% of the variance, so Euclidean distance is Mahalanobis distance), `edge_strength` returns the NaN-aware Gaussian-smoothed gradient magnitude of each PC, aggregated across PCs by the median (default, robust to a PC that changes alone), the mean, or the root of the sum of squares (`rss`, the Mahalanobis norm in distance per mm) (defaults: sigma 100 um, 100 um border erosion, root kept in the mask), and `compute_edges_volume` writes `brainwide_ephys_edges_{res_um}um.npz` next to the encoding volume it was computed from, with the same `(ML, AP, DV)` layout and `res_um` / `grid_shape` arrays (#135)
- `ephysatlas.features.ModelSpikeSharedFeatures` gains `spatial_spread_um_std` and `slowness_s_per_m_std`, the across-spike standard deviations of the two multi-channel waveform features #125 added, aggregated per channel in `features.spikes` next to their existing means. Both are nullable and use the sample standard deviation (ddof=1) over the spikes with a usable value, so a channel with fewer than two of those reports NaN rather than a misleading `0.0`. Being on the shared base class they reach both schemas: `ModelSpikeFeatures` goes from 16 to 18 columns and `ModelSpikeShapeFeatures` from 14 to 16, and both `remap_waveform_shape_features` and its `_volume` counterpart pass them through unchanged, treating them as all-NaN when absent from pre-#127 data (#127)
- The unit-level interpolation model (`ephysatlas.unit_level_encoder`): waveform + 3D ACG + stPC modality autoencoders concatenated into a 60-D latent (`UnitAutoencoder`), and a hierarchical Gaussian mixture over the standardised latents (`hierarchy.HierarchicalMixture`, `fit_hierarchical_mixture`): `Config.n_types` (30) full-covariance putative cell types, each split by a full-covariance GMM of its training units into at most `Config.max_subtypes` (10) sub-types of at least `Config.min_units_per_subtype` (20) units. Assignment is top-down -- `P(k, j | z) = P(k | z) P(j | k, z)`, the sub-type posterior computed among the sub-types of the unit's type -- so a unit's sub-type always lies inside its type (`posterior`, `assign`, both optionally marginalised onto latent dimensions). The sub-type weights at a position are `gamma_k(x) gamma_j|k(x)` (`context_weights.HierarchicalWeightModel`): two context networks of the molecular context (MERFISH + AGEA PCA), trained on the type posteriors and on the top-down sub-type posteriors of the training units. Each sub-type's phenotype is read out through its training members, from anywhere in the brain, weighted by their posterior (`hierarchy.MemberReadout`: expected features and draws). Data preparation (`prepare_data`), training (`train_unit_model`, optionally reusing a released autoencoder) and loading (`load_unit_model`, from the Hub, a local release or a training directory) live in the package; the frozen context volumes and the probe split are taken from the channel-level release of the data vintage (#146)
- `UnitEncoder` (`ephysatlas.models.unit_encoder`) serves a published unit-level model through `load_pretrained`: `.predict(df)` maps positions (`x, y, z`) to the expected phenotype (`pred_<feature>` columns, the local sub-type weights times each sub-type's member-mean features), `.mixture_weights(df, level="type" | "subtype")` returns the putative cell-type (or sub-type) composition, `.sample(df, n_samples)` draws training units from the same predictive distribution (with their type and sub-type), `.encode()`, `.posterior()` and `.assign()` (top-down, optionally on a subset of `.latent_dims(...)`, e.g. for units without population coupling), `.components()`, `.subtype_labels`, `.split()`, `.preprocessing_stats()`, `.bundle(data)` and `.selftest()` (positions -> predictions and synthetic units -> latents golden files) (#146)
- `SpatialEncoder` gains `.features`, `.split()`, `.load_confidence_model()` (the probe-confidence model rebuilt from its recorded architecture) and `.neighbor_bank()`; `.preprocessing_stats()` also returns the per-feature clipping thresholds when the release publishes `preprocessing/channel_stats.npz`, and refuses a stats file that disagrees with the checkpoint's buffers (#145)
- `spatial_encoder.utils.FEATURE_GROUPS` (`lf`, `ap`, `waveform`) and `LF_FEATURES` / `AP_FEATURES` / `WAVEFORM_FEATURES` (#145)
- `model_registry` artifact names for the unit-level release (`UNIT_CONFIG_FILE`, `UNIT_TYPES_FILE`, `UNIT_SUBTYPES_FILE`, `UNIT_SUBTYPE_PARENT_FILE`, `UNIT_CONTEXT_TRANSFORM_FILE`, `UNIT_TYPE_WEIGHTS_FILE`, `UNIT_SUBTYPE_WEIGHTS_FILE`, `UNIT_MEMBERS_FILE`, `UNIT_STATS_FILE`) and `ENCODER_STATS_FILE` (#146)
- `ephysatlas.alignment`: probe alignment and localization with the published models. `align_histology` places a probe's channels along its reconstructed histology trace (dynamic time warping of the recorded features onto the channel-level model's predictions along the trace, with a rigid-shift fallback) and `align_histology_with_units` adds the units' likelihood under the unit-level model (the sub-type mixture with the weights of each trace sample's context); `EphysOnlyLocalizer` / `localize_ephys_only` search the brain for the trajectory that best explains the recording (Student-t likelihood + planned-trajectory prior) without histology. All return an `AlignmentResult`; `alignment_metrics` scores one against a reference alignment and `runner` evaluates many probes offline. `ChannelModel` loads the channel-level release with `load_pretrained` and predicts through its public `predict`. `plot_alignment_result` draws what a new recording has -- the histology trace, the planned trajectory and the inferred alignment on two equal slices, the cost matrix (square cells) with the warping path, and stripes along the histology trace: its atlas regions, then the confidence and the recorded features where the channels were aligned beside the features predicted along the whole trace; a reference alignment and scores are drawn only when passed (offline evaluations) (#147)

### Changed
- Minimum supported Python is now 3.12, so the `full` install resolves DARTsort >=0.5.29 (the last release for 3.11 is 0.5.28). CI and the docs build run on 3.12 (#139)
- **Breaking.** The first spatial difference features are renamed from `*_csd_diff1` to `*_bpr` (bipolar referencing): `rms_lf_bpr`, `psd_delta_bpr`, `psd_theta_bpr`, `psd_alpha_bpr`, `psd_beta_bpr`, `psd_gamma_bpr`, `psd_lfp_bpr`, in `ModelCsdFeatures`, `features.csd` and the spatial encoder `FEATURE_LIST`. `data.read_features_from_disk` renames the legacy columns of published tables (`data.LEGACY_FEATURE_RENAMES`) (#138)
- **Breaking.** The Cadzow denoising before the CSD and BPR uses the ibl-neuropixel 1.14 LFP defaults, which remove the CSD seams at the spatial window boundaries: Gavish-Donoho singular-value shrinkage instead of the adaptive hard rank cut (`gap_threshold=2.0` is dropped), and the full lateral x depth grid for NP1. The parameters are explicit in the new `features.cadzow_lfp_kwargs(geometry)`: `rank=5`, `niter=1`, `fmax=None`, `nswx=64`, `ovx=32`, `ppca_k=2.0`, and `fill_grid=True`, `shrinkage=2.25` for checkerboard layouts (NP1) or `fill_grid=False`, `shrinkage=1.22` for layouts filling their grid (NP2). This matches the upstream denoising of the lfpack LF source. CSD and BPR values change; `features.csd(cadzow_kwargs=...)` / `CsdParams.cadzow_kwargs` override any parameter except `fs` and `h`, e.g. `{"fill_grid": False, "shrinkage": None, "gap_threshold": 2.0, "fmax": 125}` for the previous behaviour (#138)
- Bumped `ibl-neuropixel` requirement to `>=1.14.0` (#138)
- `ephysatlas.fixtures.misaligned_pids` follows the IBL alignment and data revision of 2026-10-07: the 294 insertions whose curation status is not "Validated - Unchanged" or "Validated - New upload" (previously 261 insertions; 20 of those were validated and leave the list, 23 are no longer flagged, 76 are added) (#141)
- `ephysatlas.data.download_tables` uses a locally derived feature release as it is (a folder holding its tables and a `refresh_manifest.json`, e.g. a release whose channel and unit positions were refreshed from the current Alyx alignments) instead of looking for it on S3 (#141)
- The released models are those of 2026_W42. The channel-level model (`ephysatlas.alignment.VINTAGE`) is trained on the 2026_W42 feature release (the `*_bpr` features with the ibl-neuropixel 1.14 Cadzow denoising) with the channel positions refreshed from the current Alyx alignments, reusing the probe split and context volumes of 2026_W41: 528 / 76 / 151 insertions, without the insertions of the revised misaligned list. The unit-level model has the same tag (`unit_level_encoder.config.UNIT_MODEL_REVISION`, `ephysatlas.alignment.UNIT_MODEL_REVISION`, the default of `load_unit_model` and `UnitModel.load`) and is trained on the units, split and context volumes of 2026_W41 (`unit_level_encoder.Config.vintage`, the unit data preparation's context vintage), which no LFP feature enters; the alignment runner and scripts take it separately from the channel vintage (`RunSettings.unit_revision`, `--unit-revision`). 2026_W39 and 2026_W41 stay on the Hub (#147)
- **Breaking.** The channel-level interpolation model's `FEATURE_LIST` is the 43 features of the denoised table from vintage 2026_W39, grouped LF | AP | waveform: the six raw timing/amplitude waveform columns (`peak_val`, `trough_val`, `peak_time_secs`, `trough_time_secs`, `tip_time_secs`, `recovery_time_secs`) are replaced by `spike_width_secs`, `predepolarisation_width_secs`, `spike_amplitude`, `peak_to_trough_ratio_log`, `slowness_s_per_m`(`_std`) and `spatial_spread_um`(`_std`). Models published with the previous 41-feature list keep loading (the list travels with each release), but training needs vintage 2026_W39 or later (#145)
- **Breaking.** The unit-level family is the hierarchical model above: `load_pretrained` dispatches `UnitAutoencoder` manifests, and the previous waveform+ACG `MultimodalAutoencoder` + `PointTransformerGMM` wrapper is removed. Releases of the earlier flat-mixture unit model (2026_W39, 2026_W41 on the Hub) do not load (#146)
- **Breaking.** The unit-level model describes units by the waveform features of the channel-level feature list that are defined for a mean waveform, with the channel-level definitions: `depolarisation_slope`, `recovery_slope`, `repolarisation_slope`, `spatial_spread_um`, `tip_val`, `spike_width_secs`, `predepolarisation_width_secs`, `spike_amplitude`, `peak_to_trough_ratio_log` and `polarity` (last, categorical), instead of the 11 raw landmark features (`peak_val`, `trough_val`, `peak_time_secs`, `through_time_secs`, `tip_time_secs`, `recovery_time_secs`, ...). `spatial_spread_um` is ibldsp's amplitude-weighted spread over the unit's 20 waveform channels, placed on the insertion's Neuropixels 1.0 or 2.0 channel map (identified from the cluster table): the prepared data gains `waveform_channel_xy_um.npy` and `UnitData.channel_xy_um`, and `waveform_features.extract_generated_waveform_features` takes the channel positions (decoded waveforms use `modal_channel_layout`, the most common training layout). Prepared data with other feature names is re-prepared; the model-space feature cache (`pipeline.model_space_waveform_features`) is keyed by feature names; `UnitEncoder.bundle` and `load_unit_model(source="local")` refuse data described by other features than the model predicts. The fallback for waveforms ibldsp cannot handle now follows ibldsp's peak/trough naming (it had them swapped) (#146)
- The channel-level context's MERFISH PCA is fitted on the subclass cell-type densities denoised with `iblatlas.genomics.merfish.denoise_volume` (NaNs filled, Gaussian-smoothed with sigma 0.5 voxel, renormalised within the AGEA brain mask; all 338 subclasses kept) instead of the raw volume, so voxels outside the brain carry no context. `AtlasPCAConfig` gains `merfish_level`, `merfish_denoise`, `merfish_n_drop_non_neuronal` and `merfish_sigma`, and `iblatlas>=1.2.0` is required. Released models keep loading: their context volumes ship with them (#145)
- `LoadInsertionData` and `ContextAtlasManager` default to `~/ephys-atlas/data` (or `$EPHYS_ATLAS_DATA_DIR`) instead of the working directory; the unit-level `Config` defaults its data and results directories the same way (`$EPHYS_ATLAS_RESULTS_DIR` for results) (#146)
- The autoencoder checkpoint stores its configuration as JSON-safe values, so a model trained on Windows loads on Linux and macOS (#146)
- `spatial_encoder.utils.build_channels_plus_emptyvoxels_with_neighbors` accepts released preprocessing statistics without `ctx_mean`/`ctx_std`: the ephys clipping and standardisation stay frozen and the context normalisation is recomputed over the empty grid voxels, as an ablation that samples the context differently (the bilateral MERFISH/AGEA-only models of the supplementary figure) needs. Previously it refused them as incomplete (#145)
- `SpatialEncoder.predict` mirrors each query to the left hemisphere (`x -> -|x|`) before the neighbour search and the position input, as in training, so a right-hemisphere position is predicted exactly as its mirror: previously only the context lookup was mirrored, and right-hemisphere positions found no neighbours in the (left-hemisphere) bank. `build_neighbor_bank` stores its positions mirrored the same way. Golden examples containing right-hemisphere rows must be regenerated (#145)
- The probe-confidence model trains in minutes instead of hours: the synthetic samples share one Allen atlas instead of building one (~0.75 s) per perturbed sample, and `SyntheticProbeConfidenceDataset` keeps each sample after it is first built (`ProbeConfidenceTrainConfig.cache_samples`, on by default) instead of rebuilding it every epoch. Shifts, perturbations, labels and contexts were already identical in every epoch; only the prediction at perturbed positions varied, with the random neighbour subset `NeighborCollate` draws. Retrained on the 2026_W39 release it matches the released confidence model (held-out test AUROC 0.839 vs 0.833, balanced accuracy 0.753 vs 0.748) (#145)
- The prepared unit data records the sha1 of the context volumes it was sampled from (`context_volumes_sha1` in its manifest) and is rebuilt when they are not the channel release's: a stale `context_atlas/` copy in the prepared-data directory used to be reused silently, putting the unit contexts in another release's PCA basis. `load_unit_model` samples contexts from the volumes the unit release ships (#146)

### Fixed
- `features.dart_subtraction_numpy` now sets `detection_proposal="voltage"` on DARTsort's `SubtractionConfig`. DARTsort 0.5.31 changed the default to `"tpca"`, a TPCA matched filter that ignores `voltage_threshold` (our `detection_threshold`) after the fit pass and changed which spikes are detected (358 instead of 81 on the 8-channel AP test fixture). With the proposal pinned, 0.5.31 detects the same spikes as 0.5.28, and the waveform features agree to within float noise (#139)
- `features.dart_subtraction_numpy` no longer crashes on Apple Silicon with DARTsort 0.5.31 (`AttributeError: module 'torch.mps' has no attribute 'current_device'`, raised even on CPU because DARTsort's peeler always enters `torch.cuda.stream()`). On macOS it now makes `torch.backends.mps.is_available()` return `False` while `dartsort.subtract` runs and restores it afterwards; DARTsort never runs on MPS, so this costs nothing. To be removed once DARTsort releases the fix (#139)
- `ephysatlas.features.ModelCsdFeatures` documents the CSD columns in their actual units instead of Volts. With the default `scale=True`, `current_source_density` scales the finite difference by the tissue conductivity and the intercontact distance, so the `*_csd` (second difference) columns are in A/m**3 and the `*_bpr` (first difference, formerly `*_csd_diff1`) columns in A/m**2: `raw_unit` / `transformed_unit` become `A/m**3` / `dB rel. A/m**3` and `dB rel. (A/m**3)**2/Hz` for the PSDs, and likewise with `A/m**2` for bpr. Only the metadata and descriptions change; computed values are unchanged (#137)
- The histology alignment with units (`histology_unit`, `UnitModel.load`, `scripts/run_alignment_heldout.py`) no longer needs a hand-made `unit_local_axial_um_np1_geometry_v2.npy`: data preparation writes each unit's sorter cluster id (`cluster_ids.npy`) and probe-local axial position (`unit_axial_um.npy`, cluster table `axial_um`) from the same rows as the other unit arrays, `UnitData` carries them (`cluster_ids`, `axial_um`), and prepared data without them are re-prepared. A file written in another unit order can no longer give a wrong unit cost silently (#147)
- Preparing the unit data after the list of excluded insertions changed no longer stops with "Cached waveform count ... does not match" (which `prepare_unit_data` could not get past): the multichannel waveform cache records its units (`waveforms_good_multichannel_C20_unit_keys.npy`), serves any subset of them in the requested order, and is extracted again for units it does not hold or when it has no unit record (#146)

### Removed
- The example script `examples/inference_spatial_encoder.py`: the supported path is `load_pretrained(...).predict(df)`; training, publishing and figure code for the interpolation models lives in `paper-ephys-atlas`, which loads the published models from the Hugging Face Hub (#145)

## [0.9.0] - 2026-09-20

### Added
- `ephysatlas.features.ModelSpikeShapeFeatures`: a sparser, neuroscientist-facing spike-shape schema that reparametrises `ModelSpikeFeatures`'s 14 raw waveform columns into 12. Four are new and directly interpretable -- `spike_width_secs` (trough-to-peak duration), `predepolarisation_width_secs` (tip-to-peak duration), `spike_amplitude` (trough-to-peak amplitude) and `peak_to_trough_ratio_log` (amplitude-independent shape asymmetry). Eight pass through unchanged (`tip_val`, `alpha_mean`, `alpha_std`, `polarity`, `spike_count` and the three slopes). Six are dropped as redundant: `peak_val`, `trough_val`, `peak_time_secs`, `trough_time_secs` and `tip_time_secs` are reparametrised into the four new columns without losing relative information, and `recovery_time_secs` is an exact constant offset of `trough_time_secs`. PCA over the raw set needs only ~7-8 components for 95% of its variance, which motivated the reduction (#118)
- `ephysatlas.features.remap_waveform_shape_features(df)`: applies the remapping to a channel-level dataframe, returning `ModelSpikeShapeFeatures` columns on the same index (#118)
- `ephysatlas.features.remap_waveform_shape_features_volume(vol, feature_names)`: the same transform for a `download_encoding_volume` array, returning the remapped volume and its feature names. Both entry points share one container-agnostic implementation, so the dataframe and volume paths cannot drift (#118)

### Changed
- **Breaking.** Waveform amplitudes are now in Volts. `features.dart_subtraction_numpy` un-applies the per-channel RMS normalisation DARTsort applies internally (its detection threshold is expressed in units of channel RMS), which was previously left in place: `df_spikes["ptp"]` and the `raw` / `denoised` waveform snippets are rescaled back to Volts, and with them every amplitude derived from them downstream -- `peak_val`, `trough_val`, `tip_val` and the three slopes (now V/s). Every caller gets different values; the old ones were dimensionless channel-RMS units. `alpha_mean` / `alpha_std` are the exception: DARTsort fits the localisation amplitude jointly across a multichannel snippet whose channels each carry a different RMS, so no single factor recovers Volts and they stay in DARTsort's native, non-physical units. The per-channel RMS used for the rescaling is returned as a new `channel_rms` key on the waveforms dict, which therefore has 5 keys instead of 4 (#124)
- **Breaking.** `spike_count` is a spike rate in spikes/s, not a raw per-snippet count: `features.spikes` divides by the snippet duration, so the value no longer depends on the snippet length (e.g. the 5 s AP default). `feature_computation.compute_features_from_destriped` no longer casts it to `Int64`, and the schema metadata becomes `raw_unit` `count/s` / `transformed_unit` `log2 (count/s)`; the log2 transform itself is unchanged (#124)
- `DEFAULT_FAC["waveforms"]` is 3, not the 5 that 0.8.0 shipped -- the bracketing analysis in #112 supports 3 (#124)
- `ephysatlas.features.ModelSpikeSharedFeatures`: the 8 fields `ModelSpikeFeatures` and `ModelSpikeShapeFeatures` declared identically (`alpha_mean`, `alpha_std`, `polarity`, `spike_count`, `tip_val` and the three slopes) now live on one shared base class that both inherit from, so a unit or description fix lands in one place. The column *sets* of both schemas are unchanged; `ModelSpikeShapeFeatures`'s column *order* changes -- the inherited fields come first -- and `remap_waveform_shape_features` follows it (#124)
- `features.lf`, `features.csd`, `features.ap` and `features.spikes` return the pandera-validated dataframe instead of the pre-validation one, so the schemas' `coerce=True` dtypes now actually reach the caller (#118)
- `sdsc_utils.parse_logs_to_dataframe` matches a trajectory failure on `"trajectory found for pid"`, the message `add_target_coordinates` now raises, instead of the removed `Micro-manipulator` generator expression (#118)

### Fixed
- `feature_computation.add_target_coordinates` no longer fails on insertions that have neither a micro-manipulator nor a planned trajectory. The Alyx query is widened from `provenance__lte,30` to `provenance__lte,50` and trajectories are chosen by the new `feature_computation.PROVENANCE_PREFERENCE`: micro-manipulator, else planned, else histology track. Insertions that resolved before resolve to the same trajectory as before, so `x_target` / `y_target` / `z_target` are unchanged for them; insertions with none of the three now raise `ValueError` instead of `IndexError`. Example of an insertion this fixes: `1a924329-65aa-465d-b201-c2dd898aebd0`
- A histology track trajectory is read in the Allen frame Alyx stores it in (`coordinate_system` `IBL-Allen`), skipping the -5 degree pitch correction and the needles -> Allen conversion that only apply to planned and micro-manipulator trajectories (`Needles-Allen`). Putting one through the needles path displaces the channels by ~320-460 um
- `feature_computation.add_target_coordinates` no longer writes the tilt-corrected `theta` / `phi` back into the caller's `traj_dict`, which made a second call on the same dictionary apply the -5 degree correction twice
- The `x` / `y` / `z` coordinate columns are documented and tagged as **metres** from Bregma (IBL coordinate space), not micrometres: `ChannelDataFrameSchema`, `ModelHistologyResolved` and `ModelHistologyPlanned`'s `x_target` / `y_target` / `z_target` all move their `raw_unit` metadata from `um` to `m`. The stored values were always metres, so no data changes -- only the descriptions and the machine-readable units were wrong. Note the two length units legitimately coexist in one table: `axial_um` / `lateral_um` really are micrometres, being probe geometry rather than atlas coordinates (#119)

## [0.8.0] - 2026-09-15

### Added
- Public inference API: `ephysatlas.load_pretrained(model_id, revision=..., cache_dir=...)` is now the single entry point for every published model, taking either a Hugging Face repo id (`owner/name`) or a local directory. Dispatch is driven by the model's `ephysatlas_model.json` manifest, artifact checksums are verified on every load (local directories included), and every wrapper exposes the same `.predict()` / `.selftest()` / `.index` contract. Wrappers are imported lazily, so `import ephysatlas` pulls in neither torch nor xgboost (#108)
- `ephysatlas.model_registry`: `resolve_model`, `read_manifest`, `meta_from_manifest`, `class_acronyms`, `verify_checksums`, `feature_order_sha256` / `validate_feature_order`, and `HFModelSource`. Models are fetched from public Hugging Face repos and need no ONE account or AWS credentials. A mismatch between the caller's feature order and the published `feature_order_sha256` raises `ValueError` rather than silently producing wrong predictions (#108)
- `RegionClassifier` in `ephysatlas.regionclassifier`: channel -> brain region via the XGBoost fold ensemble, with `.from_pretrained()`, `.predict(df, denoise=False, estimator="ensemble"|"global")` and `.selftest()`. `.predict()` returns namespaced columns `predicted_acronym`, `predicted_atlas_id`, `prediction_probability`, `fold_agreement` and one `p_<acronym>` per class, so the result joins onto a channel table that already carries histology `acronym` / `atlas_id` without colliding (#108)
- `SpatialEncoder` in `ephysatlas.models.encoder_inpainting`: the inverse direction -- channel position (`x`, `y`, `z`) plus anatomical context -> ephys features, by neighbour inpainting. `.predict()` returns one `pred_<feature>` column per output feature; `.preprocessing_stats()`, `.context_dir` and `.confidence_model()` expose the published standardisation buffers, PCA context volumes and probe-confidence checkpoint. `build_neighbor_bank()` covers the publication side (#109)
- `UnitEncoder` in `ephysatlas.models.unit_encoder`, with the supporting `ephysatlas.unit_level_encoder` package: spike-sorted units -> a 32-d phenotype latent from waveform + autocorrelogram (`MultimodalAutoencoder`), plus a `PointTransformerGMM` over those latents whose components read as putative cell types. `.encode()`, `.reconstruct()`, `.components()`, `.assign()`, `.latents()`, `.atlas_arrays()` (#110)
- `ProbeTransformerClassifier` and `ProbeTransformer` in `ephysatlas.models.probe_transformer`: whole-probe channel -> region prediction with a RoPE transformer attending across all channels of a probe, using `axial_um` as the positional signal. A release ships one model per random seed, so `.predict()` reports `seed_agreement` -- not the `fold_agreement` of the XGBoost classifier. Channels with any non-finite feature are dropped with a warning, so the result may be a subset of the input (#117)
- `examples/inference_region_classifier_public.py`: reference usage of the public API, deliberately using no ONE account, no AWS credentials and no raw data (#108)
- `split_manifest`, `preprocessing_stats` and `return_preprocessing_stats` keyword arguments on `build_channels_plus_emptyvoxels_with_neighbors` (`ephysatlas.spatial_encoder.utils`), so evaluation can reuse a released model's own train/validation/test split and its train-time standardisation instead of recomputing either. All three default to the previous behaviour (#109)
- `huggingface_hub>=0.34` dependency (#108)
- `tests/test_repo_segregation.py`: enforces that this repo stays the public inference surface -- importing the public API must pull in nothing under `examples/` (or a re-introduced `training/`), and must not import torch or xgboost at module scope, which segfault together on macOS arm64 (#108)

### Changed
- **Breaking.** `regionclassifier.download_model(local_path, model_name, revision=None)` no longer takes `one` or `overwrite`, and fetches from the public Hugging Face Hub instead of IBL's AWS S3 via ONE/Alyx. `model_name` is now a Hub repo id such as `int-brain-lab/ea-decoder-channel-xgboost`, not a vintage directory name like `2024_W50_Cosmos_lid-basket-sense` (#108)
- **Breaking.** `regionclassifier.load_model` reads the publication contract from `ephysatlas_model.json` instead of `meta.yaml`, and raises `FileNotFoundError` on a directory with no manifest and `ValueError` on an unregistered `model_class`. The `(classifier, model_info)` return shape is unchanged and `model_info` keeps its UPPER_CASE keys (`FEATURES`, `CLASSES`, ...), now projected from the manifest by `meta_from_manifest` (#108)
- **Breaking.** `regionclassifier.infer_regions` ignores `n_folds`: the fold count and layout come from the manifest (`folds/FOLD0k/model.ubj`, previously hardcoded `FOLD0k/`), and a value disagreeing with the manifest logs a warning. The returned `predicted_region` is now the argmax class index in manifest class order rather than the output of `classifier.predict()`, and denoising is applied once before the fold loop instead of being re-applied inside it (#108)
- TV denoising accepts a per-feature-group `fac`: `EphysDenoiser`, `denoise_dataframe` and `denoise_raw_features_data` take either a scalar (unchanged behaviour) or a dict keyed by `raw_ap` / `raw_lf` / `raw_lf_csd` / `waveforms`; groups absent from the dict keep a weight of 1. **The default changed** from the scalar `fac=1` to `DEFAULT_FAC = {raw_ap: 0.1, raw_lf: 0.1, raw_lf_csd: 0.1, waveforms: 5}`, selected by a bracketing sweep against Cosmos_id classification accuracy and confirmed with 5-fold CV. Callers that never passed `fac` explicitly will get different denoised values (#112)
- The `[full]` extra requires `dartsort>=0.5.24` (was `>=0.5.23`): 0.5.24 changed `FeaturizationConfig.do_enforce_decrease` from a bool to `Literal["yes", "no", "loc_only"]`, and `features.dart_subtraction_numpy` now passes `"yes"`
- CI runs tests on pull requests against any base branch, so a PR stacked on another feature branch is no longer skipped (#116)

### Removed
- **Breaking.** `regionclassifier.save_model`, and with it the `meta.yaml` publication convention. Region-classifier *training* is no longer part of this package -- it lives in `paper-ephys-atlas` (the `ephys_atlas` package). `examples/training_region_predictor_gradient_boosting.py` is deleted and `tests/test_repo_segregation.py` enforces the boundary. `tests/test_region_classifier.py` loses its `save_model` round-trip test; its `TestViterbi` coverage is unchanged (#108)

### Known issues
- `examples/inference_spatial_encoder.py` has not been migrated to the public inference API: it still calls `download_model(..., one=one)`, whose `one` argument was removed in this release, and fails as written. The supported path is `load_pretrained(...).predict(df)` with channel positions. The file logs a warning to this effect on run (#109). This file will be updated in a future PR.

## [0.7.0] - 2026-09-08

### Added
- Object-oriented feature-computation layer in `ephysatlas.feature_calculators`: `BaseFeatureCalculator`, `SpikeGlxLikeFeatureCalculator`, and the concrete `IBLPIDFeatureCalculator` (ONE/SpikeSortingLoader) and `SpikeGLXFileFeatureCalculator` (local AP/LF files). `compute_snippet()` is the shared template that both public entry points now use.
- Typed per-feature parameters `FeatureParams` / `LfParams` / `CsdParams` (in `ephysatlas.feature_calculators`), settable on `compute_features_from_pid` / `compute_features_from_file` and forwarded to the engine. Accepts either the dataclasses or a nested dict (e.g. `{"csd": {"scale": False}}`), which is validated and normalized to `FeatureParams`. This makes per-feature options such as the CSD `scale` flag configurable end to end.
- `destripe_ap_lf()` and `compute_features_from_destriped()` in `ephysatlas.feature_computation`: `compute_features_from_raw` now destripes via the shared `destripe_ap_lf` primitive and delegates feature computation to `compute_features_from_destriped`, which can also be called directly on already-destriped data.
- OOP usage examples: `examples/feature_extraction_example.py` (public `compute_features_from_pid` path) and `examples/feature_extraction_oop.py` (`IBLPIDFeatureCalculator` / `SpikeGLXFileFeatureCalculator` directly).
- `rms_lf_no_car` LF feature: RMS of the LF band destriped without common-average referencing (`k_filter=None`), opt-in via `feature_params.lf.compute_rms_no_car` (default off).
- `scale` parameter (default `True`) on `ephysatlas.features.csd`, surfaced through `CsdParams.scale`, controlling whether the CSD is scaled.
- Published the Sphinx documentation to GitHub Pages via a `.github/workflows/documentation.yaml` Actions workflow (builds on pushes to `main` and pull requests; deploys from `main`).
- `ModelProbeDetails` gains `probe_model` and `referencing_scheme` columns, populated from SpikeGLX meta-data via the new `ibl-neuropixel` `spikeglx.get_probe_model` / `spikeglx.get_referencing_scheme` (#82)
- `enrich_channel_metadata` now broadcasts `probe_model` and `referencing_scheme` onto every row of the channel metadata for both SpikeGLX-backed sources (`SpikeGLXFileFeatureCalculator` and `IBLPIDFeatureCalculator`), read from the first reader (AP, then LF) carrying SpikeGLX meta-data (#82)
- The DARTsort subtraction parameters `detection_threshold`, `spatial_dedup_radius_um`, `positive_temporal_dedup_radius_samples` and `residnorm_decrease_threshold` are settable via `DartParameters` and `FeatureParams.waveforms`; defaults are unchanged (#106)
- `ephysatlas.cells.spike_triggered_population_coupling` / `spike_triggered_population_coupling_df`: FFT-based spike-triggered population coupling matching the Methods of Bimbard, Harris & Carandini 2025 (bioRxiv 2025.12.20.695676). Replaces the previous implementation, kept as `spike_triggered_population_coupling_windowed` / `get_neighbours_members_windowed`, a distinct windowed/overlapping-correlation estimator (#95)

### Changed
- Channel metadata is now merged onto the feature table on the physical recording site `(axial_um, lateral_um, shank)` (rounded to the nearest micrometre) instead of on `channel` / `rawInd`, whose numbering is unreliable across data sources. `rawInd` is carried as descriptive metadata only. Channel builders now always provide `shank`.
- `compute_features_from_pid` and `compute_features_from_file` are thin wrappers that delegate to the OOP calculators (`compute_features_from_raw` engine). The on-disk layout for the file path is now named after the AP/LF file stem (previously an md5 hash / `probe_unknown_pid_*`); the returned DataFrame, `channels.pqt`, and per-snippet `.attrs` are unchanged.
- De-duplicated the reader-contract logic (`load_raw_snippet`, geometry-default filling, `_resolve_channel_labels`) into the shared `SpikeGlxLikeFeatureCalculator`; `get_destriped_snippet` now delegates to `destripe_ap_lf` so the debug/inspection path cannot diverge from the production destriping.
- The `[full]` extra installs DARTsort from PyPI (`dartsort>=0.5.23`) instead of the pinned `iblsorter` git fork, no longer pins DREDge directly (DARTsort installs `dredge-ephys` itself), and requires `spikeinterface>=0.104.0`. `ephysatlas.features.dart_subtraction_numpy` is adapted to the DARTsort 0.5 API. Waveform geometry is unchanged (121 samples, trough at sample 42), but detections increase ~9.5% and amplitudes are ~10% smaller (#106)
- Minimum supported Python is now 3.11, required by DARTsort 0.5 (#106)

### Deprecated
- `compute_features`, `online_feature_computation`, and `load_data_from_pid` in `ephysatlas.feature_computation` are deprecated in favor of `compute_features_from_pid` / `compute_features_from_file` (and the OOP calculators) and will be removed in a future version.

### Fixed
- `spike_triggered_population_coupling_windowed`: correct for the 2x redundancy introduced by its overlapping (50%-hop) accumulation windows, previously left uncorrected in the raw `stpc` magnitude

## [0.6.0]

### Changed
- Cadzow denoising updated to `cadzow_denoiser` (replaces deprecated `cadzow_np1`): uses batched SVD, geometry-agnostic; `rank=5`, `fmax=125`, `nswx=64`, `ovx=32`, `gap_threshold=2.0`, `ppca_k=2.0`
- Bumped `ibl-neuropixel` requirement to `>=1.11.0`

### Added
**Cells Features***
- Unit tests for `compute_burstiness_and_memory` in `tests/test_cells.py`
- `compute_log_acg`: simplified implementation using `np.geomspace` directly in time-space; removed `log_start` parameter; output length is now exactly `n_log_bins` (previously variable after trimming)

**Schemas**
- `ModelClusters` pandera schema in `ephysatlas.cells` for cluster-level features (good_clusters.pqt / all_clusters.pqt)
- `ModelProbeDetails` pandera schema in `ephysatlas.features` for probe insertion metadata (df_probe_details.pqt)

**Data access**
- `download_probe_details()`, `download_cell_features()`, and `download_project_data()` in `ephysatlas.data` for fetching project data from S3; probe details and cell aggregates are separate calls to avoid downloading ~1 GB unnecessarily
- `download_cells_features` and `download_project_data` gain a `large_files=False` parameter; `waveforms.voltage.npy` and `waveforms.table.pqt` (~8 GB) are now opt-in and excluded by default
- `read_cells_features` returns `waveforms` / `df_waveforms` keys only when the files are present on disk (downloaded with `large_files=True`), avoiding a hard crash for the common case
- `read_probe_details()` and `read_cell_features()` in `ephysatlas.data` for loading project data from disk with optional pandera validation

### Fixed
- Fixed `Series[T]` annotations in all pandera `DataFrameModel` subclasses (`ChannelDataFrameSchema`, `ModelLfFeatures`, `ModelCsdFeatures`, `ModelApFeatures`, `ModelSpikeFeatures`, `ModelChannelLayout`, `ModelHistologyResolved`) to use plain Python types, required by pandera 0.25.0

## [0.5.0]

### Added
- Added `replace_nan` utility function in `ephysatlas.data` module for replacing NaN values with median in feature dataframes
- Added `ibl-neuropixel==1.9.1` dependency (pinned to avoid compatibility issues with ibldsp.cazdow filter)
- Added comprehensive metadata (descriptions, raw units, transformed units) to all schema field definitions in feature models

### Modified
- Modified `denoise_raw_features_data` to apply `replace_nan` after outlier treatment to handle remaining NaN values
- Modified `compute_features_from_pid` merge logic to handle both `rawInd` and `channel` column names in channels dictionary (temporary fix)

### Fixed
- Fixed assert message path in `download_tables` function (changed from `aggregates/atlas/{project}/{label}` to `aggregates/atlas/features/{project}/{label}`)
- Fixed edge case in `get_psd_decay_features` to handle channels with zero-sum PSD by returning NaN values
- Fixed edge case in `denoise_shank` to handle cases with no valid data points
- Fixed `EphysTransformer.transform` to properly check for transform metadata before accessing it

## [0.4.0]

### Added
- Added `outlier_treatment` utility function in `ephysatlas.data` module for handling outlier channels in feature dataframes
- Added `denoise` parameter to `infer_regions` function to optionally apply denoising during inference
- Added `project` parameter to `atlas_pids` function to allow querying different IBL projects

### Modified
- Modified `EphysTransformer.transform` to preserve columns that are not in the transformation dictionary
- Modified `EphysDenoiser.fit_transform` to preserve original feature dtypes after denoising
- Modified `compute_features_from_pid` to return dataframe merged with channel information
- Modified `get_aggregated_features_per_pid` and `denoise_raw_features_data` to use centralized `outlier_treatment` function
- Modified `plot_results` to use updated model structure (accessing `FEATURES` and `CLASSES` directly from model dict)
- Modified `figure_features_channel_space` to handle cases where brain regions are not available and use sklearn config context for NaN handling
- Modified `get_color_feat` to use `np.nanmin` and `np.nanmax` instead of `np.min` and `np.max` for better NaN handling

### Fixed
- Fixed model loading structure in `infer_regions` to correctly unpack classifier and model_info from `load_model`

## [0.3.0]

### Added
- Added SDSC utils for generating task files.
- Added luigi dependency for workflow management
- Added bad alpha filtering in aggregation pipeline to improve data quality

### Fixed
-   `features.voltage_features_set` returns features by categories, sorted as the pydantic model definitions
## [0.2.2] - 2025-09-25

### Added
 - Added utility functions for listing the latest labels for features data on AWS.
 - Added new LF Features related to the slope and intercept of the PSD decay.
 - Migrated from pip to uv for the Github CI.
 - Added specparam as a dependency for the spectral parameterization analysis.

### Modified
 - Modified the `download_tables` function in `ephysatlas.data` module. The specific project and aggregation level can be provided now to the function. Also now the local path is created if it does not exists.


## [0.2.1] - 2025-07-27

### Added
- Added Sphinx documentation system
- How-to guides for common tasks
- Installation and configuration documentation
- Using Google docstring format everywhere now
- Sphinx build configuration and Makefile for documentation generation
- Added True label score in the reveal figure.


## [0.2.0] - 2025-07-23 - [#23](https://github.com/int-brain-lab/ibleatools/pull/23)

### Added
- the transform and denoise phases are distinct:
  - `ephysatlas.features.EphysDenoiser`: scikit-learn transformer interface for total variation denoising of features
  - `ephysatlas.features.EphysTransformer`: scikit-learn transformer interface for feature transformation

### Fixed
- `ephysatlas.features.voltage_features_set`: the order of panderas schemes is not stable, make sure it is sorted.


## [0.1.0] - 2025-07-23 - [#22](https://github.com/int-brain-lab/ibleatools/pull/22)

### Added
- `ephysatlas.reveal.AtlasReveal` class to create figures of the feature extraction and prediction on the website.

### Modified
 - When aggregating `spike_count` features across multiple time snippets for a probe insertion, NaN values are replaced with zeros before calculating the mean value.
 - For `channel_labels` , mode is used to do the aggregation across snippets.
 - For rest of the features, we do the aggregation using nanmedian. 
 