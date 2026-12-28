import json
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from pathlib import Path

import numpy as np
import pandas as pd

import ephysatlas.data
import ephysatlas.anatomy
import ephysatlas.plots

FIXTURE_PATH = Path(ephysatlas.data.__file__).parents[2].joinpath("tests", "fixtures")


def _fixture_creation_code_for_reference():
    """
    Creates test fixtures by extracting a subset of ephys-atlas feature data.

    This function reads parquet files from a source directory containing ephys-atlas features
    and creates smaller test fixtures by filtering the data to include only benchmark probe IDs.
    """
    import ephysatlas.fixtures
    import pandas as pd

    pids = ephysatlas.fixtures.benchmark_pids
    output_test_fixture_path = (
        Path(ephysatlas.fixtures.__file__).parents[3].joinpath("tests", "fixtures")
    )
    for VINTAGE in ["2024_W50", "2025_W28"]:
        path_features = Path(
            f"/mnt/s0/ephys-atlas-decoding/features/{VINTAGE}"
        )  # parede
        for pqt_file_name in [
            "channels.pqt",
            "channels_labels.pqt",
            "raw_ephys_features.pqt",
            "raw_ephys_features_denoised.pqt",
        ]:
            pqt_file = path_features.joinpath(pqt_file_name)
            if pqt_file.exists():
                output_file = output_test_fixture_path.joinpath(
                    "features", VINTAGE, pqt_file.name
                )
                output_file.parent.mkdir(
                    parents=True, exist_ok=True
                )  # create directory if not exists
                df = pd.read_parquet(pqt_file)
                df.loc[pids, :].to_parquet(output_file)


class TestFeaturesDataframeIO(unittest.TestCase):
    def setUp(self):
        self.mock_brain_atlas = MagicMock()
        self.mock_brain_atlas.get_labels.return_value = 0
        self.mock_regions = MagicMock()
        self.mock_regions.remap.return_value = 0
        self.mock_brain_atlas.regions = self.mock_regions

    def test_load_features_dataframe(self):
        VINTAGES = ["2024_W50", "2025_W28"]
        for VINTAGE in VINTAGES:
            with self.subTest(vintage=VINTAGE):
                path_features = FIXTURE_PATH.joinpath("features", VINTAGE)
                # once features and anatomy are downloaded, this will load the features Dataframe
                df_features = ephysatlas.data.read_features_from_disk(
                    path_features,
                    brain_atlas=self.mock_brain_atlas,
                    strict=True,
                    mappings=[],
                )
                ephysatlas.plots.plot_features_distributions(
                    df_features, title=f"Features distributions for {VINTAGE}"
                )


def _schema_example(model_cls, n=5):
    """Build a minimal valid DataFrame from a pandera DataFrameModel schema.

    Generates deterministic values based on each column's dtype so that
    the result passes schema validation without requiring hypothesis.
    """
    schema = model_cls.to_schema()
    data = {}
    for col_name, col in schema.columns.items():
        type_str = str(col.dtype)
        if "float" in type_str.lower():
            data[col_name] = np.ones(n, dtype=float)
        elif "int" in type_str.lower():
            data[col_name] = np.zeros(n, dtype=int)
        elif "bool" in type_str:
            data[col_name] = [True] * n
        else:  # str / object
            data[col_name] = [f"{col_name}_{i}" for i in range(n)]
    return pd.DataFrame(data)


def _make_probe_details(n=3):
    """Synthetic df_probe_details fixture generated from ModelProbeDetails schema."""
    import ephysatlas.features

    return _schema_example(ephysatlas.features.ModelProbeDetails, n=n)


def _make_cluster_aggregates(path, n=10):
    """Write synthetic cell-aggregate files to path/cells_aggregates/."""
    import ephysatlas.cells

    agg_path = path / "cells_aggregates" / ephysatlas.data.CELLS_AGGREGATES_LABEL
    agg_path.mkdir(parents=True, exist_ok=True)
    df = _schema_example(ephysatlas.cells.ModelClusters, n=n)
    df.to_parquet(agg_path / "clusters.table.pqt")
    df.to_parquet(agg_path / "clusters_good.table.pqt")
    np.save(agg_path / "clusters.acgs_log.npy", np.zeros((n, 128), dtype=np.float16))
    np.save(agg_path / "acgs_log.times.npy", np.linspace(1e-3, 2.0, 128))
    np.save(
        agg_path / "clusters.waveforms_peak.npy", np.zeros((n, 128), dtype=np.float16)
    )
    np.save(agg_path / "clusters_good.stpc.npy", np.zeros((n, 1000), dtype=np.float16))
    np.save(agg_path / "clusters_good.stlfp.npy", np.zeros((n, 250), dtype=np.float16))
    return agg_path


def _write_acg3d_files(agg_path, n=10):
    """Write synthetic clusters.acgs_3d.npy and acgs_3d.times.npy into agg_path."""
    np.save(agg_path / "clusters.acgs_3d.npy", np.zeros((n, 10, 201), dtype=np.float16))
    np.save(agg_path / "acgs_3d.times.npy", np.linspace(-1000, 1000, 201))


class TestProjectDataIO(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.project = "test_project"
        self.project_path = self.tmp / self.project
        self.project_path.mkdir(parents=True, exist_ok=True)
        _make_cluster_aggregates(self.project_path)
        self.probe_details_path = self.project_path.joinpath(
            "cells_aggregates",
            ephysatlas.data.CELLS_AGGREGATES_LABEL,
            "df_probe_details.pqt",
        )
        self.probe_details_path.parent.mkdir(parents=True, exist_ok=True)
        _make_probe_details().to_parquet(self.probe_details_path)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_read_probe_details(self):
        df = ephysatlas.data.read_probe_details(self.project_path, strict=True)
        self.assertEqual(df.shape[0], 3)
        self.assertIn("pid", df.columns)
        self.assertIn("bwm", df.columns)

    def test_read_probe_details_accepts_file_without_optional_columns(self):
        # Files written before probe_model/referencing_scheme were added to
        # ModelProbeDetails must still validate: the schema marks them Optional,
        # so strict validation may not require their presence.
        df = _make_probe_details()
        legacy = df.drop(columns=["probe_model", "referencing_scheme"])
        legacy.to_parquet(self.probe_details_path)
        out = ephysatlas.data.read_probe_details(self.project_path, strict=True)
        self.assertNotIn("probe_model", out.columns)
        self.assertEqual(out.shape[0], 3)

    def test_read_cells_features(self):
        r = ephysatlas.data.read_cells_features(self.project_path)
        self.assertEqual(r["df_clusters"].shape[0], 10)
        self.assertEqual(r["stpc"].shape, (10, 1000))
        self.assertEqual(r["stlfp"].shape, (10, 250))
        # waveforms not present unless large_files=True was passed to download
        self.assertNotIn("waveforms", r)
        self.assertNotIn("df_waveforms", r)
        # acgs_3d not present unless acg3d=True was passed to download
        self.assertNotIn("acgs_3d", r)
        self.assertNotIn("acgs_3d_times", r)

    def test_read_cells_features_without_stlfp(self):
        agg_path = (
            self.project_path
            / "cells_aggregates"
            / ephysatlas.data.CELLS_AGGREGATES_LABEL
        )
        (agg_path / "clusters_good.stlfp.npy").unlink()
        r = ephysatlas.data.read_cells_features(self.project_path)
        self.assertNotIn("stlfp", r)
        self.assertEqual(r["stpc"].shape, (10, 1000))

    def test_read_cells_features_with_acgs_3d(self):
        agg_path = (
            self.project_path
            / "cells_aggregates"
            / ephysatlas.data.CELLS_AGGREGATES_LABEL
        )
        _write_acg3d_files(agg_path, n=10)
        r = ephysatlas.data.read_cells_features(self.project_path)
        self.assertIn("acgs_3d", r)
        self.assertEqual(r["acgs_3d"].shape, (10, 10, 201))
        self.assertEqual(r["acgs_3d"].dtype, np.float16)
        self.assertIn("acgs_3d_times", r)
        self.assertEqual(r["acgs_3d_times"].shape, (201,))

    def test_read_cells_features_with_waveforms(self):
        n_traces = 50
        agg_path = (
            self.project_path
            / "cells_aggregates"
            / ephysatlas.data.CELLS_AGGREGATES_LABEL
        )
        np.save(
            agg_path / "waveforms.voltage.npy",
            np.zeros((n_traces, 128), dtype=np.float16),
        )
        pd.DataFrame(
            {
                "pid": ["x"] * n_traces,
                "cluster_id": range(n_traces),
                "abs_channel": range(n_traces),
            }
        ).to_parquet(agg_path / "waveforms.table.pqt")
        r = ephysatlas.data.read_cells_features(self.project_path)
        self.assertIn("waveforms", r)
        self.assertEqual(r["waveforms"].shape, (n_traces, 128))
        self.assertIn("df_waveforms", r)

    def test_download_probe_details(self):
        mock_s3 = MagicMock()
        with patch("ephysatlas.data.aws") as mock_aws:
            mock_aws.get_s3_public.return_value = (mock_s3, "test-bucket")
            ephysatlas.data.download_probe_details(
                self.tmp / "dl", project=self.project
            )
        mock_s3.Bucket.assert_called_once_with("test-bucket")
        mock_s3.Bucket.return_value.download_file.assert_called_once()
        args = mock_s3.Bucket.return_value.download_file.call_args[0]
        label = ephysatlas.data.CELLS_AGGREGATES_LABEL
        # versioned with the cells aggregates, on S3 and locally
        self.assertTrue(
            args[0].endswith(f"cells_aggregates/{label}/df_probe_details.pqt")
        )
        self.assertTrue(
            args[1].endswith(
                str(Path("cells_aggregates", label, "df_probe_details.pqt"))
            )
        )

    def test_download_cells_features(self):
        with patch("ephysatlas.data.aws") as mock_aws:
            mock_aws.get_s3_public.return_value = (MagicMock(), "test-bucket")
            mock_aws.s3_download_file.return_value = Path("file1")
            ephysatlas.data.download_cells_features(
                self.tmp / "dl", project=self.project
            )
        # standard files only — no waveform files by default
        calls = mock_aws.s3_download_file.call_args_list
        s3_keys = [c[0][0] for c in calls]
        self.assertEqual(
            mock_aws.s3_download_file.call_count,
            len(ephysatlas.data._CELLS_AGGREGATES_FILES),
        )
        self.assertFalse(any("waveforms.voltage" in k for k in s3_keys))
        self.assertFalse(any("acgs_3d" in k for k in s3_keys))
        label = ephysatlas.data.CELLS_AGGREGATES_LABEL
        self.assertTrue(all(f"cells_aggregates/{label}/" in k for k in s3_keys))

    def test_download_cells_features_acg3d(self):
        with patch("ephysatlas.data.aws") as mock_aws:
            mock_aws.get_s3_public.return_value = (MagicMock(), "test-bucket")
            mock_aws.s3_download_file.return_value = Path("file1")
            ephysatlas.data.download_cells_features(
                self.tmp / "dl", project=self.project, acg3d=True
            )
        s3_keys = [c[0][0] for c in mock_aws.s3_download_file.call_args_list]
        n_expected = len(ephysatlas.data._CELLS_AGGREGATES_FILES) + len(
            ephysatlas.data._ACG3D_FILES
        )
        self.assertEqual(mock_aws.s3_download_file.call_count, n_expected)
        self.assertTrue(any("clusters.acgs_3d.npy" in k for k in s3_keys))
        self.assertTrue(any("acgs_3d.times.npy" in k for k in s3_keys))

    def test_download_cells_features_large_files(self):
        with patch("ephysatlas.data.aws") as mock_aws:
            mock_aws.get_s3_public.return_value = (MagicMock(), "test-bucket")
            mock_aws.s3_download_file.return_value = Path("file1")
            ephysatlas.data.download_cells_features(
                self.tmp / "dl", project=self.project, large_files=True
            )
        s3_keys = [c[0][0] for c in mock_aws.s3_download_file.call_args_list]
        n_expected = len(ephysatlas.data._CELLS_AGGREGATES_FILES) + len(
            ephysatlas.data._WAVEFORMS_FILES
        )
        self.assertEqual(mock_aws.s3_download_file.call_count, n_expected)
        self.assertTrue(any("waveforms.voltage" in k for k in s3_keys))

    def test_download_project_data(self):
        with (
            patch("ephysatlas.data.download_probe_details") as mock_pd,
            patch("ephysatlas.data.download_cells_features") as mock_cf,
        ):
            result = ephysatlas.data.download_project_data(
                self.tmp / "dl", project=self.project
            )
        mock_pd.assert_called_once_with(
            self.tmp / "dl",
            project=self.project,
            overwrite=False,
            label=ephysatlas.data.CELLS_AGGREGATES_LABEL,
        )
        mock_cf.assert_called_once_with(
            self.tmp / "dl",
            project=self.project,
            overwrite=False,
            large_files=False,
            acg3d=False,
            label=ephysatlas.data.CELLS_AGGREGATES_LABEL,
        )
        self.assertEqual(result, self.tmp / "dl" / self.project)

    def test_download_lfp_features(self):
        with patch("ephysatlas.data.aws") as mock_aws:
            mock_aws.get_s3_public.return_value = (MagicMock(), "test-bucket")
            ephysatlas.data.download_lfp_features(self.tmp / "dl", project=self.project)
        s3_key = mock_aws.s3_download_file.call_args[0][0]
        self.assertEqual(
            s3_key,
            f"aggregates/atlas/projects/{self.project}/lfp_aggregates/lf_compressed_v05_a07_default_all.h5",
        )

    def test_download_lfp_features_tiers(self):
        for level, fname in {
            "small": "lf_compressed_v05_a14_small_all.h5",
            "fine": "lf_compressed_v05_a2p5_fine_all.h5",
        }.items():
            with patch("ephysatlas.data.aws") as mock_aws:
                mock_aws.get_s3_public.return_value = (MagicMock(), "test-bucket")
                ephysatlas.data.download_lfp_features(
                    self.tmp / "dl", project=self.project, level=level
                )
            self.assertTrue(mock_aws.s3_download_file.call_args[0][0].endswith(fname))

    def test_lfp_v03_levels_raise(self):
        with self.assertRaisesRegex(ValueError, "'small'"):
            ephysatlas.data.download_lfp_features(
                self.tmp / "dl", project=self.project, level="mild"
            )
        with self.assertRaises(ValueError):
            ephysatlas.data.read_lfp_features(self.project_path, "pid123", level="x")

    def test_read_lfp_features(self):
        with patch("lfpack.LFPackReader") as mock_reader_cls:
            ephysatlas.data.read_lfp_features(self.project_path, "pid123")
        args, kwargs = mock_reader_cls.call_args
        self.assertTrue(str(args[0]).endswith("lf_compressed_v05_a07_default_all.h5"))
        self.assertEqual(kwargs["recording"], "pid123")

    def test_get_s3_is_the_public_bucket(self):
        with patch("ephysatlas.data.aws") as mock_aws:
            ephysatlas.data.get_s3()
        mock_aws.get_s3_public.assert_called_once_with()
        mock_aws.get_s3_from_alyx.assert_not_called()

    def test_download_histology_picks(self):
        with patch("ephysatlas.data.aws") as mock_aws:
            mock_aws.get_s3_public.return_value = (MagicMock(), "test-bucket")
            mock_aws.s3_download_file.return_value = Path("histology_picks.json")
            ephysatlas.data.download_histology_picks(
                self.tmp / "dl", project=self.project
            )
            self.assertEqual(
                mock_aws.s3_download_file.call_args[0][0],
                f"aggregates/atlas/projects/{self.project}/histology_picks.json",
            )
            mock_aws.s3_download_file.return_value = None
            with self.assertRaises(FileNotFoundError):
                ephysatlas.data.download_histology_picks(
                    self.tmp / "dl", project=self.project
                )


class TestHistologyTraces(unittest.TestCase):
    """Published tracks come from S3; Alyx is queried only with a ``one``, and only for the rest."""

    PICKS = [[0, -2000, -100], [0, -2000, -3000]]  # µm

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.published = self.tmp.joinpath("histology_picks.json")
        self.published.write_text(json.dumps({"published": self.PICKS}))

    def tearDown(self):
        self._tmpdir.cleanup()

    def _traces(self, one=None):
        from ephysatlas.alignment.data import HistologyTraces

        return HistologyTraces(cache_path=self.tmp.joinpath("cache.json"), one=one)

    def test_published_and_unpublished_insertions(self):
        one = MagicMock()
        one.alyx.rest.return_value = [{"json": {"xyz_picks": self.PICKS}}]
        with patch(
            "ephysatlas.data.download_histology_picks", return_value=self.published
        ):
            no_account = self._traces()
            self.assertEqual(no_account.picks("published").shape, (2, 3))
            self.assertIsNone(no_account.picks("unpublished"))
            member = self._traces(one=one)
            self.assertEqual(member.picks("published").shape, (2, 3))
            one.alyx.rest.assert_not_called()
            self.assertEqual(member.picks("unpublished").shape, (2, 3))
            one.alyx.rest.assert_called_once()
        # only the insertion fetched from Alyx is cached locally
        cache = json.loads(self.tmp.joinpath("cache.json").read_text())
        self.assertEqual(set(cache), {"published", "unpublished"})


class TestReadFeaturesDenoisedRemap(unittest.TestCase):
    """``read_features_from_disk`` must validate a denoised table that went through
    ``remap_waveform_shape_features`` (#126).

    That remap replaces ModelSpikeFeatures' 6 raw timing/amplitude columns with
    ModelSpikeShapeFeatures' 4 reparametrised ones, so a denoised file written after
    #126 no longer matches ModelRawFeatures. Denoised files written before it (every
    release up to 2026_W38, and the fixtures here) still do, so the schema has to be
    chosen from the columns actually present rather than from ``load_denoised``.
    """

    def setUp(self):
        import shutil

        self.mock_brain_atlas = MagicMock()
        self.mock_brain_atlas.get_labels.return_value = 0
        self.mock_brain_atlas.regions = MagicMock()
        self.mock_brain_atlas.regions.remap.return_value = 0

        self._tmpdir = tempfile.TemporaryDirectory()
        self.path_features = Path(self._tmpdir.name) / "2025_W28"
        shutil.copytree(
            FIXTURE_PATH.joinpath("features", "2025_W28"), self.path_features
        )

    def tearDown(self):
        self._tmpdir.cleanup()

    def _remap_denoised_in_place(self):
        """Rewrite the copied denoised table the way ``denoise_raw_features_data`` now does."""
        import ephysatlas.features

        path = self.path_features / "raw_ephys_features_denoised.pqt"
        df = pd.read_parquet(path)
        df_shape = ephysatlas.features.remap_waveform_shape_features(df)
        spike_cols = list(
            ephysatlas.features.ModelSpikeFeatures.to_schema().columns.keys()
        )
        df = df.drop(columns=[c for c in spike_cols if c in df.columns])
        pd.concat([df, df_shape], axis=1).to_parquet(path)

    def _read(self):
        return ephysatlas.data.read_features_from_disk(
            self.path_features,
            brain_atlas=self.mock_brain_atlas,
            strict=True,
            mappings=[],
        )

    def test_remapped_denoised_table_validates(self):
        self._remap_denoised_in_place()
        df = self._read()
        self.assertIn("spike_width_secs", df.columns)
        self.assertNotIn("peak_time_secs", df.columns)

    def test_pre_remap_denoised_table_still_validates(self):
        df = self._read()
        self.assertIn("peak_time_secs", df.columns)


class TestDownloadVolumes(unittest.TestCase):
    """The encoding and edges volumes resolve their S3 key, finest resolution by default."""

    @staticmethod
    def _s3(keys):
        s3 = MagicMock()
        s3.Bucket.return_value.objects.filter.return_value = [
            MagicMock(key=f"aggregates/atlas/encoding_volumes/ea_active/L/{k}")
            for k in keys
        ]
        return s3

    def _download(self, func, keys, **kwargs):
        with patch("ephysatlas.data.aws") as aws:
            aws.get_s3_public.return_value = (self._s3(keys), "bucket")
            func(Path("local"), label="L", **kwargs)
            return aws.s3_download_file.call_args

    def test_finest_resolution_of_each_family(self):
        keys = [
            "brainwide_ephys_atlas_50um.npz",
            "brainwide_ephys_edges_50um.npz",
            "brainwide_ephys_edges_25um.npz",
        ]
        call = self._download(ephysatlas.data.download_encoding_volume, keys)
        self.assertTrue(call.args[0].endswith("L/brainwide_ephys_atlas_50um.npz"))
        call = self._download(ephysatlas.data.download_edges_volume, keys)
        self.assertTrue(call.args[0].endswith("L/brainwide_ephys_edges_25um.npz"))

    def test_explicit_resolution_and_missing_volume(self):
        call = self._download(ephysatlas.data.download_edges_volume, [], res_um=50)
        self.assertEqual(call.args[1], Path("local/brainwide_ephys_edges_50um.npz"))
        with self.assertRaises(FileNotFoundError):
            self._download(
                ephysatlas.data.download_edges_volume,
                ["brainwide_ephys_atlas_50um.npz"],
            )

    def test_explicit_resolution_missing_on_s3_raises(self):
        # with res_um given there is no listing: the 404 surfaces as None from s3_download_file
        with patch("ephysatlas.data.aws") as aws:
            aws.get_s3_public.return_value = (self._s3([]), "bucket")
            aws.s3_download_file.return_value = None
            with self.assertRaises(FileNotFoundError):
                ephysatlas.data.download_edges_volume(
                    Path("local"), label="L", res_um=25
                )


class TestAlphaOutlierColumns(unittest.TestCase):
    def test_db_alpha_features_are_not_used(self):
        df = pd.DataFrame(
            {"psd_alpha": [-98.0, -99.0], "psd_alpha_csd": [-80.0, -81.0]}
        )
        self.assertEqual(ephysatlas.data.alpha_outlier_columns(df), [])
