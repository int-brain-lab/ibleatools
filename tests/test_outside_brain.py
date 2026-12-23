"""Channels outside the brain (:mod:`ephysatlas.alignment.outside_brain`), on synthetic probes."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ephysatlas.alignment import ephys_only as eo
from ephysatlas.alignment import outside_brain as ob
from ephysatlas.alignment.histology import align_histology


class _HalfSpaceAtlas:
    """Inside the brain below z = 0 (label index 1), void above (index 0)."""

    label = np.array([0, 1])

    @staticmethod
    def _lookup(xyz, mode="raise"):
        return (np.asarray(xyz)[:, 2] < 0).astype(np.int64)


class _FixedDetector:
    def __init__(self, p, info=None):
        self.p = np.asarray(p, dtype=float)
        self.info = dict(info or {})

    def predict(self, recorded_std):
        return self.p


class _IdentityModel:
    """Recorded features are already standardised; no confidence model."""

    def __init__(self, n_features):
        self.features = [f"f{i}" for i in range(n_features)]

    @staticmethod
    def standardize(x):
        return np.asarray(x, dtype=np.float64)

    @staticmethod
    def confidence(recorded, channel_xyz, predicted_std):
        return np.full(len(recorded), np.nan)


def _vertical_trace(n_samples, top_z_um, step_um=10.0):
    z = (top_z_um - np.arange(n_samples) * step_um) * 1e-6
    return np.column_stack([np.zeros(n_samples), np.zeros(n_samples), z])


def _depth_pattern(n):
    """Three features that never repeat along depth (two incommensurate sines and a ramp)."""
    d = np.arange(n, dtype=float)
    return np.column_stack(
        [np.sin(2 * np.pi * d / 60.0), np.sin(2 * np.pi * d / 97.0 + 1.0), d / 100.0]
    )


class TestDetector(unittest.TestCase):
    def test_learns_outside_channels_and_round_trips(self):
        rng = np.random.default_rng(0)
        xs, ys, us = [], [], []
        for _ in range(6):
            k = int(rng.integers(20, 60))
            x = rng.normal(size=(120, 4))
            x[:k] += 3.0  # outside the brain: a shifted feature profile
            y = np.arange(120) < k
            xs.append(x)
            ys.append(y)
            us.append(np.ones(120, bool))
        det = ob.OutsideDetector.fit(xs, ys, us, ["a", "b", "c", "d"])
        p = det.predict(xs[0])
        self.assertGreater(p[ys[0]].mean(), 0.9)
        self.assertLess(p[~ys[0]].mean(), 0.1)
        with tempfile.TemporaryDirectory() as tmp:
            back = ob.OutsideDetector.load(det.save(Path(tmp) / ob.DETECTOR_FILE))
        np.testing.assert_allclose(back.predict(xs[0]), p)
        self.assertEqual(back.info["n_probes"], 6)

    def test_pinned_channels(self):
        xyz = np.zeros((20, 3))
        xyz[:10] = [1e-3, 2e-3, 3e-3]  # ten channels at one point
        xyz[10:, 2] = np.arange(10) * 1e-5
        self.assertTrue(ob.pinned_mask(xyz)[:10].all())
        self.assertFalse(ob.pinned_mask(xyz)[10:].any())


class TestPriors(unittest.TestCase):
    def test_histology_geometry_prior_is_half_at_the_surface(self):
        valid = np.ones(100, bool)
        # tip at sample 500, one sample per channel: channel r sits at sample 500 - (99 - r)
        p = ob.histology_geometry_prior(100, valid, 500, 450, 1.0, 30.0)
        self.assertAlmostEqual(p[49], 0.5)  # channel 49 is on the surface sample
        self.assertTrue(np.all(np.diff(p) < 0))  # top channels most likely outside

    def test_plan_prior_follows_the_planned_surface(self):
        inside = np.r_[np.zeros(30, bool), np.ones(70, bool)]
        p = ob.plan_geometry_prior(inside, 10.0, 300.0)
        self.assertGreater(p[29], 0.5)
        self.assertLess(p[30], 0.5)
        np.testing.assert_allclose(p[29] + p[30], 1.0)

    def test_combine_removes_the_base_rate_and_weights_the_detector(self):
        prior = np.array([0.3, 0.7])
        # a detector at its training base rate carries no evidence once the rate is removed
        np.testing.assert_allclose(
            ob.combine(np.full(2, 0.02), prior, 1.0, 0.02), prior
        )
        np.testing.assert_allclose(ob.combine(np.full(2, 0.9), prior, 0.0), prior)
        lg = ob.logit(prior) + 0.5 * (ob.logit(0.9) - ob.logit(0.02))
        np.testing.assert_allclose(
            ob.combine(np.full(2, 0.9), prior, 0.5, 0.02), ob.sigmoid(lg)
        )

    def test_bin_probability_is_the_mean_log_odds(self):
        p = np.array([0.9, 0.5, 0.1, 0.99])
        pb = ob.bin_probabilities(p, [np.array([0, 2]), np.array([1, 3])])
        self.assertAlmostEqual(pb[0], 0.5)
        self.assertAlmostEqual(pb[1], ob.sigmoid(ob.logit(0.99) / 2))


class TestOutsideCost(unittest.TestCase):
    def test_inside_and_outside_samples(self):
        fc = np.full((2, 5), 4.0)  # median 4 -> feature cost 1 in median units
        inside = np.array([False, True, True, True, False])  # brain from sample 1 to 3
        c = ob.outside_cost(fc, np.array([0.9, 0.1]), inside, n_ext=2, weight=1.0)
        self.assertEqual(c.shape, (2, 7))
        np.testing.assert_allclose(c[0, :3], -np.log(0.9))  # extension + void above
        np.testing.assert_allclose(c[0, 3:6], 1.0 - np.log(0.1))
        np.testing.assert_allclose(c[1, 6], -np.log(0.1))  # below the brain: outside

    def test_below_the_brain_keeps_the_feature_cost(self):
        fc = np.full((2, 5), 4.0)
        inside = np.array([False, True, True, True, False])
        c = ob.outside_cost(
            fc, np.array([0.9, 0.1]), inside, n_ext=2, weight=1.0, outside_below=False
        )
        np.testing.assert_allclose(c[0, :3], -np.log(0.9))  # above the brain: outside
        np.testing.assert_allclose(c[1, 3:], 1.0 - np.log(0.9))  # in and below: inside

    def test_tip_term_only_on_the_deepest_row(self):
        fc = np.ones((3, 100))
        c0 = ob.outside_cost(fc, np.full(3, 0.5), np.ones(100, bool), 0, 0.5)
        c1 = ob.outside_cost(
            fc,
            np.full(3, 0.5),
            np.ones(100, bool),
            0,
            0.5,
            j_tip=50,
            tip_offset_samples=0,
            tip_tolerance_samples=10,
            tip_lambda=10.0,
        )
        np.testing.assert_allclose(c0[:2], c1[:2])
        np.testing.assert_allclose(c1[2, 40:61], c0[2, 40:61])
        self.assertAlmostEqual(c1[2, 70] - c0[2, 70], 10.0 * 10 / 10.0)


class TestHistologyOutside(unittest.TestCase):
    def setUp(self):
        # 120 channels, the top 40 outside the brain; the trace has 100 samples (1 mm) of
        # void above the brain surface and 300 samples of brain below it.
        self.n_out, n_ch = 40, 120
        self.trace = _vertical_trace(400, 995.0)  # sample 100 is the first below z = 0
        self.surface = 100
        pred = np.zeros((400, 3))
        pred[self.surface :] = _depth_pattern(300)
        rec = np.vstack(
            [
                np.full((self.n_out, 3), 5.0),
                pred[self.surface : self.surface + n_ch - self.n_out],
            ]
        )
        self.rec, self.pred = rec, pred
        self.model = _IdentityModel(3)
        p = np.r_[np.full(self.n_out, 0.99), np.full(n_ch - self.n_out, 0.01)]
        self.outside = ob.OutsideBrain(_FixedDetector(p), _HalfSpaceAtlas())

    def test_outside_channels_stay_above_the_brain(self):
        res = align_histology(
            self.model,
            self.rec,
            self.trace,
            predicted_trace_std=self.pred,
            outside_brain=self.outside,
        )
        placed = res.diagnostics["placed_outside"]
        self.assertTrue(placed[: self.n_out].all())
        self.assertFalse(placed[self.n_out :].any())
        n_ext = res.diagnostics["n_extension"]
        j = res.diagnostics["channel_to_trace"][self.n_out :] - n_ext
        expected = self.surface + np.arange(len(j))
        self.assertLessEqual(np.median(np.abs(j - expected)), 1)
        self.assertTrue(np.isnan(res.p_good).all())

    def test_histology_prior_with_the_base_rate_correction(self):
        """With the tip given, the detector is combined with the histology prior after its
        training base rate is taken out; the outside channels still stay above the brain."""
        det = _FixedDetector(self.outside.detector.p, info=dict(outside_fraction=0.02))
        res = align_histology(
            self.model,
            self.rec,
            self.trace,
            predicted_trace_std=self.pred,
            outside_brain=ob.OutsideBrain(det, _HalfSpaceAtlas()),
            tip_xyz=self.trace[
                199
            ],  # the deepest channel lies 200 µm above it, at sample 179
        )
        placed = res.diagnostics["placed_outside"]
        self.assertTrue(placed[: self.n_out].all())
        self.assertFalse(placed[self.n_out :].any())

    def test_base_rate_correction_needs_the_training_fraction(self):
        with self.assertRaises(ValueError):
            align_histology(
                self.model,
                self.rec,
                self.trace,
                predicted_trace_std=self.pred,
                outside_brain=self.outside,  # its detector has no outside_fraction
                tip_xyz=self.trace[199],
            )

    def test_published_method_puts_every_channel_in_the_trace(self):
        res = align_histology(
            self.model, self.rec, self.trace, predicted_trace_std=self.pred
        )
        self.assertEqual(len(res.trace_xyz), len(self.trace))
        self.assertNotIn("placed_outside", res.diagnostics)

    def test_no_outside_evidence_matches_the_published_warp_inside(self):
        """With p ~ 0 everywhere and no tip term, only in-brain samples are used and the warp is
        the published one up to a constant per row."""
        rec = self.pred[self.surface : self.surface + 120]
        ob_none = ob.OutsideBrain(_FixedDetector(np.full(120, 1e-6)), _HalfSpaceAtlas())
        res = align_histology(
            self.model,
            rec,
            self.trace,
            predicted_trace_std=self.pred,
            outside_brain=ob_none,
        )
        ref = align_histology(
            self.model, rec, self.trace, predicted_trace_std=self.pred
        )
        n_ext = res.diagnostics["n_extension"]
        np.testing.assert_array_equal(
            res.diagnostics["channel_to_trace"] - n_ext,
            ref.diagnostics["channel_to_trace"],
        )


class TestEphysOnlyScore(unittest.TestCase):
    def test_outside_bins_cost_only_their_evidence(self):
        xyz = np.stack(
            np.meshgrid(*[np.arange(3) * 200e-6] * 3, indexing="ij"), axis=-1
        ).reshape(-1, 3)
        grid = eo.DenseGrid(xyz, 200.0)
        wg = np.zeros((len(xyz), 2))
        wx = np.array([[1.0, 0.0], [0.0, 2.0]])

        class _NoPrior:
            @staticmethod
            def evaluate(traces, ref):
                return np.zeros(len(traces))

        cfg = eo.ScoreConfig()
        score = eo.ProbeScore(grid, wg, wx, 5.0, 2.0, _NoPrior(), {}, cfg)
        tr = np.array([[[200.0, 200.0, 200.0], [200.0, 200.0, 400.0]]])
        base = score.components(tr)
        p = np.array([0.2, 0.9])
        score.outside = dict(inside=lambda pts: pts[:, 2] < 300.0, p_bin=p, A=0.5)
        comp = score.components(tr)
        t0 = 0.5 * (5.0 + 2) * np.log1p(1.0 / 3.0)
        expected = t0 / 2.0 + 0.5 * -np.log1p(-0.2) + 0.5 * -np.log(0.9)
        self.assertAlmostEqual(float(comp["lik_over_T"][0]), expected)
        self.assertLess(float(comp["lik_sum"][0]), float(base["lik_sum"][0]))
        # a floor adds a fixed cost to each bin outside
        score.outside = dict(score.outside, floor=0.3)
        comp = score.components(tr)
        self.assertAlmostEqual(float(comp["lik_over_T"][0]), expected + 0.3)
        # top_only: a bin below the trajectory's first bin inside keeps the inside cost
        score.outside = dict(score.outside, floor=0.0, top_only=True)
        comp = score.components(tr)
        t1 = 0.5 * (5.0 + 2) * np.log1p(4.0 / 3.0)
        pen = (
            cfg.lambda_out
            * eo.outside_penalty(grid.locate(tr.reshape(-1, 3))[2], cfg)[1]
        )
        expected = (t0 + t1 + pen) / 2.0 + 0.5 * -np.log1p(-0.2) + 0.5 * -np.log1p(-0.9)
        self.assertAlmostEqual(float(comp["lik_over_T"][0]), expected)


if __name__ == "__main__":
    unittest.main()
