"""src/r2r 공통 뼈대: 12/19 재현과 시간 인과성.

실행: python -m pytest tests/test_r2r_core.py  (또는 python -m unittest tests.test_r2r_core)
"""
import unittest

import numpy as np
import pandas as pd

import src.r2r_recalibration as orig
from src.r2r.controller import measurement_mask, run_r2r
from src.r2r.data import FEATURES_START10, load, load_start10, split_at
from src.r2r.metrics import events, regression
from src.r2r.predictors import Predictor, base_predictions
from src.r2r.repro_1219 import a123_feedback, compare
from src.r2r.scenarios import SCENARIOS


class TestReproduce1219(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = load()
        cls.new = a123_feedback(cls.groups)
        cls.orig = pd.DataFrame(orig.feedback(orig.load()["A-123"]))

    def test_rows_match_original(self):
        ok, diff = compare(self.new, self.orig, rtol=1e-10, atol=1e-12)
        self.assertTrue(ok, diff)

    def test_report_summary_values(self):
        s = pd.DataFrame(orig.summarize(self.new)).set_index(["model", "case", "rate", "alpha"])
        step = s.xs(("step", .2), level=("case", "alpha"))
        # 2026-12-19 보고서 3절 표 (EWMA 0.2, 급락)
        self.assertEqual(round(step.loc[("start_RF", 8), "post_pct"], 2), 5.99)
        self.assertEqual(round(step.loc[("mean", 8), "post_pct"], 2), 5.93)
        rf = step.loc["start_RF"]
        self.assertEqual(rf.loc[[2, 4, 8, 16], "median_detect"].tolist(), [30, 15, 8, 4])
        self.assertEqual(rf.loc[[2, 4, 8, 16], "recovered"].tolist(), [0, 32, 50, 50])


class TestCausality(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.n = 60
        self.starts = np.sort(rng.uniform(0, 600, self.n))
        self.ends = self.starts + rng.uniform(5, 40, self.n)       # 웨이퍼끼리 시간이 겹침
        self.y = 150 + rng.normal(0, 3, self.n)
        self.base = np.full(self.n, 150.)

    def run_(self, y, **kw):
        kw = dict(rate=25, phase=10, alpha=.3) | kw
        return run_r2r(y, self.base, self.starts, self.ends, target=180 * 150., **kw)

    def test_prediction_uses_only_finished_measured_labels(self):
        ref = self.run_(self.y)
        for i in range(self.n):
            future = self.ends >= self.starts[i]                    # i 시작 시점에 아직 안 끝남
            unmeasured = ~ref.measured.to_numpy()
            y2 = self.y.copy()
            y2[future | unmeasured] += 1000.
            out = self.run_(y2)
            self.assertEqual(out.pred.iloc[i], ref.pred.iloc[i], i)

    def test_labels_used_counts_only_finished(self):
        ref = self.run_(self.y)
        m = ref.measured.to_numpy()
        for i in range(self.n):
            self.assertEqual(ref.n_labels_used.iloc[i], int((m & (self.ends < self.starts[i])).sum()))

    def test_no_control_is_base(self):
        out = self.run_(self.y, rate=0, phase=0)
        self.assertFalse(out.measured.any())
        np.testing.assert_array_equal(out.pred, self.base)

    def test_sigma_requires_ref(self):
        with self.assertRaises(AssertionError):
            self.run_(self.y, sigma=np.ones(self.n))

    def test_sigma_equal_ref_is_plain_ewma(self):
        a = self.run_(self.y)
        b = self.run_(self.y, sigma=np.full(self.n, 2.), sigma_ref=2.)
        np.testing.assert_allclose(b.pred, a.pred, rtol=1e-12)

    def test_sigma_large_ignores_measurement(self):
        out = self.run_(self.y, sigma=np.full(self.n, 1e6), sigma_ref=1.)
        np.testing.assert_allclose(out.pred, self.base, atol=1e-6)

    def test_sigma_causal(self):
        sig = np.linspace(1, 3, self.n)
        ref = self.run_(self.y, sigma=sig, sigma_ref=2.)
        for i in range(0, self.n, 7):
            y2 = self.y.copy()
            y2[(self.ends >= self.starts[i]) | ~ref.measured.to_numpy()] += 1000.
            self.assertEqual(self.run_(y2, sigma=sig, sigma_ref=2.).pred.iloc[i], ref.pred.iloc[i])

    def test_custom_mask_equals_rate_mask(self):
        m = measurement_mask(self.n, 25, 10)
        a, b = self.run_(self.y), self.run_(self.y, mask=m)
        pd.testing.assert_frame_equal(a, b)

    def test_predictor_rejects_overlapping_train(self):
        d = load_start10()["A-123"]
        train, target = split_at(d, 216)
        bad = pd.concat([train, target.iloc[:1]])                  # 대상 첫 웨이퍼가 학습에 섞임
        for p in ("mean", "rf_start6", "xgb_start10", "gp_start10"):
            with self.assertRaises(AssertionError):
                base_predictions(p, bad, target)

    def test_predictor_never_sees_target_labels(self):
        d = load()["A-123"]
        train, target = split_at(d, 216)
        t2 = target.copy()
        t2["MRR"] = -1.

        class Spy(Predictor):
            def fit(self, tr):
                self.seen = set(zip(tr.WAFER_ID, tr.STAGE)); return self
            def predict(self, tg):
                return np.full(len(tg), 1.)
        spy = Spy()
        base_predictions(spy, train, t2)
        self.assertFalse(spy.seen & set(zip(target.WAFER_ID, target.STAGE)))


class TestStart10(unittest.TestCase):
    def test_merge_keeps_rows_and_inputs_are_start_time(self):
        a, b = load(), load_start10()
        for g in a:
            self.assertEqual(len(a[g]), len(b[g]))
            pd.testing.assert_frame_equal(a[g], b[g][a[g].columns])
        self.assertEqual(len(FEATURES_START10), 10)
        self.assertNotIn("since_POLISH_TABLE_w", FEATURES_START10)
        self.assertTrue(all(c.startswith(("start_", "since_")) for c in FEATURES_START10))

    def test_new_predictors_ignore_target_labels(self):
        train, target = split_at(load_start10()["A-123"], 216)
        t2 = target.assign(MRR=-1.)
        for p in ("xgb_start10", "gp_start10"):
            np.testing.assert_array_equal(base_predictions(p, train, target),
                                          base_predictions(p, train, t2))


class TestScenariosAndMetrics(unittest.TestCase):
    def test_scenarios_match_1219(self):
        y = np.linspace(140, 160, 20)
        np.testing.assert_array_equal(SCENARIOS["normal"](y, 10), y)
        s = y.copy(); s[10:] *= .9
        np.testing.assert_array_equal(SCENARIOS["step"](y, 10), s)
        d = y.copy(); d[10:] *= np.linspace(1., .9, 10)
        np.testing.assert_array_equal(SCENARIOS["drift"](y, 10), d)
        self.assertEqual(y[0], 140)                                 # 원본 불변

    def test_events_match_1219(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            n = 40
            s = np.sort(rng.uniform(0, 100, n)); e = s + rng.uniform(.1, 8, n)
            err = rng.normal(0, 5, n); m = rng.random(n) < .3; onset = int(rng.integers(5, 30))
            a, b = events(err, m, s, e, onset), orig.event_metrics(err, m, s, e, onset)
            for k in a:
                np.testing.assert_equal(a[k], b[k])

    def test_regression_match_1219(self):
        y, p = np.array([100., 110, 90]), np.array([105., 100, 95])
        self.assertEqual(regression(y, p), orig.metrics(y, p))


if __name__ == "__main__":
    unittest.main()
