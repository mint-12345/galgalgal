"""가상계측 되먹임 R2R (계획 2026-12-22 r2r_vm_plan): 동치와 시간 인과성.

실행: python -m pytest tests/test_r2r_vm.py
"""
import unittest

import numpy as np
import pandas as pd

from src.r2r.controller import run_r2r, run_r2r_vm
from src.r2r.data import load_start10, split_at
from src.r2r.vm_feedback import vm_predictions, with_vm_features


class TestVMController(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.n = 80
        self.starts = np.sort(rng.uniform(0, 800, self.n))
        self.ends = self.starts + rng.uniform(5, 40, self.n)          # 웨이퍼끼리 시간이 겹침
        self.y = 150 + rng.normal(0, 3, self.n)
        self.vm = self.y + rng.normal(1, 2, self.n)
        self.base = np.full(self.n, 150.)

    def run_vm(self, y, vm, alpha_vm=.1, rate=10, phase=10):
        return run_r2r_vm(y, self.base, vm, self.starts, self.ends, rate, phase, .2, alpha_vm,
                          180 * 150.)

    def test_alpha_vm_zero_equals_a(self):
        for rate in (0, 2, 4, 8, 12, 16, 50):
            for phase in (0, 37, 98):
                a = run_r2r(self.y, self.base, self.starts, self.ends, rate, phase, .2, 180 * 150.)
                b = self.run_vm(self.y, self.vm, alpha_vm=0., rate=rate, phase=phase)
                np.testing.assert_array_equal(b.pred.to_numpy(), a.pred.to_numpy())
                np.testing.assert_array_equal(b.removal_err_pct.to_numpy(), a.removal_err_pct.to_numpy())

    def test_unfinished_wafers_do_not_change_current_prediction(self):
        ref = self.run_vm(self.y, self.vm)
        for i in range(self.n):
            future = self.ends >= self.starts[i]                       # i 시작 시점에 아직 안 끝남
            y2, vm2 = self.y.copy(), self.vm.copy()
            y2[future] += 1000.
            vm2[future] -= 500.
            out = self.run_vm(y2, vm2)
            self.assertEqual(out.pred.iloc[i], ref.pred.iloc[i], i)

    def test_unmeasured_labels_never_used(self):
        ref = self.run_vm(self.y, self.vm)
        y2 = self.y.copy()
        y2[~ref.measured.to_numpy()] += 1000.
        np.testing.assert_array_equal(self.run_vm(y2, self.vm).pred, ref.pred)

    def test_bias_tracks_constant_vm_offset(self):
        out = self.run_vm(self.y, self.y + 5., rate=50)
        self.assertAlmostEqual(out.vm_bias.iloc[-1], -5., places=2)     # c → y − VM


class TestVMPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d, cls.feats = with_vm_features(load_start10()["A-123"])
        cls.train, cls.target = split_at(d, 216)
        cls.vm = vm_predictions(cls.train, cls.target, cls.feats)

    def test_feature_set(self):
        self.assertEqual(len(self.feats), 112)
        self.assertNotIn("since_POLISH_TABLE_w", self.feats)
        self.assertIn("dur_POLISH_s1", self.feats)
        self.assertTrue(any(c.startswith("auc_") for c in self.feats))
        self.assertNotIn("MRR", self.feats)

    def test_vm_ignores_target_labels(self):
        np.testing.assert_array_equal(
            vm_predictions(self.train, self.target.assign(MRR=-1.), self.feats), self.vm)

    def test_unfinished_sensors_and_labels_do_not_change_prediction(self):
        tg = self.target
        s, e, y = tg.t_start.to_numpy(), tg.t_end.to_numpy(), tg.MRR.to_numpy(float)
        base = np.full(len(tg), self.train.MRR.mean())
        goal = 180 * base[0]
        ref = run_r2r_vm(y, base, self.vm, s, e, 4, 10, .2, .1, goal)
        for i in (5, 40, 107, 150, 214):
            future = e >= s[i]
            t2 = tg.copy()
            t2.loc[t2.index[future], self.feats] = t2.loc[t2.index[future], self.feats] * 3 + 7
            t2.loc[t2.index[future], "MRR"] = 999.
            vm2 = vm_predictions(self.train, t2, self.feats)
            self.assertFalse(np.allclose(vm2[future], self.vm[future]))   # 변경이 실제로 먹힘
            out = run_r2r_vm(t2.MRR.to_numpy(float), base, vm2, s, e, 4, 10, .2, .1, goal)
            self.assertEqual(out.pred.iloc[i], ref.pred.iloc[i], i)


if __name__ == "__main__":
    unittest.main()
