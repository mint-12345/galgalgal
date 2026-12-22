"""④ A→B 재보정 (계획 2026-12-22 transfer_ab_plan): 시간 인과성, 미공개 라벨 불변, 12/19 재현.

실행: python -m pytest tests/test_transfer_ab.py
"""
import unittest

import numpy as np
import pandas as pd

import src.r2r_recalibration as orig
from src.r2r.transfer_ab import (CUTS, KS, ROLLING_CUTS, cut_rows, eval_start, load_ab, predict_cut,
                                 train_sets)


class TestTransferAB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b, cls.pool = load_ab()

    def test_pool_and_sizes(self):
        self.assertEqual(len(self.pool), 106)
        self.assertEqual((len(self.a), len(self.b)), (983, 987))

    def test_training_wafers_end_before_cut(self):
        for cut in CUTS + ROLLING_CUTS:
            train_a, b_past, target = train_sets(self.a, self.b, cut)
            t0 = target.t_start.iloc[0]
            self.assertTrue((train_a.t_end < t0).all() and len(train_a) > 0)
            self.assertTrue((b_past.t_end < t0).all() and len(b_past) > 0)
            self.assertTrue(set(zip(b_past.WAFER_ID, b_past.STAGE)).isdisjoint(
                zip(target.WAFER_ID, target.STAGE)))

    def test_eval_start_after_revealed(self):
        for cut in CUTS + ROLLING_CUTS:
            t = self.b.iloc[cut:]
            s = eval_start(t)
            self.assertGreater(t.t_start.iloc[s], t.t_end.iloc[:32].max())
            if cut in CUTS:
                self.assertEqual(s, 32)

    def test_unrevealed_b_labels_do_not_change_predictions(self):
        cut = CUTS[1]
        ks = (0, 4, 16)
        ref, _, _ = predict_cut(self.a, self.b, cut, self.pool, ks=ks)
        for k in ks:
            b2 = self.b.copy()
            idx = b2.index[cut + k:]                               # 공개하지 않은 대상 B
            b2.loc[idx, "MRR"] = b2.loc[idx, "MRR"] * 3 + 50
            t0 = b2.t_start.iloc[cut]
            late = b2.index[:cut][b2.t_end.iloc[:cut].to_numpy() >= t0]   # 전환점 전 시작, 아직 안 끝남
            b2.loc[late, "MRR"] = -1.
            out, _, _ = predict_cut(self.a, b2, cut, self.pool, ks=(k,))
            for key, p in out.items():
                if key[1] == k or key[1] is None or key == ("a_mean", 0):
                    np.testing.assert_array_equal(p, ref[key], err_msg=str(key))

    def test_rf6_aux_matches_1219(self):
        new = pd.DataFrame([r for c in CUTS for r in cut_rows(self.a, self.b, c, self.pool, ("aux",))])
        new = new[(new.row_type == "rmse") & (new.model == "rf6")].sort_values(["fold", "k"])
        old = pd.DataFrame(orig.transfer(orig.load()))
        old = old[old.model == "start_RF"].sort_values(["fold", "k"])
        self.assertEqual(len(new), len(old))
        self.assertEqual(new.k.astype(int).tolist(), old.k.tolist())
        self.assertEqual(new.fold.tolist(), old.fold.tolist())
        for col in ("n_train", "n_eval"):
            self.assertEqual(new[col].astype(int).tolist(), old[col].tolist(), col)
        for col in ("mse", "mae", "rmse", "rms_pct", "offset"):
            np.testing.assert_allclose(new[col].to_numpy(float), old[col].to_numpy(float),
                                       rtol=1e-10, atol=1e-12, err_msg=col)


if __name__ == "__main__":
    unittest.main()
