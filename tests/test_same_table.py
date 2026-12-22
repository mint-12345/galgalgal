"""같은 테이블 과거 모델 (계획 2026-12-22 same_table_plan): 미공개·미래 라벨 불변, rf_bpast 재현.

실행: python -m pytest tests/test_same_table.py
"""
import unittest

import numpy as np
import pandas as pd

from src.r2r.data import ROOT
from src.r2r.same_table import cuts_for, load_tables, predict, revealed_past

ROLLING = "results/2026-12-22_김혜연_FV1_transfer_ab_rolling.csv"


class TestSameTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables, cls.pool = load_tables()

    def test_cuts(self):
        for d in self.tables.values():
            c = cuts_for(len(d))
            self.assertEqual((c[0] + 1, c[-1] + 1, len(c)), (248, 848, 13))

    def test_revealed_are_past_and_finished(self):
        for d in self.tables.values():
            for cut in cuts_for(len(d))[::4]:
                for rate in (4, 100):
                    rev = revealed_past(d, cut, rate, 30)
                    self.assertTrue((rev.index < cut).all())
                    self.assertTrue((rev.t_end < d.t_start.iloc[cut]).all())

    def test_future_and_unrevealed_labels_do_not_change_predictions(self):
        d = self.tables["B-456"]
        cut, rate, phase = 497, 8, 30
        ref, _, rev = predict(d, cut, rate, phase, self.pool)
        d2 = d.copy()
        hidden = ~d2.index.isin(rev.index)                  # 시작점 이후 + 공개되지 않은 과거
        d2.loc[hidden, "MRR"] = d2.loc[hidden, "MRR"] * 3 + 40
        out, _, rev2 = predict(d2, cut, rate, phase, self.pool)
        self.assertTrue(rev2.index.equals(rev.index))
        for m in ref:
            np.testing.assert_array_equal(out[m], ref[m], err_msg=m)

    def test_b_100pct_equals_rolling_rf_bpast(self):
        from src.r2r.metrics import regression
        from src.r2r.transfer_ab import MAIN_N, eval_start
        old = pd.read_csv(ROOT / ROLLING)
        old = old[(old.row_type == "rmse") & (old.model == "rf_bpast")].set_index("fold")
        from src.r2r.transfer_ab import predict_cut
        d = self.tables["B-456"]
        a = self.tables["A-456"]
        for cut in cuts_for(len(d)):
            preds, target, rev = predict(d, cut, 100, 0, self.pool)
            s = eval_start(target)
            y = target.MRR.to_numpy(float)[s:s + MAIN_N]
            reg = regression(y, preds["past_model"][s:s + MAIN_N])
            self.assertEqual(len(rev), old.loc[cut, "n_train"])
            # 커밋된 rolling csv는 유효숫자 9자리(%.9g)로 저장돼 있다
            np.testing.assert_allclose(reg["rmse"], old.loc[cut, "rmse"], rtol=5e-9, err_msg=str(cut))
            if cut in (247, 497, 847):                        # transfer_ab 재계산과는 rtol 1e-10
                ref = predict_cut(a, d, cut, self.pool, ks=(0,))[0][("rf_bpast", None)]
                np.testing.assert_allclose(preds["past_model"], ref, rtol=1e-10, err_msg=str(cut))


if __name__ == "__main__":
    unittest.main()
