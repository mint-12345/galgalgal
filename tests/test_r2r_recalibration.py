import unittest
import numpy as np
from src.r2r_recalibration import replay, event_metrics, metrics, load, transfer, feedback


class TestReplay(unittest.TestCase):
    def test_delayed_readings_and_unsampled_values(self):
        s = np.arange(6)
        p = np.full(6, 10.)
        y = np.arange(6)+10.
        r, mask = replay(y, p, s, s+1, 50, 0, 1.)
        assert mask.tolist() == [False, True]*3
        np.testing.assert_allclose(r, [10,10,10,11,11,13])
        y[~mask] += 1000
        np.testing.assert_allclose(replay(y, p, s, s+1, 50, 0, 1.)[0], r)


    def test_no_measurements(self):
        s = np.arange(10)
        base = np.full(10, 100.)
        r, mask = replay(base*.9, base, s, s+1, 0, 0, .2)
        assert np.isclose(metrics(base*.9, r)["rms_pct"], 10)
        assert np.isnan(event_metrics(r, mask, s, s+1, 2)["detect_runs"])


    def test_confirmation_after_five_runs(self):
        s = np.arange(10)
        errors = np.zeros(10)
        errors[3] = -10
        result = event_metrics(errors, np.ones(10, bool), s, s+.5, 3)
        assert result["detect_runs"] == 1 and result["recover_runs"] == 6


    def test_equal_windows(self):
        groups = load()
        rows = list(transfer(groups))
        assert len(rows) == 42
        assert all(x["n_eval"] == 987-x["fold"]-32 for x in rows)
        runs = list(feedback(groups["A-123"]))
        assert len(runs) == 2406
        assert all(x["n_eval"] == 215 for x in runs)
        assert all(abs(x["measured"]-215*x["rate"]/100) < 1 for x in runs)
