"""Exploratory A-123 feedback and A-456 to B-456 offset transfer."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
FEATURES = [f"start_{x}_w" for x in
            ("BACKING_FILM", "DRESSER", "POLISH_TABLE", "DRESSER_TABLE", "MEMBRANE", "PSHEET")]
COMPARE = "results/2026-10-31_전준혁_model_compare.csv"
TABLE = "data/processed/wafer_table.csv"
PREFIX = "2026-12-19_전준혁_"
RATES = (0, 2, 4, 8, 16)
CUTS = (247, 494, 740)
BUDGETS = (0, 1, 2, 4, 8, 16, 32)


def load():
    cols = ["WAFER_ID", "STAGE", "group", "split", "is_outlier", "MRR", "t_start",
            "t_end", "dur_POLISH_s1", "dur_POLISH_s2"] + FEATURES
    w = pd.read_csv(ROOT / TABLE, usecols=cols)
    w = w[w.split.isin(["train", "val"]) & (w.is_outlier == 0)].sort_values("t_start")
    assert w.groupby("group").size().to_dict() == {"A-123":431, "A-456":983, "B-456":987}
    assert not w.duplicated(["WAFER_ID", "STAGE"]).any()
    assert w[FEATURES+["MRR"]].notna().all().all() and (w.t_end >= w.t_start).all()
    return {g: d.reset_index(drop=True) for g, d in w.groupby("group")}


def conversion(groups):
    cv = pd.read_csv(ROOT / COMPARE)
    for g, d in groups.items():
        folds = cv[(cv.model == "xgb+onehot") & (cv.group == g)]
        assert len(folds) == 25
        rmse = folds.rmse.mean()
        mean = d.MRR.mean()
        for ref in [180., (d.dur_POLISH_s1+d.dur_POLISH_s2).median()]:
            yield dict(group=g, model="xgb+onehot", mean_mrr=mean, rmse_fold_mean=rmse,
                       nrmse_pct=100*rmse/mean, reference_s=ref, approx_s=ref*rmse/mean)


def predictors(train, target):
    assert train.t_end.max() < target.t_start.min()
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED)
    rf.fit(train[FEATURES], train.MRR)
    return {"start_RF":rf.predict(target[FEATURES]), "mean":np.full(len(target), train.MRR.mean())}


def metrics(y, p):
    assert (p > 0).all()
    e = y-p
    return dict(n_eval=len(e), mse=np.mean(e**2), mae=np.mean(abs(e)),
                rmse=np.sqrt(np.mean(e**2)), rms_pct=100*np.sqrt(np.mean((y/p-1)**2)))


def transfer(groups):
    a, b = groups["A-456"], groups["B-456"]
    for cut in CUTS:
        target = b.iloc[cut:]
        train = a[a.t_end < target.t_start.iloc[0]]
        y = target.MRR.to_numpy()
        skip = max(BUDGETS)
        assert target.t_end.iloc[:skip].max() < target.t_start.iloc[skip]
        for model, p in predictors(train, target).items():
            for k in BUDGETS:
                bias = (y[:k]-p[:k]).mean() if k else 0.
                yield dict(group="B-456", model=model, fold=cut, n_train=len(train),
                           featureset="start6" if model=="start_RF" else "intercept",
                           k=k, offset=bias, **metrics(y[skip:], p[skip:]+bias))


def replay(y, base, starts, ends, rate, phase, alpha):
    """Labels arrive at completion. Sample positions depend only on run index."""
    mask = np.diff((phase+rate*np.arange(len(y)+1))//100).astype(bool)
    ids = np.flatnonzero(mask)
    ids = ids[np.argsort(ends[ids], kind="stable")]
    state, j = 0., 0
    pred = np.empty(len(y))
    for i, t in enumerate(starts):
        while j < len(ids) and ends[ids[j]] < t:
            k = ids[j]
            state += alpha*(y[k]-base[k]-state)
            j += 1
        pred[i] = base[i]+state
    return pred, mask


def event_metrics(errors, mask, starts, ends, onset):
    # Alarm only on a measured wafer. Recovery is a retrospective scoring metric.
    alerts = mask & (np.abs(errors) > 5)
    hit = np.flatnonzero(alerts & (np.arange(len(mask)) >= onset))
    result = dict(detect_runs=np.nan, recover_runs=np.nan,
                  false_count=alerts[:onset].sum(), pre_count=mask[:onset].sum())
    if len(hit):
        available = np.searchsorted(starts, ends[hit].min(), side="right")
        result["detect_runs"] = available-onset
        for j in range(available+4, len(errors)):
            if np.all(np.abs(errors[j-4:j+1]) <= 5):
                result["recover_runs"] = j+1-onset
                break
    return result


def feedback(d):
    start = d.t_start.iloc[216]
    train = d.iloc[:216].loc[lambda x: x.t_end < start]
    target = d.iloc[216:]
    s, e = target.t_start.to_numpy(), target.t_end.to_numpy()
    n = len(s)
    onset = n//2
    for model, base in predictors(train, target).items():
        for case in ("normal", "step", "drift"):
            y = target.MRR.to_numpy(copy=True)
            if case == "step":
                y[onset:] *= .9
            elif case == "drift":
                y[onset:] *= np.linspace(1., .9, n-onset)
            for rate in RATES:
                for alpha in ((.2, .5) if rate else (.2,)):
                    for phase in range(0, 100 if rate else 1, 2):
                        pred, mask = replay(y, base, s, e, rate, phase, alpha)
                        # Target removal = training mean rate times 180 seconds.
                        time = 180*train.MRR.mean()/pred
                        err = 100*(time*y/(180*train.MRR.mean())-1)
                        ev = event_metrics(err, mask, s, e, onset)
                        if case == "normal":
                            ev.update(detect_runs=np.nan, recover_runs=np.nan)
                        yield dict(group="A-123", model=model, fold=0, n_train=len(train),
                                   featureset="start6" if model=="start_RF" else "intercept",
                                   case=case, rate=rate, alpha=alpha, phase=phase,
                                   measured=mask.sum(), mean_abs_adjust_s=np.abs(time-180).mean(),
                                   post_pct=metrics(y[onset:], pred[onset:])["rms_pct"],
                                   **metrics(y, pred), **ev)


def summarize(rows):
    for keys, d in rows.groupby(["model", "case", "rate", "alpha"]):
        yield dict(zip(["model","case","rate","alpha"], keys),
                   n_phases=len(d), measured_min=d.measured.min(), measured_max=d.measured.max(),
                   post_pct=d.post_pct.mean(), min_pct=d.post_pct.min(), max_pct=d.post_pct.max(),
                   detected=d.detect_runs.count(), recovered=d.recover_runs.count(),
                   median_detect=d.detect_runs.median() if d.detect_runs.count() else np.nan,
                   median_recover=d.recover_runs.median() if d.recover_runs.count() else np.nan,
                   false_pct=100*d.false_count.sum()/d.pre_count.sum() if d.pre_count.sum() else np.nan)


def main(out):
    groups = load()
    runs = pd.DataFrame(feedback(groups["A-123"]))
    outputs = {"S_a123_feedback":runs, "S_ab_offset":pd.DataFrame(transfer(groups)),
               "diagnostics/r2r_summary":pd.DataFrame(summarize(runs)),
               "diagnostics/rmse_seconds":pd.DataFrame(conversion(groups))}
    for key, frame in outputs.items():
        sub, _, name = key.rpartition("/")
        path = out / sub / (PREFIX+name)
        path.parent.mkdir(exist_ok=True, parents=True)
        if any(path.with_suffix(ext).exists() for ext in (".csv",".yaml")):
            raise FileExistsError(path)
        config = dict(script="src/r2r_recalibration.py", input=[TABLE, COMPARE],
                      seed=SEED, scope="exploratory train+val", features=FEATURES,
                      trees=200, min_leaf=5, rates=RATES, alpha=[.2,.5], phase_step=2,
                      cuts=CUTS, k=BUDGETS, onset_index=107, tolerance_pct=5,
                      sustained_runs=5, shock_pct=-10, output=key)
        frame.to_csv(path.with_suffix(".csv"), index=False, float_format="%.9g")
        path.with_suffix(".yaml").write_text(json.dumps(config, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
