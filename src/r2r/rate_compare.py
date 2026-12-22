"""③ R2R 계측 비율 비교 본 실험 (A-123). 계획: docs/plans/2026-12-22_김혜연_r2r_rate_plan.md

    python -m src.r2r.rate_compare            # results/<오늘>_김혜연_FV1_r2r_rate_{runs,summary}.csv (+yaml)
    python -m src.r2r.rate_compare --out DIR  # 다른 폴더에 (재현 확인용)

train+val만 쓴다. test·data/locked/는 읽지 않는다. 기존 파일이 있으면 멈춘다.
"""
import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .controller import run_r2r
from .data import (FEATURES_FILE, FEATURES_START10, ROOT, SEED, TABLE, load_start10,
                   split_at)
from .metrics import events, regression, run_events
from .predictors import PREDICTORS, base_predictions
from .scenarios import SCENARIOS

PLAN = "docs/plans/2026-12-22_김혜연_r2r_rate_plan.md"
AUTHOR, TAG, FEATURESET_TAG = "김혜연", "FV1", "features_v1"
N_HEAD, REF_S = 216, 180.
RATES = (0, 2, 4, 8, 16)
ALPHAS = (.2, .5)
PRIMARY_ALPHA = .2
CASES = ("normal", "step", "drift")
MODELS = ("mean", "rf_start6", "xgb_start10", "gp_start10", "gp_start10_sigma")
FEATURESETS = {"mean": "intercept", "rf_start6": "start6", "xgb_start10": "start10",
               "gp_start10": "start10", "gp_start10_sigma": "start10"}
# replacement (계획 5절): 시작값 감소 ≥ 범위의 20%
RESET_FRAC = .20
HEAD = ("BACKING_FILM", "MEMBRANE", "PSHEET")
MAIN_WINDOW, POLISH_MAX = 20, 10
PLANNED_EVENTS = {"head": [13, 120], "dresser": [102]}
# 판정 (계획 7절)
JUDGE_RATES, JUDGE_MIN_PASS, JUDGE_MARGIN = (2, 4, 8, 16), 3, .3
XGB_VERSION = "3.2.0"
MEMO_180 = ("연마 시간 보정량(초)은 목표 180초 기준이다. A-123 실제 두 구간 시간 합의 중앙값은 "
            "약 276초다 (12/19 보고서 1절). 실제 시간으로 환산할 때는 비율로 읽는다.")


# ---------------------------------------------------------------- 리셋 이벤트 (라벨 미사용)
def reset_positions(target, ranges, counter):
    s = target[f"start_{counter}_w"].to_numpy(float)
    return (np.flatnonzero(np.diff(s) < -RESET_FRAC * ranges[counter]) + 1).tolist()


def replacement_events(target, all_wafers):
    rng = {c: all_wafers[f"start_{c}_w"].max() - all_wafers[f"start_{c}_w"].min()
           for c in HEAD + ("DRESSER", "POLISH_TABLE")}
    head = [reset_positions(target, rng, c) for c in HEAD]
    assert head[0] == head[1] == head[2], f"헤드 3종 리셋 위치가 다름: {head}"
    found = {"head": head[0], "dresser": reset_positions(target, rng, "DRESSER")}
    assert found == PLANNED_EVENTS, f"계획 시점 이벤트와 다름: {found}"
    main = sorted((r, kind) for kind, rs in found.items() for r in rs)
    n = len(target)
    windows = []
    for i, (r, kind) in enumerate(main):
        nxt = main[i + 1][0] if i + 1 < len(main) else n
        windows.append(dict(event=f"{kind}_{r}", start=r, stop=min(r + MAIN_WINDOW, nxt, n)))
    pt = reset_positions(target, rng, "POLISH_TABLE")
    pt_windows = [(r, min(pt[i + 1] if i + 1 < len(pt) else n, r + POLISH_MAX, n))
                  for i, r in enumerate(pt)]
    return windows, pt, pt_windows


# ---------------------------------------------------------------- 실행
def base_all(train, target):
    out, info = {}, {}
    for name in ("mean", "rf_start6", "xgb_start10"):
        out[name] = (base_predictions(name, train, target), None)
    gp = PREDICTORS["gp_start10"]()
    p = base_predictions(gp, train, target)
    out["gp_start10"] = (p, None)
    out["gp_start10_sigma"] = (p, (gp.sd_, gp.sd_ref_))
    info["gp"] = dict(kernel=str(gp.model_.kernel_), n_warnings=gp.n_warnings_,
                      sd_ref=gp.sd_ref_, sd_target_min=float(gp.sd_.min()),
                      sd_target_median=float(np.median(gp.sd_)), sd_target_max=float(gp.sd_.max()))
    return out, info


def run_all(groups):
    d = groups["A-123"]
    train, target = split_at(d, N_HEAD)
    assert len(train) == N_HEAD and len(target) == 215
    s, e = target.t_start.to_numpy(), target.t_end.to_numpy()
    n = len(s)
    onset = n // 2
    goal = REF_S * train.MRR.mean()
    bases, info = base_all(train, target)
    all_wafers = pd.concat(groups.values())
    windows, pt, pt_windows = replacement_events(target, all_wafers)
    info.update(onset=onset, n_train=len(train), n_eval=n, goal=goal, events=windows,
                polish_resets=pt, polish_windows=pt_windows)
    rows = []
    for model in MODELS:
        base, sig = bases[model]
        kw = {} if sig is None else dict(sigma=sig[0], sigma_ref=sig[1])
        common = dict(group="A-123", model=model, featureset=FEATURESETS[model], fold=0,
                      n_train=len(train))
        for case in CASES:
            y = SCENARIOS[case](target.MRR.to_numpy(), onset)
            for rate in RATES:
                for alpha in (ALPHAS if rate else (PRIMARY_ALPHA,)):
                    for phase in range(0, 100 if rate else 1, 2):
                        run = run_r2r(y, base, s, e, rate, phase, alpha, goal, **kw)
                        adj = np.abs(run.time_s.to_numpy() - REF_S)
                        ev = run_events(run, onset)
                        if case == "normal":
                            ev.update(detect_runs=np.nan, recover_runs=np.nan)
                        rows.append(dict(
                            common, case=case, event="", win_start=onset, win_stop=n,
                            rate=rate, alpha=alpha, phase=phase, measured=int(run.measured.sum()),
                            **regression(run.y, run.pred),
                            post_pct=regression(run.y[onset:], run.pred[onset:])["rms_pct"],
                            mean_abs_adjust_s=adj.mean(), post_abs_adjust_s=adj[onset:].mean(),
                            **ev))
                        if case == "normal":
                            rows += replacement_rows(run, adj, windows, pt_windows, common,
                                                     rate, alpha, phase)
    return pd.DataFrame(rows), info


def replacement_rows(run, adj, windows, pt_windows, common, rate, alpha, phase):
    out = []
    err = run.removal_err_pct.to_numpy()
    m, st, en = run.measured.to_numpy(), run.start.to_numpy(), run.end.to_numpy()
    for w in windows:
        a, b = w["start"], w["stop"]
        ev = events(err[:b], m[:b], st[:b], en[:b], a)          # 경보·복귀는 구간 안에서만
        reg = regression(run.y[a:b], run.pred[a:b])
        out.append(dict(common, case="replacement", event=w["event"], win_start=a, win_stop=b,
                        rate=rate, alpha=alpha, phase=phase, measured=int(m[a:b].sum()),
                        n_eval=b - a, mse=reg["mse"], mae=reg["mae"], rmse=reg["rmse"],
                        rms_pct=reg["rms_pct"], post_pct=reg["rms_pct"],
                        mean_abs_adjust_s=adj[a:b].mean(), post_abs_adjust_s=adj[a:b].mean(),
                        detect_runs=ev["detect_runs"], recover_runs=ev["recover_runs"],
                        false_count=np.nan, pre_count=np.nan))
    idx = np.concatenate([np.arange(a, b) for a, b in pt_windows])
    reg = regression(run.y[idx], run.pred[idx])
    out.append(dict(common, case="replacement", event="polish_table_pooled",
                    win_start=-1, win_stop=-1, rate=rate, alpha=alpha, phase=phase,
                    measured=int(m[idx].sum()), n_eval=len(idx), mse=reg["mse"], mae=reg["mae"],
                    rmse=reg["rmse"], rms_pct=reg["rms_pct"], post_pct=reg["rms_pct"],
                    mean_abs_adjust_s=adj[idx].mean(), post_abs_adjust_s=adj[idx].mean(),
                    detect_runs=np.nan, recover_runs=np.nan, false_count=np.nan, pre_count=np.nan))
    return out


# ---------------------------------------------------------------- 요약·판정
def summarize(runs):
    keys = ["group", "model", "featureset", "case", "event", "rate", "alpha"]
    for k, d in runs.groupby(keys, sort=False):
        rec = dict(zip(keys, k), row_type="summary", fold=0, n_train=d.n_train.iloc[0],
                   n_eval=d.n_eval.iloc[0], n_phases=len(d),
                   measured_min=d.measured.min(), measured_max=d.measured.max(),
                   mse=d.mse.mean(), mae=d.mae.mean(), rmse=d.rmse.mean(),
                   post_pct=d.post_pct.mean(), post_pct_min=d.post_pct.min(),
                   post_pct_max=d.post_pct.max(), post_pct_median=d.post_pct.median(),
                   detected=d.detect_runs.count(), recovered=d.recover_runs.count(),
                   median_detect=d.detect_runs.median(), median_recover=d.recover_runs.median(),
                   false_pct=(100 * d.false_count.sum() / d.pre_count.sum()
                              if d.pre_count.sum() else np.nan),
                   mean_abs_adjust_s=d.mean_abs_adjust_s.mean(),
                   post_abs_adjust_s=d.post_abs_adjust_s.mean())
        yield rec


def judge(summary):
    s = summary[(summary.case == "step") & (summary.alpha == PRIMARY_ALPHA)].set_index(["model", "rate"])
    rows, any_pass = [], False
    for model in MODELS[1:]:
        diffs = {r: s.loc[(model, r), "post_pct"] - s.loc[("mean", r), "post_pct"] for r in JUDGE_RATES}
        n_pass = sum(v <= -JUDGE_MARGIN for v in diffs.values())
        passed = n_pass >= JUDGE_MIN_PASS
        any_pass |= passed
        rows.append(dict(row_type="judgment", group="A-123", model=model,
                         featureset=FEATURESETS[model], case="step", alpha=PRIMARY_ALPHA,
                         judge_diffs=",".join(f"{r}:{diffs[r]:+.4f}" for r in JUDGE_RATES),
                         judge_n_pass=n_pass, judge_passed=passed,
                         verdict="예측기가 계측 빈도 효과를 넘어선다" if passed else "기준 미달"))
    rows.append(dict(row_type="judgment", group="A-123", model="(전체)", case="step",
                     alpha=PRIMARY_ALPHA, judge_passed=any_pass,
                     verdict=("예측기가 계측 빈도 효과를 넘어선다 (통과 예측기 있음)" if any_pass
                              else "계측 빈도가 성능을 좌우한다")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 기록
def sha256(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def git_state():
    run = lambda *a: subprocess.run(["git", "-c", "core.quotepath=false", *a], cwd=ROOT,
                                    capture_output=True, encoding="utf-8").stdout
    return dict(commit=run("rev-parse", "HEAD").strip(),
                branch=run("rev-parse", "--abbrev-ref", "HEAD").strip(),
                uncommitted_files=len([l for l in run("status", "--porcelain").splitlines() if l]))


def versions():
    import sklearn, xgboost
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                scikit_learn=sklearn.__version__, xgboost=xgboost.__version__,
                os=platform.platform())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    args = ap.parse_args()
    import xgboost
    if xgboost.__version__ != XGB_VERSION:
        sys.exit(f"xgboost {xgboost.__version__}: {XGB_VERSION}가 필요하다 (계획 10절)")
    stem = f"{args.date}_{AUTHOR}_{TAG}_r2r_rate"
    paths = {k: args.out / f"{stem}_{k}" for k in ("runs", "summary")}
    for p in paths.values():
        for ext in (".csv", ".yaml"):
            if p.with_suffix(ext).exists():
                sys.exit(f"이미 있음, 덮어쓰지 않는다: {p.with_suffix(ext)}")
    git = git_state()
    t0 = time.time()
    print("실행 시작", flush=True)
    runs, info = run_all(load_start10())
    summary = pd.DataFrame(summarize(runs))
    judgment = judge(summary)
    summary_all = pd.concat([summary, judgment], ignore_index=True)
    runtime = round(time.time() - t0, 1)
    print(f"완료 {runtime}초, runs {len(runs)}행", flush=True)
    config = dict(
        plan=PLAN, author=AUTHOR, tag=TAG, featureset_source=FEATURESET_TAG, run_date=args.date,
        script="src/r2r/rate_compare.py", command="python -m src.r2r.rate_compare",
        git=git, environment=versions(), runtime_sec=runtime, seed=SEED, n_jobs_xgb=2,
        inputs={TABLE: sha256(TABLE), FEATURES_FILE: sha256(FEATURES_FILE)},
        scope="A-123 train+val, 이상치 제외. test·data/locked/ 미사용. 사후 탐색 (preregistration 판정 무관)",
        split=dict(n_head=N_HEAD, n_train=info["n_train"], n_eval=info["n_eval"], onset=info["onset"]),
        rates=RATES, alphas=ALPHAS, primary_alpha=PRIMARY_ALPHA, phase_step=2, n_phases=50,
        target="180초 × 학습 평균 MRR", goal=info["goal"], tolerance_pct=5, sustained_runs=5,
        models=dict(mean="학습 평균", rf_start6="RF 200, min_leaf 5, start 6",
                    xgb_start10="XGBoost 3.2 고정 설정, n_jobs 2, start10, NaN 그대로",
                    gp_start10="Constant×RBF(ARD)+White, normalize_y, restarts 5, start10 중앙값 대치·표준화(학습 기준)",
                    gp_start10_sigma="gp_start10 예측 + α_k = clip(α·σ_ref²/σ_k², 0, 1)"),
        start10=FEATURES_START10, gp=info["gp"],
        scenarios=dict(step="onset부터 ×0.9", drift="onset 1.0 → 마지막 0.9 선형",
                       replacement="normal 실행을 리셋 직후 구간으로 잘라 평가"),
        replacement=dict(rule=f"평가 구간 A-123 연속 start 감소 ≥ 범위의 {RESET_FRAC:.0%}",
                         events=info["events"], polish_table_resets=info["polish_resets"],
                         polish_table_windows=info["polish_windows"],
                         note="이벤트 3건, 통계 없이 사례별 기술. dresser_102는 head_120 때문에 18장으로 잘림"),
        judgment=dict(case="step", alpha=PRIMARY_ALPHA, rates=JUDGE_RATES, min_pass=JUDGE_MIN_PASS,
                      margin_pctp=JUDGE_MARGIN, result=judgment.iloc[-1].verdict),
        memo_adjust_seconds=MEMO_180)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, frame in (("runs", runs), ("summary", summary_all)):
        frame.to_csv(paths[key].with_suffix(".csv"), index=False, float_format="%.9g")
        cfg = dict(config, this_file=paths[key].with_suffix(".csv").name, rows=len(frame))
        paths[key].with_suffix(".yaml").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(judgment[["model", "judge_diffs", "judge_n_pass", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
