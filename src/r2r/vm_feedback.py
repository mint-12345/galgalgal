"""R2R 가상계측 되먹임 비교 (A-123, 탐색). 계획: docs/plans/2026-12-22_김혜연_r2r_vm_plan.md

    python -m src.r2r.vm_feedback            # results/<오늘>_김혜연_FV1_r2r_vm_{runs,summary}.csv (+yaml)
    python -m src.r2r.vm_feedback --out DIR  # 다른 폴더에 (재현 확인용)

(a) 평균+EWMA = run_r2r(base=학습 평균), (b) 평균+EWMA+VM = run_r2r_vm(같은 base, VM = XGBoost).
train+val만 쓴다. test·data/locked/는 읽지 않는다. 기존 파일이 있으면 멈춘다.
"""
import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .controller import run_r2r, run_r2r_vm
from .data import FEATURES_FILE, ROOT, SEED, TABLE, load_start10, split_at
from .metrics import regression
from .predictors import XGBStart10, assert_causal, base_predictions
from .rate_compare import XGB_VERSION, git_state, replacement_events, sha256, versions

PLAN = "docs/plans/2026-12-22_김혜연_r2r_vm_plan.md"
AUTHOR, TAG = "김혜연", "FV1"
N_HEAD, REF_S = 216, 180.
RATES = (0, 2, 4, 8, 12, 16)
ALPHA, ALPHA_C = .2, .2
ALPHA_VMS = (.1, .2)
PRIMARY_ALPHA_VM = .1
EVENTS = ("head_13", "dresser_102", "head_120")
# 판정 (계획): 4%, α_vm 0.1, 위상 평균
JUDGE_RATE, JUDGE_MARGIN, JUDGE_MIN_EVENTS, NORMAL_TOL = 4, .3, 2, .1
VM_EXCLUDE = ["since_POLISH_TABLE_w"]       # 리셋 누락 오류 열 (#24)
KEYS = ["WAFER_ID", "STAGE"]


# ---------------------------------------------------------------- 가상계측
def vm_columns(path=FEATURES_FILE):
    cols = pd.read_csv(ROOT / path, nrows=0).columns
    feats = [c for c in cols if c not in KEYS + ["group"] + VM_EXCLUDE]
    assert len(feats) == 112, len(feats)
    return feats


def with_vm_features(d, path=FEATURES_FILE):
    """d에 features_v1 112개를 키로 병합. 행 순서·개수 보존."""
    feats = vm_columns(path)
    f = pd.read_csv(ROOT / path, usecols=KEYS + feats)
    assert not f.duplicated(KEYS).any()
    m = d.drop(columns=[c for c in feats if c in d.columns]).merge(
        f, on=KEYS, how="left", validate="one_to_one")
    assert len(m) == len(d) and (m.t_start.to_numpy() == d.t_start.to_numpy()).all()
    return m, feats


class VMXGB(XGBStart10):
    """가상계측: 팀 3.2 고정 설정 XGBoost, features_v1 112개 (연마 중 센서값 포함). NaN 그대로."""
    name, featureset = "vm_xgb_fv1", "features_v1"

    def __init__(self, features):
        self.features = list(features)


def vm_predictions(train, target, features):
    """인과성 assert 후 VM 예측. 학습은 train(앞 216장)으로 한 번."""
    assert_causal(train, target)
    return base_predictions(VMXGB(features), train, target)


# ---------------------------------------------------------------- 실행
def segments(windows, n):
    return [("normal", 0, n)] + [(w["event"], w["start"], w["stop"]) for w in windows]


def rows_for(run, segs, common):
    adj = np.abs(run.time_s.to_numpy() - REF_S)
    m = run.measured.to_numpy()
    for name, a, b in segs:
        reg = regression(run.y[a:b], run.pred[a:b])
        yield dict(common, case="normal" if name == "normal" else "replacement", event=name,
                   win_start=a, win_stop=b, measured=int(m[a:b].sum()), n_eval=b - a,
                   mse=reg["mse"], mae=reg["mae"], rmse=reg["rmse"], rms_pct=reg["rms_pct"],
                   mean_abs_adjust_s=adj[a:b].mean())


def run_all(groups):
    d, feats = with_vm_features(groups["A-123"])
    train, target = split_at(d, N_HEAD)
    assert len(train) == N_HEAD and len(target) == 215
    s, e = target.t_start.to_numpy(), target.t_end.to_numpy()
    y = target.MRR.to_numpy(float)
    n = len(y)
    goal = REF_S * train.MRR.mean()
    base = base_predictions("mean", train, target)
    vm = vm_predictions(train, target, feats)
    windows, _, _ = replacement_events(target, pd.concat(groups.values()))
    assert [w["event"] for w in windows] == list(EVENTS)
    segs = segments(windows, n)
    acc = dict(vm_rmse=float(np.sqrt(np.mean((y - vm) ** 2))),
               vm_corr=float(np.corrcoef(y, vm)[0, 1]),
               mean_rmse=float(np.sqrt(np.mean((y - base) ** 2))),
               vm_bias=float(np.mean(vm - y)), vm_mean=float(vm.mean()), y_mean=float(y.mean()),
               base_mean=float(base[0]), vm_train_rmse=float(np.sqrt(np.mean(
                   (train.MRR.to_numpy() - VMXGB(feats).fit(train).predict(train)) ** 2))))
    acc["by_segment"] = {name: dict(
        vm_rmse=float(np.sqrt(np.mean((y[a:b] - vm[a:b]) ** 2))),
        mean_rmse=float(np.sqrt(np.mean((y[a:b] - base[a:b]) ** 2))),
        vm_corr=float(np.corrcoef(y[a:b], vm[a:b])[0, 1])) for name, a, b in segs}
    info = dict(n_train=len(train), n_eval=n, goal=goal, events=windows, n_features=len(feats),
                features=feats, vm_accuracy=acc)

    rows = []
    for rate in RATES:
        for phase in range(0, 100 if rate else 1, 2):
            common = dict(group="A-123", fold=0, n_train=len(train), rate=rate, phase=phase)
            ra = run_r2r(y, base, s, e, rate, phase, ALPHA, goal)
            rows += rows_for(ra, segs, dict(common, method="a", model="mean_ewma",
                                            featureset="intercept", alpha_vm=0.))
            for avm in ALPHA_VMS:
                rb = run_r2r_vm(y, base, vm, s, e, rate, phase, ALPHA, avm, goal, alpha_c=ALPHA_C)
                assert (rb.measured.to_numpy() == ra.measured.to_numpy()).all()
                rows += rows_for(rb, segs, dict(common, method="b", model="mean_ewma_vm",
                                                featureset="features_v1", alpha_vm=avm))
    return pd.DataFrame(rows), info


# ---------------------------------------------------------------- 요약·판정
def summarize(runs):
    keys = ["group", "method", "model", "featureset", "alpha_vm", "case", "event", "rate"]
    out = []
    for k, d in runs.groupby(keys, sort=False):
        out.append(dict(zip(keys, k), row_type="summary", fold=0, n_train=d.n_train.iloc[0],
                        n_eval=d.n_eval.iloc[0], n_phases=len(d), measured_min=d.measured.min(),
                        measured_max=d.measured.max(), mse=d.mse.mean(), mae=d.mae.mean(),
                        rmse=d.rmse.mean(), rms_pct=d.rms_pct.mean(), rms_pct_min=d.rms_pct.min(),
                        rms_pct_max=d.rms_pct.max(), rms_pct_median=d.rms_pct.median(),
                        mean_abs_adjust_s=d.mean_abs_adjust_s.mean()))
    s = pd.DataFrame(out)
    a = s[s.method == "a"].set_index(["event", "rate"]).rms_pct
    s["diff_vs_a"] = [r.rms_pct - a[(r.event, r.rate)] for r in s.itertuples()]
    return s


def judge(summary):
    s = summary[(summary.method == "b") & (summary.alpha_vm == PRIMARY_ALPHA_VM)
                & (summary.rate == JUDGE_RATE)].set_index("event").diff_vs_a
    ev = {k: float(s[k]) for k in EVENTS}
    n_pass = sum(v <= -JUDGE_MARGIN for v in ev.values())
    normal_ok = bool(s["normal"] <= NORMAL_TOL)
    passed = n_pass >= JUDGE_MIN_EVENTS and normal_ok
    return pd.DataFrame([dict(
        row_type="judgment", group="A-123", method="b", model="mean_ewma_vm",
        featureset="features_v1", alpha_vm=PRIMARY_ALPHA_VM, rate=JUDGE_RATE,
        judge_diffs=",".join(f"{k}:{v:+.4f}" for k, v in ev.items()) + f",normal:{s['normal']:+.4f}",
        judge_n_pass=n_pass, judge_normal_ok=normal_ok, judge_passed=passed,
        verdict="효과 있음" if passed else "기준 미달")])


# ---------------------------------------------------------------- 기록
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    args = ap.parse_args()
    import xgboost
    if xgboost.__version__ != XGB_VERSION:
        sys.exit(f"xgboost {xgboost.__version__}: {XGB_VERSION}가 필요하다")
    stem = f"{args.date}_{AUTHOR}_{TAG}_r2r_vm"
    paths = {k: args.out / f"{stem}_{k}" for k in ("runs", "summary")}
    for p in paths.values():
        for ext in (".csv", ".yaml"):
            if p.with_suffix(ext).exists():
                sys.exit(f"이미 있음, 덮어쓰지 않는다: {p.with_suffix(ext)}")
    git = git_state()
    t0 = time.time()
    print("실행 시작", flush=True)
    runs, info = run_all(load_start10())
    summary = summarize(runs)
    judgment = judge(summary)
    summary_all = pd.concat([summary, judgment], ignore_index=True)
    runtime = round(time.time() - t0, 1)
    print(f"완료 {runtime}초, runs {len(runs)}행", flush=True)
    config = dict(
        plan=PLAN, author=AUTHOR, tag=TAG, run_date=args.date, script="src/r2r/vm_feedback.py",
        command="python -m src.r2r.vm_feedback", git=git, environment=versions(),
        runtime_sec=runtime, seed=SEED, n_jobs_xgb=2,
        inputs={TABLE: sha256(TABLE), FEATURES_FILE: sha256(FEATURES_FILE)},
        scope=("A-123 train+val, 이상치 제외. test·data/locked/ 미사용. 탐색 분석: 같은 평가 구간의 "
               "③ rate_compare 결과를 본 뒤 계획. 교체 3건은 사례로만 해석"),
        split=dict(n_head=N_HEAD, n_train=info["n_train"], n_eval=info["n_eval"]),
        rates=RATES, phase_step=2, n_phases="50 (0%는 1개)", alpha=ALPHA, alpha_c=ALPHA_C,
        alpha_vm=ALPHA_VMS, primary_alpha_vm=PRIMARY_ALPHA_VM,
        target="180초 × 학습 평균 MRR", goal=info["goal"],
        methods=dict(a="평균 + EWMA (run_r2r, 잰 웨이퍼만)",
                     b="평균 + EWMA + VM (run_r2r_vm: 안 잰 웨이퍼는 VM + c로 α_vm 갱신, c는 잰 웨이퍼에서 α_c 갱신)"),
        vm=dict(model="XGBoost 팀 3.2 고정 설정 (XGBStart10.params), 학습 216장 1회, NaN 그대로",
                features=f"features_v1 113개 − {VM_EXCLUDE} = {info['n_features']}개",
                feature_list=info["features"], use_rule="웨이퍼 k의 VM값은 k가 끝난 뒤 시작하는 웨이퍼부터"),
        vm_accuracy=info["vm_accuracy"],
        segments=dict(normal="평가 215장 전체 rms_pct",
                      events=info["events"], note="인공 급락·점진 하락 제외 (센서 불변이라 VM이 알 수 없음)"),
        judgment=dict(rate=JUDGE_RATE, alpha_vm=PRIMARY_ALPHA_VM, margin_pctp=JUDGE_MARGIN,
                      min_events=JUDGE_MIN_EVENTS, normal_tol_pctp=NORMAL_TOL,
                      result=judgment.iloc[0].verdict, diffs=judgment.iloc[0].judge_diffs))
    args.out.mkdir(parents=True, exist_ok=True)
    for key, frame in (("runs", runs), ("summary", summary_all)):
        frame.to_csv(paths[key].with_suffix(".csv"), index=False, float_format="%.9g")
        cfg = dict(config, this_file=paths[key].with_suffix(".csv").name, rows=len(frame))
        paths[key].with_suffix(".yaml").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(info["vm_accuracy"], ensure_ascii=False, indent=1))
    print(judgment[["judge_diffs", "judge_n_pass", "judge_normal_ok", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
