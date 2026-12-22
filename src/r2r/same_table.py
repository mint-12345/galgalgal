"""같은 테이블 과거 모델 확인 (탐색, 2절 결론 근거). 계획: docs/plans/2026-12-22_김혜연_same_table_plan.md

    python -m src.r2r.same_table            # results/<오늘>_김혜연_FV1_same_table_{runs,summary}.csv (+yaml)
    python -m src.r2r.same_table --out DIR  # 다른 폴더에 (재현 확인용)

테이블(A-456, B-456)마다 그 테이블 자료만 쓴다. 시작점 전에 끝난 과거 웨이퍼 중
고정 간격으로 공개된 라벨만 쓰고, 시작점 이후 라벨은 쓰지 않는다.
train+val, 이상치 제외만 쓴다. test·data/locked/는 읽지 않는다. 기존 파일이 있으면 멈춘다.
"""
import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .controller import measurement_mask
from .data import ROOT, SEED, TABLE, load
from .metrics import regression
from .rate_compare import git_state, sha256, versions
from .transfer_ab import (FAMILIES_FILE, FEATURES_FILE, HEAD, MAIN_N, RF, RF_PARAMS, eval_start,
                          load_ab, reset_positions)

PLAN = "docs/plans/2026-12-22_김혜연_same_table_plan.md"
AUTHOR, TAG = "김혜연", "FV1"
TABLES = ("A-456", "B-456")
FIRST_CUT, STEP, TAIL = 247, 50, 132        # 0부터 셈 (248번째), 뒤에 132장
RATES = (4, 8, 16, 100)
PHASES = tuple(range(0, 100, 10))
N_RECENT = 8
MODELS = ("past_model", "recent_mean", "past_mean")
JUDGE_RATE, JUDGE_MARGIN, JUDGE_FRAC = 8, .5, 2 / 3
BIG_MISS = 1.5


def cuts_for(n):
    return tuple(range(FIRST_CUT, n - TAIL + 1, STEP))


def revealed_past(d, cut, rate, phase):
    """시작점 웨이퍼 시작 전에 끝났고, 테이블 시작 순서의 고정 간격 마스크에 걸린 과거 웨이퍼."""
    t0 = d.t_start.iloc[cut]
    mask = measurement_mask(len(d), rate, phase)
    past = d.iloc[:cut]
    sel = mask[:cut] & (past.t_end.to_numpy() < t0)
    return past[sel]


def predict(d, cut, rate, phase, pool):
    """{model: 대상(시작점 이후 전체) 예측}, 공개 과거 웨이퍼."""
    rev = revealed_past(d, cut, rate, phase)
    target = d.iloc[cut:].reset_index(drop=True)
    assert len(rev) > 0 and rev.t_end.max() < target.t_start.iloc[0]
    n = len(target)
    recent = rev.sort_values("t_end", kind="stable").tail(N_RECENT)
    preds = dict(past_model=RF(pool, impute=True).fit(rev).predict(target),
                 recent_mean=np.full(n, recent.MRR.mean()),
                 past_mean=np.full(n, rev.MRR.mean()))
    return preds, target, rev


def run_rows(tables, pool):
    rows = []
    for g, d in tables.items():
        for cut in cuts_for(len(d)):
            s = eval_start(d.iloc[cut:])
            assert cut + s + MAIN_N <= len(d)
            for rate in RATES:
                for phase in (PHASES if rate < 100 else (0,)):
                    preds, target, rev = predict(d, cut, rate, phase, pool)
                    y = target.MRR.to_numpy(float)[s:s + MAIN_N]
                    for m, p in preds.items():
                        p = p[s:s + MAIN_N]
                        reg = regression(y, p)
                        rows.append(dict(
                            row_type="rmse", group=g, model=m,
                            featureset="features_v1" if m == "past_model" else "intercept",
                            fold=cut, cut_no=cut + 1, rate=rate, phase=phase, eval_start=s,
                            n_train=len(rev), n_eval=reg["n_eval"], mse=reg["mse"], mae=reg["mae"],
                            rmse=reg["rmse"], rms_pct=reg["rms_pct"], bias=float(np.mean(p - y))))
        print(f"{g} 완료", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 요약·판정·보조
def summarize(runs, tables, all_wafers):
    cm = (runs.groupby(["group", "model", "featureset", "fold", "cut_no", "rate"], as_index=False)
          .agg(n_phases=("phase", "size"), rmse=("rmse", "mean"), mae=("mae", "mean"),
               mse=("mse", "mean"), bias=("bias", "mean"), n_train=("n_train", "mean"),
               n_eval=("n_eval", "first")))
    cm.insert(0, "row_type", "cut_mean")
    out = [cm]
    piv = cm.pivot_table(index=["group", "rate", "fold"], columns="model", values="rmse")
    med = (cm.groupby(["group", "model", "featureset", "rate"], as_index=False)
           .agg(n_cuts=("fold", "size"), rmse_median=("rmse", "median"), rmse_min=("rmse", "min"),
                rmse_max=("rmse", "max")))
    med.insert(0, "row_type", "table_median")
    better = (piv.recent_mean - piv.past_model).groupby(level=["group", "rate"])
    med = med.merge(pd.DataFrame(dict(
        frac_past_model_better=better.apply(lambda x: float((x > 0).mean())),
        median_diff_recent_minus_model=better.median())).reset_index(), on=["group", "rate"])
    out.append(med)
    judg = []
    for g in TABLES:
        diff = piv.loc[(g, JUDGE_RATE)].recent_mean - piv.loc[(g, JUDGE_RATE)].past_model
        n_ok = int((diff >= JUDGE_MARGIN).sum())
        passed = n_ok >= JUDGE_FRAC * len(diff)
        judg.append(dict(row_type="judgment", group=g, rate=JUDGE_RATE, judge_n_cuts=n_ok,
                         n_cuts=len(diff), judge_passed=passed,
                         judge_diffs=",".join(f"{c + 1}:{v:+.4f}" for c, v in diff.items()),
                         verdict="과거 모델을 이어 쓸 수 있음" if passed else "확인 안 됨"))
    out.append(pd.DataFrame(judg))
    out.append(big_miss(cm, tables, all_wafers))
    return pd.concat(out, ignore_index=True)


def big_miss(cm, tables, all_wafers):
    rng = {c: all_wafers[f"start_{c}_w"].max() - all_wafers[f"start_{c}_w"].min()
           for c in HEAD + ("DRESSER",)}
    rows = []
    for g, d in tables.items():
        head = [reset_positions(d, rng, c) for c in HEAD]
        assert head[0] == head[1] == head[2], head
        resets = dict(head=head[0], dresser=reset_positions(d, rng, "DRESSER"))
        x = cm[(cm.group == g) & (cm.model == "past_model") & (cm.rate == JUDGE_RATE)]
        thr = BIG_MISS * x.rmse.median()
        for r in x[x.rmse >= thr].itertuples():
            s = eval_start(d.iloc[r.fold:])
            lo, hi = r.fold + s, r.fold + s + MAIN_N
            rec = dict(row_type="big_miss", group=g, model="past_model", rate=JUDGE_RATE,
                       fold=r.fold, cut_no=r.cut_no, rmse=r.rmse, threshold=thr, bias=r.bias,
                       eval_from_no=lo + 1, eval_to_no=hi)
            for kind, pos in resets.items():
                before = [p for p in pos if p <= r.fold]
                rec[f"last_{kind}_before_no"] = before[-1] + 1 if before else np.nan
                rec[f"{kind}_in_eval_no"] = ";".join(str(p + 1) for p in pos if lo <= p < hi)
            rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 실행·기록
def load_tables():
    a, b, pool = load_ab()
    return {"A-456": a, "B-456": b}, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    args = ap.parse_args()
    paths = {k: args.out / f"{args.date}_{AUTHOR}_{TAG}_same_table_{k}" for k in ("runs", "summary")}
    for p in paths.values():
        for ext in (".csv", ".yaml"):
            if p.with_suffix(ext).exists():
                sys.exit(f"이미 있음, 덮어쓰지 않는다: {p.with_suffix(ext)}")
    git = git_state()
    t0 = time.time()
    print("실행 시작", flush=True)
    tables, pool = load_tables()
    runs = run_rows(tables, pool)
    summary = summarize(runs, tables, pd.concat(load().values()))
    runtime = round(time.time() - t0, 1)
    print(f"완료 {runtime}초, runs {len(runs)}행", flush=True)
    config = dict(
        plan=PLAN, author=AUTHOR, tag=TAG, run_date=args.date, script="src/r2r/same_table.py",
        command="python -m src.r2r.same_table", git=git, environment=versions(), runtime_sec=runtime,
        seed=SEED, rf=dict(RF_PARAMS, note="transfer_ab RF와 같음 (학습 n_jobs -1, 예측 n_jobs 1), 결측 = 학습 쪽 중앙값"),
        inputs={TABLE: sha256(TABLE), FEATURES_FILE: sha256(FEATURES_FILE),
                FAMILIES_FILE: sha256(FAMILIES_FILE)},
        scope="A-456·B-456 각각 그 테이블 train+val, 이상치 제외. test·data/locked/ 미사용. 탐색 분석",
        cuts={g: [c + 1 for c in cuts_for(len(d))] for g, d in tables.items()},
        eval="시작점 이후 33~132번째 (transfer_ab.eval_start 규칙), 100장",
        reveal=("테이블 시작 순서 전체에 measurement_mask(n, rate, phase), 시작점 웨이퍼 시작 전에 끝난 것만. "
                "100%는 위상 무관 1회 = rf_bpast 학습 집합"),
        rates=RATES, phases=PHASES, n_recent=N_RECENT,
        models=dict(past_model="공개 과거로 학습한 RF, dimred.feature_pool() 106개 (rf_bpast와 같음)",
                    recent_mean="공개 과거 중 끝난 시각이 가장 늦은 8장 평균",
                    past_mean="공개 과거 전체 평균"),
        judgment=dict(rate=JUDGE_RATE, margin_rmse=JUDGE_MARGIN, min_frac=JUDGE_FRAC,
                      result={r.group: r.verdict for r in summary[summary.row_type == "judgment"].itertuples()}),
        big_miss=f"8%에서 past_model 위상 평균 RMSE ≥ 그 테이블 시작점 중앙값 × {BIG_MISS}. 원인은 단정하지 않음",
        cautions=["B-456의 100% 결과(= transfer_ab rolling의 rf_bpast)는 이미 본 상태",
                  "시작점과 위상은 독립 표본이 아님",
                  "센서값은 연마 후에 나오므로 past_model은 연마 후 추정(가상계측)"],
        pool=pool)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, frame in (("runs", runs), ("summary", summary)):
        frame.to_csv(paths[key].with_suffix(".csv"), index=False, float_format="%.9g")
        cfg = dict(config, this_file=paths[key].with_suffix(".csv").name, rows=len(frame))
        paths[key].with_suffix(".yaml").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(summary[summary.row_type == "judgment"][["group", "judge_n_cuts", "n_cuts", "verdict"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
