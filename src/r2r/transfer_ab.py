"""④ A→B 재보정 (탐색). 계획: docs/plans/2026-12-22_김혜연_transfer_ab_plan.md

    python -m src.r2r.transfer_ab            # results/<오늘>_김혜연_FV1_transfer_ab_{main,rolling}.csv,
                                             # results/diagnostics/<오늘>_김혜연_transfer_ab_level.csv (+yaml)
    python -m src.r2r.transfer_ab --out DIR  # 다른 폴더에 (재현 확인용, DIR/diagnostics 포함)

A-456에서 만든 모델을 B-456으로 옮길 때, 전환 후 처음 k장의 B 실측만 공개한다.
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
from sklearn.ensemble import RandomForestRegressor

from .data import FEATURES_START6, ROOT, SEED, TABLE, load
from .metrics import regression
from .rate_compare import git_state, sha256, versions

sys.path.insert(0, str(ROOT / "src"))
from explore.dimred import feature_pool  # noqa: E402

PLAN = "docs/plans/2026-12-22_김혜연_transfer_ab_plan.md"
AUTHOR, TAG = "김혜연", "FV1"
FEATURES_FILE = "data/processed/features_v1.csv"
FAMILIES_FILE = "data/processed/feature_families_v1.csv"
KEYS = ["WAFER_ID", "STAGE"]
CUTS = (247, 494, 740)                       # 0부터 셈 = 248·495·741번째 (12/19와 같음)
ROLLING_CUTS = tuple(range(247, 848, 50))    # 248~848번째, 13곳
KS = (0, 1, 2, 4, 8, 16, 32)
SKIP = 32
MAIN_N = 100
SCRATCH_KS = (16, 32)
RF_PARAMS = dict(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1)
# 판정 (계획)
JUDGE_KS, JUDGE_MARGIN, JUDGE_MIN_CUTS, JUDGE_MIN_KS = (4, 8, 16), .5, 2, 2
NEED_RATIO = 1.1
# 수준 진단
BLOCK, A_RECENT = 50, 50
RESET_FRAC = .20
HEAD = ("BACKING_FILM", "MEMBRANE", "PSHEET")
FEATURESETS = dict(a_mean="intercept", b_mean="intercept", rf6="start6", rf_full="features_v1",
                   rf_scratch="features_v1", rf_bpast="features_v1")
EXPECTED_PAIRS = 405


# ---------------------------------------------------------------- 데이터
def load_ab():
    """(A-456, B-456, pool). wafer_table의 시각·MRR·start 6개 + features_v1의 pool 106개를 키로 병합."""
    groups = load()
    pool = feature_pool()
    f = pd.read_csv(ROOT / FEATURES_FILE, usecols=KEYS + pool)
    assert not f.duplicated(KEYS).any()
    out = []
    for g in ("A-456", "B-456"):
        d = groups[g]
        m = d.drop(columns=[c for c in pool if c in d.columns]).merge(   # pool 값은 features_v1 것
            f, on=KEYS, how="left", validate="one_to_one")
        assert len(m) == len(d) and (m.t_start.to_numpy() == d.t_start.to_numpy()).all()
        out.append(m)
    return out[0], out[1], pool


# ---------------------------------------------------------------- 모델
class RF:
    """12/19 설정 RF. impute=True면 결측을 학습 쪽 중앙값(그것도 결측이면 0)으로 채운다."""

    def __init__(self, features, impute):
        self.features, self.impute = list(features), impute

    def _x(self, df):
        X = df[self.features].to_numpy(float)
        return np.where(np.isnan(X), self.med_, X) if self.impute else X

    def fit(self, train):
        if self.impute:
            med = np.nanmedian(train[self.features].to_numpy(float), axis=0)
            self.med_ = np.where(np.isnan(med), 0., med)
        self.model_ = RandomForestRegressor(**RF_PARAMS).fit(self._x(train), train.MRR.to_numpy(float))
        self.model_.set_params(n_jobs=1)      # 병렬 예측은 트리 합산 순서가 달라 마지막 자리가 흔들린다
        return self

    def predict(self, df):
        return self.model_.predict(self._x(df))


def eval_start(target):
    """앞 SKIP장이 모두 끝난 뒤 시작하는 첫 웨이퍼 위치 (≥ SKIP)."""
    s, e = target.t_start.to_numpy(), target.t_end.to_numpy()
    j = int(np.argmax(s > e[:SKIP].max()))
    assert j >= SKIP and s[j] > e[:SKIP].max()
    return j


def train_sets(a, b, cut):
    """전환점 웨이퍼 시작 전에 끝난 A(학습)와 B(rf_bpast 학습), 대상 B."""
    target = b.iloc[cut:].reset_index(drop=True)
    t0 = target.t_start.iloc[0]
    train_a = a[a.t_end < t0]
    b_past = b.iloc[:cut][b.iloc[:cut].t_end < t0]
    return train_a, b_past, target


def predict_cut(a, b, cut, pool, ks=KS):
    """{(model, k): 대상 B 전체 예측}. k장 공개 = target 처음 k장의 MRR만 쓴다.
    rf_bpast는 k와 무관해 k = None으로 둔다."""
    train_a, b_past, target = train_sets(a, b, cut)
    assert train_a.t_end.max() < target.t_start.iloc[0] and b_past.t_end.max() < target.t_start.iloc[0]
    y_rev = target.MRR.to_numpy(float)
    n = len(target)
    base = dict(rf6=RF(FEATURES_START6, impute=False).fit(train_a).predict(target),
                rf_full=RF(pool, impute=True).fit(train_a).predict(target))
    preds = {("a_mean", 0): np.full(n, train_a.MRR.mean()),
             ("rf_bpast", None): RF(pool, impute=True).fit(b_past).predict(target)}
    for k in ks:
        rev = y_rev[:k]
        for name, p in base.items():
            preds[(name, k)] = p + ((rev - p[:k]).mean() if k else 0.)
        if k:
            preds[("b_mean", k)] = np.full(n, rev.mean())
        if k in SCRATCH_KS:
            preds[("rf_scratch", k)] = RF(pool, impute=True).fit(target.iloc[:k]).predict(target)
    info = dict(cut=cut, n_train_a=len(train_a), n_b_past=len(b_past), eval_start=eval_start(target),
                n_target=n)
    return preds, target, info


def n_train_of(model, k, info):
    return dict(a_mean=info["n_train_a"], rf6=info["n_train_a"], rf_full=info["n_train_a"],
                b_mean=k, rf_scratch=k, rf_bpast=info["n_b_past"])[model]


def cut_rows(a, b, cut, pool, windows):
    preds, target, info = predict_cut(a, b, cut, pool)
    y = target.MRR.to_numpy(float)
    s = info["eval_start"]
    e_rev = target.t_end.to_numpy()
    for k in KS:                                  # 공개 라벨이 평가 웨이퍼 시작 전에 끝났는지
        if k:
            assert e_rev[:k].max() < target.t_start.iloc[s]
    for (model, k), p in preds.items():
        for wname in windows:
            stop = s + MAIN_N if wname == "main" else len(y)
            assert stop <= len(y)
            reg = regression(y[s:stop], p[s:stop])
            yield dict(row_type="rmse", group="B-456", model=model, featureset=FEATURESETS[model], fold=cut,
                       cut_no=cut + 1, window=wname, k=k, eval_start=s, eval_stop=stop,
                       n_train=n_train_of(model, k or 0, info), n_eval=reg["n_eval"],
                       mse=reg["mse"], mae=reg["mae"], rmse=reg["rmse"], rms_pct=reg["rms_pct"],
                       offset=float(p[0] - preds[(model, 0)][0]) if model in ("rf6", "rf_full") else np.nan)
    yield dict(row_type="cut_info", group="B-456", fold=cut, cut_no=cut + 1, **{
        k2: v for k2, v in info.items() if k2 != "cut"})


# ---------------------------------------------------------------- 판정·필요 장수
def judge(main):
    m = main[main.window == "main"].set_index(["fold", "model", "k"]).rmse
    rows, ks_ok = [], 0
    for k in JUDGE_KS:
        diffs = {c: m[(c, "b_mean", k)] - m[(c, "rf_full", k)] for c in CUTS}
        n_ok = sum(v >= JUDGE_MARGIN for v in diffs.values())
        ok = n_ok >= JUDGE_MIN_CUTS
        ks_ok += ok
        rows.append(dict(row_type="judgment_k", group="B-456", window="main", k=k,
                         judge_diffs=",".join(f"{c + 1}:{v:+.4f}" for c, v in diffs.items()),
                         judge_n_cuts=n_ok, judge_passed=ok))
    passed = ks_ok >= JUDGE_MIN_KS
    rows.append(dict(row_type="judgment", group="B-456", window="main", judge_n_ks=ks_ok,
                     judge_passed=passed,
                     verdict="기존 모델을 가져오면 이득" if passed else "이득 확인 안 됨"))
    for c in CUTS:
        ref = main[(main.window == "main") & (main.fold == c) & (main.model == "rf_bpast")].rmse.iloc[0]
        for model, ks in (("rf_full", KS), ("b_mean", KS[1:])):
            ok = [k for k in ks if m[(c, model, k)] <= NEED_RATIO * ref]
            rows.append(dict(row_type="needed_k", group="B-456", window="main", fold=c, cut_no=c + 1,
                             model=model, bpast_rmse=ref, threshold=NEED_RATIO * ref,
                             needed_k=ok[0] if ok else np.nan,
                             verdict=f"{ok[0]}장" if ok else "32장으로도 부족"))
    return pd.DataFrame(rows)


def rolling_summary(roll):
    r = roll[roll.row_type == "rmse"].set_index(["fold", "model", "k"]).rmse
    for k in KS[1:]:
        d = np.array([r[(c, "b_mean", k)] - r[(c, "rf_full", k)] for c in ROLLING_CUTS])
        yield dict(row_type="rolling_summary", group="B-456", window="main", k=k,
                   n_cuts=len(d), frac_rf_full_better=float((d > 0).mean()),
                   median_diff_bmean_minus_rffull=float(np.median(d)),
                   min_diff=float(d.min()), max_diff=float(d.max()))


# ---------------------------------------------------------------- 수준 진단 (판정 미사용)
def reset_positions(d, ranges, counter):
    s = d[f"start_{counter}_w"].to_numpy(float)
    return (np.flatnonzero(np.diff(s) < -RESET_FRAC * ranges[counter]) + 1).tolist()


def level_rows(a, b, all_wafers):
    out = []
    for j in range(len(b) // BLOCK):
        blk = b.iloc[j * BLOCK:(j + 1) * BLOCK]
        t0 = blk.t_start.iloc[0]
        prev = a[a.t_end < t0].tail(A_RECENT)
        rec = dict(row_type="block", group="B-456", block=j, b_from=j * BLOCK, b_to=(j + 1) * BLOCK,
                   b_mean=blk.MRR.mean(), n_a=len(prev))
        if len(prev) == A_RECENT:
            rec.update(a_mean=prev.MRR.mean(), diff_b_minus_a=blk.MRR.mean() - prev.MRR.mean())
        out.append(rec)
    blocks = pd.DataFrame(out)
    d = blocks.diff_b_minus_a.dropna()
    out.append(dict(row_type="block_summary", group="B-456", n_blocks=len(d), mean=d.mean(),
                    std=d.std(ddof=1), min=d.min(), max=d.max()))
    p = a.merge(b, on="WAFER_ID", suffixes=("_a", "_b"))
    assert len(p) == EXPECTED_PAIRS, len(p)
    dd = p.MRR_b - p.MRR_a
    out.append(dict(row_type="pairs", group="A-456/B-456", n_pairs=len(p), mean=dd.mean(),
                    std=dd.std(ddof=1), min=dd.min(), max=dd.max()))
    rng = {c: all_wafers[f"start_{c}_w"].max() - all_wafers[f"start_{c}_w"].min()
           for c in HEAD + ("DRESSER",)}
    head = [reset_positions(b, rng, c) for c in HEAD]
    assert head[0] == head[1] == head[2], head
    for kind, pos in (("head", head[0]), ("dresser", reset_positions(b, rng, "DRESSER"))):
        for r in pos:
            out.append(dict(row_type="reset", group="B-456", kind=kind, b_index=r))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 실행·기록
def run_all():
    a, b, pool = load_ab()
    assert len(pool) == 106
    main = pd.DataFrame([r for c in CUTS for r in cut_rows(a, b, c, pool, ("main", "aux"))])
    roll = pd.DataFrame([r for c in ROLLING_CUTS for r in cut_rows(a, b, c, pool, ("main",))])
    data = main[main.row_type == "rmse"]
    main_all = pd.concat([main, judge(data)], ignore_index=True)
    roll_all = pd.concat([roll, pd.DataFrame(rolling_summary(roll))], ignore_index=True)
    level = level_rows(a, b, pd.concat(load().values()))
    return main_all, roll_all, level, pool


def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    args = ap.parse_args()
    paths = dict(main=args.out / f"{args.date}_{AUTHOR}_{TAG}_transfer_ab_main",
                 rolling=args.out / f"{args.date}_{AUTHOR}_{TAG}_transfer_ab_rolling",
                 level=args.out / "diagnostics" / f"{args.date}_{AUTHOR}_transfer_ab_level")
    for p in paths.values():
        for ext in (".csv", ".yaml"):
            if p.with_suffix(ext).exists():
                sys.exit(f"이미 있음, 덮어쓰지 않는다: {p.with_suffix(ext)}")
    git = git_state()
    t0 = time.time()
    print("실행 시작", flush=True)
    main, roll, level, pool = run_all()
    runtime = round(time.time() - t0, 1)
    print(f"완료 {runtime}초", flush=True)
    config = dict(
        plan=PLAN, author=AUTHOR, tag=TAG, run_date=args.date, script="src/r2r/transfer_ab.py",
        command="python -m src.r2r.transfer_ab", git=git, environment=versions(), runtime_sec=runtime,
        seed=SEED, rf=dict(RF_PARAMS, note="12/19와 같음. 학습 n_jobs -1, 예측 n_jobs 1 (결정적 합산)"),
        inputs={TABLE: sha256(TABLE), FEATURES_FILE: sha256(FEATURES_FILE),
                FAMILIES_FILE: sha256(FAMILIES_FILE)},
        scope=("A-456→B-456 train+val, 이상치 제외. test·data/locked/ 미사용. 12/19 결과를 본 뒤의 탐색 분석, "
               "전환점은 독립 표본 아님"),
        cuts_0based=CUTS, rolling_cuts_0based=ROLLING_CUTS, ks=KS, skip=SKIP, main_n=MAIN_N,
        eval_start_rule="앞 32장이 모두 끝난 뒤 시작하는 첫 웨이퍼 (주 3곳은 32 = 33번째 장)",
        models=dict(a_mean="학습 A 평균 (k=0)", b_mean="B 처음 k장 평균 (k≥1)",
                    rf6="start 6개 RF + 수준 보정 (12/19 start_RF)",
                    rf_full="dimred.feature_pool() 106개 RF + 수준 보정, 결측 = 학습 쪽 중앙값",
                    rf_scratch="B 처음 k장만으로 학습, 입력 rf_full과 같음 (k = 16·32)",
                    rf_bpast="전환점 시작 전에 끝난 B로 학습, 입력 같음, 보정 없음 (k 열 비움)"),
        level_correction="B 처음 k장의 (실측 − 예측) 평균을 더함, k=0은 없음",
        featureset_values=FEATURESETS, pool=pool,
        judgment=dict(ks=JUDGE_KS, margin_rmse=JUDGE_MARGIN, min_cuts=JUDGE_MIN_CUTS,
                      min_ks=JUDGE_MIN_KS, needed_ratio=NEED_RATIO,
                      result=main[main.row_type == "judgment"].verdict.iloc[0]),
        caution="센서값은 연마 후에 나오므로 rf_full 계열은 연마 후 추정(가상계측)이며 연마 시간 사전 결정용이 아니다")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "diagnostics").mkdir(exist_ok=True)
    for key, frame in (("main", main), ("rolling", roll), ("level", level)):
        cfg = dict(config, this_file=paths[key].with_suffix(".csv").name, rows=len(frame))
        if key == "level":
            cfg.update(kind="진단 (판정 미사용)", block=BLOCK, a_recent=A_RECENT,
                       reset_rule=f"B 연속 start 감소 ≥ train+val 전체 범위의 {RESET_FRAC:.0%}")
        frame.to_csv(paths[key].with_suffix(".csv"), index=False, float_format="%.9g")
        paths[key].with_suffix(".yaml").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(main[main.row_type.isin(["judgment_k", "judgment", "needed_k"])]
          [["row_type", "k", "cut_no", "model", "judge_diffs", "needed_k", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main_cli()
