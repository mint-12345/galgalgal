"""SR 대 Preston 식 비교 (보고서 1절, 3차 자문 11/20 후속). 사후 탐색.

질문: 같은 데이터·같은 25폴드에서, 물리식(Preston 계열)·SR 식·블랙박스(RF)는 정확도와 해석 가능성이 어떻게 다른가.
교수님 말씀대로 우열보다 "접근 방법의 차이와 물리적 해석"을 보는 것이 목적이다.

- 웨이퍼: 정식 SR·dimred와 같은 주 집합 A-456 940 / B-456 951 (train+val, 이상치 제외). test 라벨, data/locked/ 미사용.
- 폴드: folds_v1 바깥 25폴드 (sr_select.fold_masks, r = repeat×5 + fold). 모든 계수는 폴드 학습 쪽으로만 맞춘다.
- P = P1_on (리테이너 링 압력, 압력>0 이고 STAGE 회전 on 구간 평균). docs/reports/physics_summary.md 3~4절:
  시간 통제 후에도 MRR과 관계가 남는 유일한 압력.
- V: 회전이 챔버마다 번갈아 켜져 상대속도를 만들 수 없고 HEAD 회전은 거의 상수 (physics_summary 2절) → k에 흡수 (k' = k·V).
- t = dur_POLISH_s1 (첫 챔버 연마 시간). c = 소모품 카운터 4개(헤드 부품 대표·드레서·폴리싱 테이블·드레서 테이블)의
  첫 구간 평균 mean_*_s1 (학습 쪽 기준 표준화).

모형 (테이블별):
  mean            MRR = b
  preston         MRR = k'·P                         (Preston 기본형, 원점 통과)
  preston_b       MRR = k'·P + b                     (임계 압력 허용)
  preston_wear    MRR = P·(k0 + Σ k_i·c_i)          (마모 반영형, k가 소모품 상태에 따라 변함)
  preston_wear_b  MRR = P·(k0 + Σ k_i·c_i) + b      (마모 반영형 + 절편)
  def_inv_t       MRR = C / t                        (MRR 정의식: 목표 제거량 C에서 멈춘다면)
  def_inv_t_b     MRR = C / t + b
  def_power       MRR = A·t^β  (log-선형)           (β=-1이면 정의식, β=0이면 시간과 무관한 고정 속도)
  hybrid          MRR = b + C/t + P·(k0 + Σ k_i·c_i) (물리 결합형, 탐색)
  sr_final        정식 SR 1-SE 최종 식 (PR #27, 폴드마다 상수 재적합) — 식 선택에 쓴 폴드라 낙관적
  sr_short        같은 파레토의 x1.10 규칙 짧은 식 — 같은 이유로 낙관적
  참고 (기존 결과 파일의 같은 폴드 행): lr_sr10, dimred_pls_lr(차원 축소+선형), rf_pool(RF 106개)

실행: python src/explore/preston_compare.py
출력: results/{날짜}_박종화_FV1_preston_compare.csv (+_summary, +_tests, 각 .yaml),
      results/diagnostics/{날짜}_박종화_preston_coefs.csv (+.yaml), docs/reports/figs/{날짜}_박종화_preston_*.png
"""
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import dimred as dr  # noqa: E402
import sr_select as ss  # noqa: E402
from cv_common import corrected_ttest  # noqa: E402

ROOT = dr.ROOT
RESULTS = ROOT / "results"
FIGS = ROOT / "docs" / "reports" / "figs"
AUTHOR = "박종화"
GROUPS = dr.GROUPS
FEATURESET = dr.FEATURESET
P, T = "P1_on", "dur_POLISH_s1"
# 헤드 부품 3종(BACKING_FILM·MEMBRANE·PSHEET)은 주 집합에서 상관 1.0000 (같이 교체) → BACKING_FILM 하나로 대표.
# 셋을 다 넣으면 계수가 ±수백으로 발산해 해석이 불가능했다 (첫 실행에서 확인).
COUNTERS = ["mean_BACKING_FILM_s1", "mean_DRESSER_s1", "mean_POLISH_TABLE_s1", "mean_DRESSER_TABLE_s1"]
# P 민감도 (12/22 김혜연 질문: 적분이 아니라 평균 압력인가, 다른 압력이면?). 모두 "평균"값이다.
P_ALT = {"P_pch": "mean_PCHAMBER_s1", "P_airbag": "헤드 에어백 4개(MAIN_OUTER·CENTER·RIPPLE·EDGE) mean_*_s1의 평균",
         "P_ret_s1": "mean_RETAINER_s1 (연마 여부와 무관한 첫 챔버 전체 평균)"}
PALT_MODELS = [f"pr_{k}{b}" for k in P_ALT for b in ("", "_b")]
AIRBAG = ["mean_MAIN_OUTER_s1", "mean_CENTER_s1", "mean_RIPPLE_s1", "mean_EDGE_s1"]
CNAME = {"mean_BACKING_FILM_s1": "헤드 부품", "mean_DRESSER_s1": "드레서", "mean_POLISH_TABLE_s1": "폴리싱 테이블",
         "mean_DRESSER_TABLE_s1": "드레서 테이블"}

# 정식 SR 식 (sr/results 브랜치 results/diagnostics/2026-11-01_박종화_sr_selection.csv 에서 그대로 복사).
# 변수는 그룹 train+val 전체의 |중앙값|으로 나눈 척도값 (sr_run.load_frame과 같음, 라벨 미사용).
SR_EQ = {
    ("A-456", "sr_final"): "(((sqrt(dur_POLISH_s1) * 53.625492) + (auc_PCHAMBER_s1 * (auc_MAIN_OUTER_s1 * "
                           "(since_MEMBRANE_w + -54.234756)))) / (P1_on * mean_DRESSER_TABLE_s2)) + 74.887695",
    ("A-456", "sr_short"): "(73.933624 / sqrt(auc_PCHAMBER_s1)) / auc_MAIN_OUTER_s1",
    ("B-456", "sr_final"): "((((11.335403 - ((frac_hi / dur_POLISH_s1) - (auc_MAIN_OUTER_s1 * frac_hi))) ^ 1.806481) "
                           "/ auc_SLURRY_C_s1) + frac_hi) / auc_MAIN_OUTER_s1",
    ("B-456", "sr_short"): "auc_RETAINER_s1 * (((auc_MAIN_OUTER_s1 * auc_RETAINER_s1) * -114.80836) + 196.7471)",
}
SR_REF = {"A-456": 4.239977928805292, "B-456": 4.176730}      # 2026-11-01_박종화_FV1_sr_folds.csv sr_final 평균
REF_FILES = {
    "lr_sr10": (RESULTS / "2026-11-16_김혜연_FV1_dimred_compare.csv", "lr_sr10"),
    "dimred_pls_lr": (RESULTS / "2026-11-16_김혜연_FV1_dimred_compare.csv", "dimred_select_lr"),
    "rf_pool": (RESULTS / "2026-12-21_박종화_FV1_rf_shap_cv.csv", "rf_pool"),
}

LABEL = {
    "mean": "평균 (기준)", "preston": "Preston 기본형 k'·P", "preston_b": "Preston + 절편",
    "preston_wear": "Preston 마모 반영형 k(c)·P",
    "preston_wear_b": "마모 반영형 + 절편", "def_inv_t": "정의식 C/t", "def_inv_t_b": "정의식 C/t + b",
    "def_power": "정의식 일반형 A·t^β", "hybrid": "물리 결합형 b + C/t + k(c)·P",
    "pr_P_pch": "Preston, P=가압 챔버 평균", "pr_P_pch_b": "Preston+b, P=가압 챔버 평균",
    "pr_P_airbag": "Preston, P=에어백 4개 평균", "pr_P_airbag_b": "Preston+b, P=에어백 4개 평균",
    "pr_P_ret_s1": "Preston, P=리테이너 첫 챔버 전체 평균", "pr_P_ret_s1_b": "Preston+b, P=리테이너 첫 챔버 전체 평균",
    "sr_final": "SR 최종 식 (1-SE)", "sr_short": "SR 짧은 식 (x1.10)",
    "lr_sr10": "선형회귀 (SR 후보 10개)", "dimred_pls_lr": "PLS 2성분 + 선형", "rf_pool": "RF (피처 106개)",
}
KIND = {**{m: "물리식(민감도)" for m in PALT_MODELS}, "mean": "기준", "preston": "물리식", "preston_b": "물리식", "preston_wear": "물리식", "preston_wear_b": "물리식", "def_inv_t": "물리식",
        "def_inv_t_b": "물리식", "def_power": "물리식", "hybrid": "물리 결합", "sr_final": "SR", "sr_short": "SR",
        "lr_sr10": "통계", "dimred_pls_lr": "통계", "rf_pool": "블랙박스"}
N_VARS = {**{m: (4 if "airbag" in m else 1) for m in PALT_MODELS}, "mean": 0, "preston": 1, "preston_b": 1, "preston_wear": 5, "preston_wear_b": 5, "def_inv_t": 1, "def_inv_t_b": 1,
          "def_power": 1, "hybrid": 6, "sr_final": None, "sr_short": None, "lr_sr10": 10,
          "dimred_pls_lr": 106, "rf_pool": 106}
N_PARAMS = {**{m: (2 if m.endswith("_b") else 1) for m in PALT_MODELS}, "mean": 1, "preston": 1, "preston_b": 2, "preston_wear": 5, "preston_wear_b": 6, "def_inv_t": 1, "def_inv_t_b": 2,
            "def_power": 2, "hybrid": 7, "lr_sr10": 11, "dimred_pls_lr": None, "rf_pool": None}


# ---------------------------------------------------------------- 데이터
def load():
    data = dr.load_data()
    main = data[data["in_main"]].reset_index(drop=True)
    out = {}
    for g in GROUPS:
        d = main[main["group"] == g].reset_index(drop=True)
        assert len(d) == dr.EXPECTED_MAIN[g]
        d = d.copy()
        d["P_pch"] = d["mean_PCHAMBER_s1"]
        d["P_airbag"] = d[AIRBAG].mean(axis=1)
        d["P_ret_s1"] = d["mean_RETAINER_s1"]
        need = [P, T] + COUNTERS + list(P_ALT)
        assert d[need].notna().all().all(), f"{g} 물리식 변수에 결측이 있다"
        assert (d[T] > 0).all() and (d[P] > 0).all()
        out[g] = d
    return data, out


def sr_scale(data, g, cols):
    """sr_run.load_frame과 같은 척도: 그룹 train+val(이상치 제외) 전체의 |중앙값|. 라벨 미사용."""
    return data.loc[data["group"] == g, cols].abs().median()


# ---------------------------------------------------------------- 모형
def lstsq(A, y):
    return np.linalg.lstsq(A, y, rcond=None)[0]


def design(model, d, zstat):
    p, t = d[P].to_numpy(float), d[T].to_numpy(float)
    one = np.ones(len(d))
    z = ((d[COUNTERS] - zstat[0]) / zstat[1]).to_numpy(float)
    if model == "mean":
        return one[:, None]
    if model == "preston":
        return p[:, None]
    if model == "preston_b":
        return np.c_[p, one]
    for k in P_ALT:
        q = d[k].to_numpy(float)
        if model == f"pr_{k}":
            return q[:, None]
        if model == f"pr_{k}_b":
            return np.c_[q, one]
    if model == "preston_wear":
        return np.c_[p, p[:, None] * z]
    if model == "preston_wear_b":
        return np.c_[one, p, p[:, None] * z]
    if model == "def_inv_t":
        return (1 / t)[:, None]
    if model == "def_inv_t_b":
        return np.c_[1 / t, one]
    if model == "hybrid":
        return np.c_[one, 1 / t, p, p[:, None] * z]
    raise KeyError(model)


LINEAR = PALT_MODELS + ["mean", "preston", "preston_b", "preston_wear", "preston_wear_b", "def_inv_t", "def_inv_t_b", "hybrid"]


def fit_predict(model, tr, ev):
    y = tr["MRR"].to_numpy(float)
    zstat = (tr[COUNTERS].mean(), tr[COUNTERS].std(ddof=0))
    if model in LINEAR:
        beta = lstsq(design(model, tr, zstat), y)
        return design(model, ev, zstat) @ beta, beta
    if model == "def_power":
        A = np.c_[np.ones(len(tr)), np.log(tr[T].to_numpy(float))]
        beta = lstsq(A, np.log(y))
        # 로그 회귀의 재변환 편향은 학습 쪽 잔차 분산으로 보정 (smearing 대신 정규 근사)
        s2 = np.var(np.log(y) - A @ beta, ddof=2)
        pred = np.exp(beta[0] + beta[1] * np.log(ev[T].to_numpy(float)) + s2 / 2)
        return pred, beta
    raise KeyError(model)


def errors(y, pred):
    e = pred - y
    mse = float(np.mean(e ** 2))
    return {"mse": mse, "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(mse)),
            "r2": float(1 - mse / np.var(y))}


def run():
    data, frames = load()
    rows, sr_info = [], {}
    for g in GROUPS:
        d = frames[g]
        masks = ss.fold_masks(d)
        y = d["MRR"].to_numpy(float)
        for model in LINEAR + ["def_power"]:
            for r in sorted(masks):
                ev = masks[r]
                pred, _ = fit_predict(model, d[~ev], d[ev])
                rows.append({"group": g, "model": model, "featureset": FEATURESET, "fold": r,
                             **errors(y[ev], pred), "n_train": int((~ev).sum()), "n_eval": int(ev.sum())})
        for kind in ("sr_final", "sr_short"):
            eq = ss.parse_equation(SR_EQ[(g, kind)])
            node, theta0 = eq.node, eq.theta
            cols = sorted(ss.variables(node))
            sc = sr_scale(data, g, cols)
            X = {c: (d[c] / sc[c]).to_numpy(float) for c in cols}
            assert all(np.isfinite(v).all() for v in X.values())
            for r in sorted(masks):
                ev = masks[r]
                theta = ss.refit(node, theta0, ss._subset(X, ~ev), y[~ev])
                pred = ss.predict(node, theta, ss._subset(X, ev), int(ev.sum()))
                assert np.isfinite(pred).all(), f"{g} {kind} 폴드 {r} 예측 불가"
                rows.append({"group": g, "model": kind, "featureset": FEATURESET, "fold": r,
                             **errors(y[ev], pred), "n_train": int((~ev).sum()), "n_eval": int(ev.sum())})
            sr_info[(g, kind)] = {"n_vars": len(cols), "vars": cols, "complexity": None}
    folds = pd.DataFrame(rows)
    got = folds[folds["model"] == "sr_final"].groupby("group")["rmse"].mean()
    for g in GROUPS:
        print(f"SR 재현 {g}: {got[g]:.6f} (기준 {SR_REF[g]:.6f})")
        assert abs(got[g] - SR_REF[g]) < 1e-4, "정식 SR 폴드 RMSE가 재현되지 않는다"

    # 참고 모형: 기존 결과 파일의 같은 폴드 행 (R² 계산용으로 평가 쪽 분산은 여기서 다시 구함)
    var_ev = {}
    for g in GROUPS:
        d = frames[g]
        masks = ss.fold_masks(d)
        y = d["MRR"].to_numpy(float)
        var_ev[g] = {r: float(np.var(y[m])) for r, m in masks.items()}
    for name, (path, src) in REF_FILES.items():
        ref = pd.read_csv(path)
        if "set" in ref:
            ref = ref[(ref["set"] == "main") & (ref["row_type"] == "fold")]
        ref = ref[ref["model"] == src]
        for _, x in ref.iterrows():
            r = int(x["fold"])
            rows.append({"group": x["group"], "model": name, "featureset": FEATURESET, "fold": r,
                         "mse": x["mse"], "mae": x["mae"], "rmse": x["rmse"],
                         "r2": 1 - x["mse"] / var_ev[x["group"]][r],
                         "n_train": int(x["n_train"]), "n_eval": int(x["n_eval"])})
    folds = pd.DataFrame(rows)
    assert (folds.groupby(["group", "model"]).size() == 25).all()
    for v in ("A-456", "B-456"):
        a = folds[(folds.group == v) & (folds.model == "mean")].set_index("fold")["n_eval"]
        b = folds[(folds.group == v) & (folds.model == "rf_pool")].set_index("fold")["n_eval"]
        assert (a == b.loc[a.index]).all(), "참고 결과와 폴드 구성이 다르다"
    for k, v in sr_info.items():
        N_VARS[k[1] + "_" + k[0]] = v["n_vars"]
    return data, frames, folds, sr_info


def summarize(folds, sr_info):
    s = folds.groupby(["group", "model"]).agg(rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), mae=("mae", "mean"),
                                              r2=("r2", "mean"), mse=("mse", "mean")).reset_index()
    s["label"] = s["model"].map(LABEL)
    s["kind"] = s["model"].map(KIND)
    nv = []
    for _, x in s.iterrows():
        if x["model"] in ("sr_final", "sr_short"):
            nv.append(sr_info[(x["group"], x["model"])]["n_vars"])
        else:
            nv.append(N_VARS[x["model"]])
    s["n_vars"] = nv
    s["n_params"] = s["model"].map(N_PARAMS)
    mean_mrr = {g: None for g in GROUPS}
    s["optimistic"] = s["model"].isin(["sr_final", "sr_short"]).astype(int)
    return s


def tests(folds):
    """각 모형 대 SR 최종 식, 대 Preston 기본형 (MSE, Nadeau-Bengio 보정 t). 탐색적 참고."""
    out = []
    for g in GROUPS:
        f = folds[folds["group"] == g].pivot(index="fold", columns="model", values="mse")
        nt = folds[(folds.group == g) & (folds.model == "mean")].set_index("fold")
        for base in ("sr_final", "preston"):
            for m in f.columns:
                if m == base:
                    continue
                t = corrected_ttest(f[m] - f[base], nt["n_train"], nt["n_eval"])
                out.append({"group": g, "model": m, "vs": base, "mean_mse_diff": t["mean_diff"], "t": t["t"],
                            "p": t["p"], "n_better_folds": int((f[m] < f[base]).sum())})
    return pd.DataFrame(out)


def coefficients(frames):
    """해석용: 주 집합 전체로 한 번 맞춘 계수와 물리 점검 (성능 아님)."""
    rows = []
    for g in GROUPS:
        d = frames[g]
        y = d["MRR"].to_numpy(float)
        p, t = d[P].to_numpy(float), d[T].to_numpy(float)
        for model in ["preston", "preston_b", "preston_wear", "preston_wear_b", "def_inv_t", "def_inv_t_b", "def_power", "hybrid"]:
            _, beta = fit_predict(model, d, d)
            names = {"preston": ["k'"], "preston_b": ["k'", "b"],
                     "preston_wear": ["k0"] + [f"k_{CNAME[c]}" for c in COUNTERS],
                     "preston_wear_b": ["b", "k0"] + [f"k_{CNAME[c]}" for c in COUNTERS],
                     "def_inv_t": ["C"], "def_inv_t_b": ["C", "b"], "def_power": ["log A", "β"],
                     "hybrid": ["b", "C", "k0"] + [f"k_{CNAME[c]}" for c in COUNTERS]}[model]
            for n, b in zip(names, beta):
                rows.append({"group": g, "model": model, "term": n, "value": float(b)})
        # 물리 점검
        rm = y * t   # 첫 챔버 제거량에 비례 (MRR이 그 챔버 평균 속도라면)
        chk = {
            "mean_MRR": y.mean(), "cv_MRR": y.std() / y.mean(), "cv_t": t.std() / t.mean(),
            "cv_MRR_x_t": rm.std() / rm.mean(), "cv_P": p.std() / p.mean(),
            "spearman_MRR_t": spearmanr(y, t).statistic, "spearman_MRR_inv_t": spearmanr(y, 1 / t).statistic,
            "spearman_MRR_P": spearmanr(y, p).statistic, "spearman_t_P": spearmanr(t, p).statistic,
            "median_t_s": float(np.median(t)), "median_P": float(np.median(p)),
        }
        for k, v in chk.items():
            rows.append({"group": g, "model": "check", "term": k, "value": float(v)})
        # 마모형의 k 변동 폭: k(c) = k0 + Σ k_i z_i 의 웨이퍼 분포
        zstat = (d[COUNTERS].mean(), d[COUNTERS].std(ddof=0))
        _, beta = fit_predict("preston_wear", d, d)
        kc = design("preston_wear", d, zstat) @ beta / p
        rows.append({"group": g, "model": "check", "term": "k_wear_cv", "value": float(kc.std() / kc.mean())})
        _, bb = fit_predict("preston_b", d, d)
        rows.append({"group": g, "model": "check", "term": "elasticity_P", "value": float(bb[0] * p.mean() / y.mean())})
        # 마모 반영형+절편: 소모품 1 표준편차 변화가 MRR을 몇 % 바꾸나 (P는 평균에 고정)
        _, bw = fit_predict("preston_wear_b", d, d)
        for c, kk in zip(COUNTERS, bw[2:]):
            rows.append({"group": g, "model": "check", "term": f"wear_1sd_pct_{CNAME[c]}",
                         "value": float(kk * p.mean() / y.mean() * 100)})
        rows.append({"group": g, "model": "check", "term": "k_wear_p05", "value": float(np.percentile(kc, 5))})
        rows.append({"group": g, "model": "check", "term": "k_wear_p95", "value": float(np.percentile(kc, 95))})
    return pd.DataFrame(rows)


def beta_variants(data):
    """log(MRR) = a + β·log(dur_POLISH_s1) [+ 통제]. 12/22 김혜연 11/03 점검(diag/mrr-time)과 정의를 맞춘 표.
    집합: all = train+val 이상치 제외 전체(김혜연과 같음), main = SR 주 집합(이 보고서). 절삭 = dur의 1~99 백분위.
    통제 = t_start + start_{U}_w 6개 (z-score, 10/14·11/03과 같음). 진단용, 성능 아님."""
    wt = pd.read_csv(dr.PROC / "wafer_table.csv")
    ctrl = ["t_start"] + [f"start_{u}_w" for u in ["BACKING_FILM", "DRESSER", "POLISH_TABLE", "DRESSER_TABLE",
                                                     "MEMBRANE", "PSHEET"]]
    d = data.merge(wt[dr.KEYS + ctrl], on=dr.KEYS, how="left", validate="one_to_one")
    rows = []
    for g in GROUPS:
        for set_name in ("all", "main"):
            x0 = d[(d["group"] == g) & (d[T] > 0)]
            if set_name == "main":
                x0 = x0[x0["in_main"]]
            for trim in (False, True):
                x = x0
                if trim:
                    lo, hi = x0[T].quantile([0.01, 0.99])
                    x = x0[(x0[T] >= lo) & (x0[T] <= hi)]
                for use_ctrl in (False, True):
                    y = np.log(x["MRR"].to_numpy(float))
                    A = [np.ones(len(x)), np.log(x[T].to_numpy(float))]
                    if use_ctrl:
                        Z = (x[ctrl] - x[ctrl].mean()) / x[ctrl].std()
                        A += [Z[c].to_numpy(float) for c in ctrl]
                    A = np.column_stack(A)
                    b = lstsq(A, y)
                    rows.append({"group": g, "set": set_name, "trim_p01_p99": int(trim), "controls": int(use_ctrl),
                                 "n": len(x), "t_max": float(x[T].max()), "beta": float(b[1])})
    return pd.DataFrame(rows)


def git_hash():
    h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src/explore/preston_compare.py"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return h, bool(dirty)


ORDER = ["mean", "preston", "preston_b", "def_inv_t", "def_inv_t_b", "def_power", "preston_wear", "preston_wear_b",
         "hybrid",
         "sr_short", "sr_final", "lr_sr10", "dimred_pls_lr", "rf_pool"]
COLOR = {"물리식(민감도)": "#8fb3de", "기준": "#9aa0a6", "물리식": "#2a6fbb", "물리 결합": "#1b8a5a", "SR": "#d9822b", "통계": "#7b5ea7",
         "블랙박스": "#444444"}


def plot(summary, day):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    FIGS.mkdir(parents=True, exist_ok=True)
    paths = []
    # 1) 막대: 모형별 RMSE
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, g in zip(axes, GROUPS):
        s = summary[summary["group"] == g].set_index("model").loc[ORDER[::-1]]
        y = np.arange(len(s))
        ax.barh(y, s["rmse"], xerr=s["rmse_sd"], color=[COLOR[k] for k in s["kind"]],
                hatch=None, error_kw={"elinewidth": 0.7, "capsize": 2})
        for yi, (m, x) in zip(y, s.iterrows()):
            ax.text(x["rmse"] + x["rmse_sd"] + 0.08, yi, f"{x['rmse']:.2f}" + (" *" if x["optimistic"] else ""),
                    va="center", fontsize=8)
        ax.set_yticks(y, [LABEL[m] for m in s.index], fontsize=8.5)
        ax.set_title(g)
        ax.set_xlabel("25폴드 평균 RMSE (막대 끝 = 폴드 표준편차)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("모형별 예측 오차 (* = 식 선택에 쓴 폴드라 낙관적)", fontsize=11)
    fig.tight_layout()
    p1 = dr.free_path(FIGS / f"{day}_{AUTHOR}_preston_rmse.png")
    fig.savefig(p1, dpi=200)
    paths.append(p1)
    # 2) 변수 수 대 RMSE (원점 통과 두 식은 평균보다 훨씬 나빠 축을 망가뜨려 제외, 본문 표에 있음)
    show = {"preston_b": ("Preston+b", (6, -10)), "def_inv_t": ("정의식 C/t", (6, 4)),
            "preston_wear_b": ("마모 반영형", (-8, -14)), "hybrid": ("물리 결합형", (6, 4)),
            "sr_short": ("SR 짧은 식", (6, 4)), "sr_final": ("SR 최종 식", (6, -10)),
            "lr_sr10": ("선형(10개)", (6, 4)), "dimred_pls_lr": ("PLS 2성분", (-60, 6)), "rf_pool": ("RF", (6, 4))}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, g in zip(axes, GROUPS):
        s = summary[(summary["group"] == g) & (summary["model"].isin(show))]
        for _, x in s.iterrows():
            ax.scatter(x["n_vars"], x["rmse"], s=60, color=COLOR[x["kind"]], zorder=3,
                       marker="D" if x["optimistic"] else "o")
            lab, off = show[x["model"]]
            ax.annotate(lab, (x["n_vars"], x["rmse"]), fontsize=8, xytext=off, textcoords="offset points")
        m = summary[(summary.group == g) & (summary.model == "mean")]["rmse"].iloc[0]
        ax.axhline(m, color="#9aa0a6", ls="--", lw=0.8)
        ax.text(1.0, m, "평균 예측", va="bottom", fontsize=7.5, color="#777")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 106], ["1", "2", "5", "10", "20", "50", "106"])
        ax.set_xlabel("사용 변수 수 (로그 축)")
        ax.set_ylabel("RMSE (25폴드 평균)")
        ax.set_ylim(2.8, m + 0.8)
        ax.set_title(g)
        ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", color=COLOR[k], label=k) for k in ("물리식", "물리 결합", "SR", "통계", "블랙박스")]
    hs.append(Line2D([], [], marker="D", ls="", color="#888", label="낙관적(식 선택에 쓴 폴드)"))
    fig.legend(handles=hs, loc="lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle("적은 변수로 얼마나 맞추나", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    p2 = dr.free_path(FIGS / f"{day}_{AUTHOR}_preston_vars_vs_rmse.png")
    fig.savefig(p2, dpi=200)
    paths.append(p2)
    for p in paths:
        print("저장:", p)
    return paths


def scatter_inv_t(frames, day):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for g, c in zip(GROUPS, ("#2a6fbb", "#d9822b")):
        d = frames[g]
        axes[0].scatter(d[P], d["MRR"], s=5, alpha=0.4, color=c, label=g)
        axes[1].scatter(d[T], d["MRR"], s=5, alpha=0.4, color=c, label=g)
        axes[2].scatter(d[T], d["MRR"] * d[T], s=5, alpha=0.4, color=c, label=g)
    axes[0].set(xlabel="P = P1_on (리테이너 링 압력, 연마 중)", ylabel="MRR", title="Preston: MRR 대 P")
    axes[1].set(xlabel="t = 첫 챔버 체류 시간 (초)", ylabel="MRR", title="정의식: MRR 대 t")
    axes[2].set(xlabel="t (초)", ylabel="MRR × t", title="MRR×t (제거량에 비례)가 일정한가")
    axes[0].set_xlim(1000, 3200)
    for ax in axes[1:]:
        ax.set_xlim(140, 230)
    axes[2].set_ylim(8000, 20000)
    n_out = {g: int(((frames[g][T] < 140) | (frames[g][T] > 230)).sum() + (frames[g][P] > 3200).sum()) for g in GROUPS}
    fig.text(0.5, 0.005, f"축 범위 밖 웨이퍼 (그림에서만 생략): A-456 {n_out['A-456']}장, B-456 {n_out['B-456']}장",
             ha="center", fontsize=8, color="#666")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, markerscale=3)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    p = dr.free_path(FIGS / f"{day}_{AUTHOR}_preston_scatter.png")
    fig.savefig(p, dpi=200)
    print("저장:", p)
    return p


def main():
    data, frames, folds, sr_info = run()
    summary = summarize(folds, sr_info)
    tst = tests(folds)
    coefs = coefficients(frames)
    betas = beta_variants(data)
    day = datetime.now().strftime("%Y-%m-%d")
    h, dirty = git_hash()
    meta = {
        "date": day, "author": AUTHOR, "script": "src/explore/preston_compare.py", "git_commit": h,
        "script_dirty": dirty, "nature": "사후 탐색 (3차 자문 후속, 보고서 1절). 정식 SR·공동 SR 판정은 바꾸지 않음",
        "input": "data/processed/features_v1.csv + folds_v1.csv + wafer_table.csv(MRR) + "
                 "results/2026-11-16_김혜연_FV1_dimred_compare.csv + results/2026-12-21_박종화_FV1_rf_shap_cv.csv",
        "featureset": FEATURESET, "data": "train+val, 이상치 제외, A-456 940 / B-456 951 (정식 SR 주 집합)",
        "P": "P1_on", "V": "k에 흡수 (상대속도 정의 불가, physics_summary 2절)", "t": T,
        "counters": ", ".join(COUNTERS) + " (학습 쪽 평균·표준편차로 표준화)",
        "sr_equations": "sr/results 브랜치 2026-11-01_박종화_sr_selection.csv의 1se, x1.10 식. 폴드마다 상수 재적합",
        "sr_reproduction": "sr_final 폴드 RMSE 평균이 2026-11-01_박종화_FV1_sr_folds.csv와 1e-4 이내 (assert)",
        "optimistic": "sr_final, sr_short는 식 선택에 같은 폴드를 써서 낙관적",
        "seed": dr.SEED, "test": "Nadeau-Bengio 보정 t (MSE), 탐색적 참고",
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
    }
    dr.write(folds, dr.free_path(RESULTS / f"{day}_{AUTHOR}_FV1_preston_compare.csv"), meta)
    summary.insert(2, "featureset", FEATURESET)
    dr.write(summary, dr.free_path(RESULTS / f"{day}_{AUTHOR}_FV1_preston_compare_summary.csv"), meta)
    tst.insert(2, "featureset", FEATURESET)
    dr.write(tst, dr.free_path(RESULTS / f"{day}_{AUTHOR}_FV1_preston_compare_tests.csv"), meta)
    dr.write(coefs, dr.free_path(RESULTS / "diagnostics" / f"{day}_{AUTHOR}_preston_coefs.csv"), meta)
    dr.write(betas, dr.free_path(RESULTS / "diagnostics" / f"{day}_{AUTHOR}_preston_beta_variants.csv"),
             {**meta, "beta_note": beta_variants.__doc__.strip()})
    plot(summary, day)
    scatter_inv_t(frames, day)
    pd.set_option("display.width", 200)
    print(summary[["group", "model", "n_vars", "rmse", "rmse_sd", "r2"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
