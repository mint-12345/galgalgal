"""RF + SHAP: A-456과 B-456에서 MRR을 정하는 변수가 같은가 (보고서 1절 "뭐가 같나"의 근거). 사후 탐색.

- 데이터·피처 풀·폴드는 dimred.py와 같다: features_v1 피처 풀 106개, 주 집합 A-456 940장 / B-456 951장
  (train+val, 이상치 제외), folds_v1 바깥 25폴드. test 라벨과 data/locked/는 읽지 않는다.
- RF 설정도 dimred.py의 rf_pool과 같다: RandomForestRegressor(max_features=1.0, random_state=42), 테이블별,
  결측은 학습 쪽 중앙값. 먼저 dimred_compare의 rf_pool RMSE가 그대로 재현되는지 assert 한다.
- SHAP: 폴드마다 학습 쪽으로 맞춘 RF에 shap.TreeExplainer를 적용해 **평가 쪽 웨이퍼**의 SHAP 값을 구한다
  (학습에 쓴 웨이퍼를 설명하지 않는다). 25폴드 = 5반복이라 웨이퍼마다 5번씩 평가된다.
- 중요도 = 평가 쪽 |SHAP| 평균. 계열 중요도 = 그 계열 피처 중요도의 합. 비율 = 테이블 전체 합 대비.
- A·B 비교: 피처 106개 중요도의 스피어만 상관, 계열 8개 순위 상관, 상위 10개 겹침, 폴드별 계열 비율 산포.
- 교차 확인: 정식 SR 후보 10개(sr_candidates), PLS1 사전 예상 4개 피처의 SHAP 순위.

실행:
  python src/explore/rf_shap.py              전체 (재현 확인 → 25폴드 RF·SHAP → 저장)
  python src/explore/rf_shap.py --check      재현 확인만 (폴드 0개 SHAP 없이 RMSE만)
출력: results/{날짜}_박종화_FV1_rf_shap_cv.csv (+.yaml),
      results/diagnostics/{날짜}_박종화_rf_shap_{features,families,ab_compare}.csv (+.yaml),
      docs/reports/figs/{날짜}_박종화_rf_shap_families.png. 같은 이름이 있으면 _v2, _v3 …
"""
import argparse
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dimred as dr  # noqa: E402  (데이터·폴드·오차 함수를 그대로 재사용)

ROOT = dr.ROOT
RESULTS = ROOT / "results"
FIGS = ROOT / "docs" / "reports" / "figs"
AUTHOR = "박종화"
GROUPS = dr.GROUPS
SEED = dr.SEED
N_JOBS = -1
TOP_N = 10
REF_COMPARE = RESULTS / "2026-11-16_김혜연_FV1_dimred_compare.csv"
REPRO_TOL = 1e-6


def role_of(f, family):
    """역할별 묶음 (12/22 김혜연 제안: 시간+적분을 한 묶음으로). 합산 SHAP = 웨이퍼마다 묶음 안 SHAP을 더한 뒤 |·| 평균."""
    if f.startswith("dur_") or f.startswith("auc_"):
        return "작업량: 시간·적분 (얼마나 오래·세게)"
    if family in ("소모품 카운터", "리셋 후 경과량"):
        return "소모품 상태"
    if family in ("헤드 압력", "슬러리 유량", "리테이너 링 압력"):
        return "압력·유량 수준과 변동 (평균·표준편차)"
    if family == "회전":
        return "회전"
    return "기타"


def rf():
    return RandomForestRegressor(max_features=1.0, random_state=SEED, n_jobs=N_JOBS)


def fit_group(tr, ev, pool):
    """dimred.baseline_errors의 rf_pool과 같은 전처리·모형. (모형, 평가 X DataFrame, 예측)."""
    med = tr[pool].median()
    Xa = tr[pool].fillna(med)
    Xb = ev[pool].fillna(med)
    m = rf().fit(Xa.to_numpy(float), tr["MRR"].to_numpy(float))
    return m, Xb, m.predict(Xb.to_numpy(float))


def reference_rmse():
    d = pd.read_csv(REF_COMPARE)
    d = d[(d["set"] == "main") & (d["model"] == "rf_pool") & (d["row_type"] == "fold")] \
        if "row_type" in d and (d["row_type"] == "fold").any() else d[(d["set"] == "main") & (d["model"] == "rf_pool")]
    return d.groupby("group")["rmse"].mean().to_dict()


def run(check_only=False):
    data = dr.load_data()
    pool = dr.feature_pool()
    main = data[data["in_main"]].reset_index(drop=True)
    for g in GROUPS:
        assert (main["group"] == g).sum() == dr.EXPECTED_MAIN[g], f"{g} 주 집합 웨이퍼 수가 다르다"
    fam = pd.read_csv(dr.PROC / "feature_families_v1.csv").set_index("feature")["family"]
    assert all(f in fam.index for f in pool)

    folds = dr.outer_folds(main)
    perf, shap_rows, fold_fam, fold_role = [], {g: [] for g in GROUPS}, [], []
    xval_rows = {g: [] for g in GROUPS}
    t0 = time.time()
    for r, repeat, k, trm, evm in folds:
        tr_all, ev_all = main[trm], main[evm]
        dr.assert_disjoint(tr_all, ev_all)
        for g in GROUPS:
            tr, ev = tr_all[tr_all["group"] == g], ev_all[ev_all["group"] == g]
            m, Xb, pred = fit_group(tr, ev, pool)
            e = pred - ev["MRR"].to_numpy(float)
            perf.append({"group": g, "model": "rf_pool", "featureset": dr.FEATURESET, "fold": r,
                         "repeat": repeat, "k": k, "mse": float(np.mean(e ** 2)), "mae": float(np.mean(np.abs(e))),
                         "rmse": float(np.sqrt(np.mean(e ** 2))), "n_train": len(tr), "n_eval": len(ev)})
            if check_only:
                continue
            sv = shap.TreeExplainer(m).shap_values(Xb.to_numpy(float))
            # 가법성 점검: 기준값 + SHAP 합 = 예측
            ev_base = shap.TreeExplainer(m).expected_value
            base = float(np.ravel(ev_base)[0])
            assert np.allclose(base + sv.sum(axis=1), pred, atol=1e-4), "SHAP 가법성이 깨졌다"
            shap_rows[g].append(sv)
            xval_rows[g].append(Xb.to_numpy(float))
            imp = pd.Series(np.abs(sv).mean(axis=0), index=pool)
            share = imp.groupby(fam.reindex(pool).to_numpy()).sum() / imp.sum()
            for f_, s_ in share.items():
                fold_fam.append({"group": g, "fold": r, "family": f_, "share": float(s_)})
            roles = np.array([role_of(f, fam[f]) for f in pool])
            gsum = {ro: np.abs(sv[:, roles == ro].sum(axis=1)).mean() for ro in np.unique(roles)}
            tot = sum(gsum.values())
            for ro, v in gsum.items():
                fold_role.append({"group": g, "fold": r, "role": ro, "n_features": int((roles == ro).sum()),
                                  "grouped_abs_shap": float(v), "share": float(v / tot)})
        print(f"폴드 {r + 1}/25 완료 ({time.time() - t0:.0f}s)", flush=True)

    perf = pd.DataFrame(perf)
    ref = reference_rmse()
    got = perf.groupby("group")["rmse"].mean().to_dict()
    for g in GROUPS:
        print(f"재현 {g}: RMSE {got[g]:.6f} (기준 {ref[g]:.6f})")
        assert abs(got[g] - ref[g]) < REPRO_TOL, f"{g} rf_pool RMSE가 dimred_compare와 다르다"
    if check_only:
        return None

    # ---- 피처 중요도
    cands = dr.sr_candidates()
    feat_rows = []
    for g in GROUPS:
        S = np.vstack(shap_rows[g])
        X = np.vstack(xval_rows[g])
        imp = np.abs(S).mean(axis=0)
        tot = imp.sum()
        order = (-imp).argsort().argsort() + 1
        for j, f in enumerate(pool):
            rho = spearmanr(X[:, j], S[:, j]).statistic if np.std(X[:, j]) > 0 and np.std(S[:, j]) > 0 else np.nan
            feat_rows.append({"group": g, "feature": f, "family": fam[f], "mean_abs_shap": float(imp[j]),
                              "share": float(imp[j] / tot), "rank": int(order[j]),
                              "direction_rho": float(rho) if rho == rho else np.nan,
                              "in_sr10": int(f in cands[g]), "in_pls1_prior": int(f in dr.PLS1_FEATURES)})
    feats = pd.DataFrame(feat_rows)

    # ---- 계열 중요도 (전체 합산 + 폴드별 산포)
    ff = pd.DataFrame(fold_fam)
    fam_rows = []
    for g in GROUPS:
        fg = feats[feats["group"] == g]
        s = fg.groupby("family")["share"].sum().sort_values(ascending=False)
        sd = ff[ff["group"] == g].groupby("family")["share"].std()
        for rank, (f_, v) in enumerate(s.items(), 1):
            fam_rows.append({"group": g, "family": f_, "n_features": int((fg["family"] == f_).sum()),
                             "share": float(v), "share_sd_fold": float(sd[f_]), "rank": rank,
                             "share_per_feature": float(v / (fg["family"] == f_).sum())})
    fams = pd.DataFrame(fam_rows)

    # ---- A·B 비교
    a = feats[feats["group"] == "A-456"].set_index("feature")
    b = feats[feats["group"] == "B-456"].set_index("feature").loc[a.index]
    fa = fams[fams["group"] == "A-456"].set_index("family")
    fb = fams[fams["group"] == "B-456"].set_index("family").loc[fa.index]
    top_a = set(a.nsmallest(TOP_N, "rank").index)
    top_b = set(b.nsmallest(TOP_N, "rank").index)
    # 같은 방향(부호) 비율: 두 테이블 모두 상위 20 안에 있는 피처 중 direction_rho 부호가 같은 비율
    both20 = a.index[(a["rank"] <= 20) & (b["rank"] <= 20)]
    same_sign = float(np.mean(np.sign(a.loc[both20, "direction_rho"]) == np.sign(b.loc[both20, "direction_rho"]))) \
        if len(both20) else np.nan
    cmp_rows = [
        ("feature_spearman_106", spearmanr(a["mean_abs_shap"], b["mean_abs_shap"]).statistic, "피처 106개 |SHAP| 평균의 순위 상관"),
        ("family_spearman_share", spearmanr(fa["share"], fb["share"]).statistic, "계열 8개 비율(합)의 순위 상관"),
        ("family_spearman_per_feature", spearmanr(fa["share_per_feature"], fb["share_per_feature"]).statistic,
         "계열 8개 피처당 비율의 순위 상관 (계열 크기 영향 제거)"),
        (f"top{TOP_N}_overlap", len(top_a & top_b), f"상위 {TOP_N}개 피처 겹침 수"),
        ("top20_both_n", len(both20), "두 테이블 모두 상위 20에 든 피처 수"),
        ("top20_both_same_direction", same_sign, "그중 값-SHAP 방향(스피어만 부호)이 같은 비율"),
    ]
    for g, x in (("A-456", a), ("B-456", b)):
        cmp_rows.append((f"top{TOP_N}_share_{g}", x.nsmallest(TOP_N, "rank")["share"].sum(), f"{g} 상위 {TOP_N}개가 차지하는 비율"))
        cmp_rows.append((f"pls1_prior_best_rank_{g}", x.loc[dr.PLS1_FEATURES, "rank"].min(), f"{g} PLS1 사전 예상 4개 중 최고 순위"))
        cmp_rows.append((f"sr10_in_top20_{g}", int(((x["in_sr10"] == 1) & (x["rank"] <= 20)).sum()),
                         f"{g} 정식 SR 후보 10개 중 SHAP 상위 20 안에 든 수"))
    comp = pd.DataFrame(cmp_rows, columns=["metric", "value", "note"])
    comp["top_A"] = ""
    comp["top_B"] = ""
    comp.loc[comp["metric"] == f"top{TOP_N}_overlap", "top_A"] = ";".join(a.nsmallest(TOP_N, "rank").index)
    comp.loc[comp["metric"] == f"top{TOP_N}_overlap", "top_B"] = ";".join(b.nsmallest(TOP_N, "rank").index)
    fr = pd.DataFrame(fold_role)
    roles = (fr.groupby(["group", "role"]).agg(n_features=("n_features", "first"), share=("share", "mean"),
                                               share_sd_fold=("share", "std"),
                                               grouped_abs_shap=("grouped_abs_shap", "mean")).reset_index())
    roles["rank"] = roles.groupby("group")["share"].rank(ascending=False).astype(int)
    roles = roles.sort_values(["group", "rank"]).reset_index(drop=True)
    return perf, feats, fams, comp, roles


def git_hash():
    h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src/explore/rf_shap.py"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return h, bool(dirty)


def plot(fams, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    order = fams[fams["group"] == "A-456"].sort_values("share")["family"].tolist()
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for off, g, c in ((-0.2, "A-456", "#2a6fbb"), (0.2, "B-456", "#d9822b")):
        f = fams[fams["group"] == g].set_index("family").loc[order]
        ax.barh(y + off, f["share"] * 100, height=0.38, xerr=f["share_sd_fold"] * 100, color=c, label=g,
                error_kw={"elinewidth": 0.8, "capsize": 2})
    ax.set_yticks(y, order)
    ax.set_xlabel("평가 웨이퍼 |SHAP| 평균의 비율 (%) · 막대 끝 = 25폴드 표준편차")
    ax.set_title("변수 계열별 MRR 기여도 (RF, 피처 106개)")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    print("저장:", path)


def plot_roles(roles, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    order = roles[roles["group"] == "A-456"].sort_values("share")["role"].tolist()
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for off, g, c in ((-0.2, "A-456", "#2a6fbb"), (0.2, "B-456", "#d9822b")):
        f = roles[roles["group"] == g].set_index("role").loc[order]
        ax.barh(y - off, f["share"] * 100, height=0.38, xerr=f["share_sd_fold"] * 100, color=c, label=g,
                error_kw={"elinewidth": 0.8, "capsize": 2})
    ax.set_yticks(y, order, fontsize=8.5)
    ax.set_xlabel("묶음 합산 |SHAP|의 비율 (%) · 막대 끝 = 25폴드 표준편차")
    ax.set_title("역할별 MRR 기여도 (RF, 피처 106개)")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    print("저장:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--roles-only", action="store_true",
                    help="역할별 합산 SHAP 파일과 그림만 쓴다 (12/21 결과 파일은 그대로 둔다. RF는 결정적이라 같은 값)")
    args = ap.parse_args()
    out = run(check_only=args.check)
    if out is None:
        print("재현 확인 끝")
        return
    perf, feats, fams, comp, roles = out
    day = datetime.now().strftime("%Y-%m-%d")
    h, dirty = git_hash()
    meta = {
        "date": day, "author": AUTHOR, "script": "src/explore/rf_shap.py", "git_commit": h, "script_dirty": dirty,
        "nature": "사후 탐색 (보고서 1절 근거). 정식 SR·공동 SR 판정은 바꾸지 않음",
        "input": "data/processed/features_v1.csv + feature_families_v1.csv + folds_v1.csv + wafer_table.csv(MRR) + "
                 "results/diagnostics/2026-11-01_박종화_sr_candidates.csv",
        "featureset": dr.FEATURESET, "data": "train+val, 이상치 제외, A-456 940 / B-456 951 (dimred 주 집합)",
        "features": f"dimred.feature_pool() {len(dr.feature_pool())}개",
        "model": "RandomForestRegressor(max_features=1.0, random_state=42, n_estimators=100), 테이블별, 결측=학습 쪽 중앙값",
        "shap": "TreeExplainer, 폴드별 평가 쪽 웨이퍼만, 가법성 assert",
        "folds": "folds_v1 바깥 25폴드 (5반복 x 5)", "seed": SEED,
        "reproduction": "rf_pool RMSE가 2026-11-16_김혜연_FV1_dimred_compare.csv와 1e-6 이내 (assert)",
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "shap": shap.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
    }
    if args.roles_only:
        meta["grouping"] = ("역할별 묶음: 웨이퍼마다 묶음 안 피처의 SHAP을 부호째 더한 뒤 절댓값을 평균. "
                            "비율 = 묶음 값 / 묶음 값의 합 (묶음끼리 상쇄가 있어 개별 합과 다를 수 있음)")
        dr.write(roles, dr.free_path(RESULTS / "diagnostics" / f"{day}_{AUTHOR}_rf_shap_roles.csv"), meta)
        plot_roles(roles, dr.free_path(FIGS / f"{day}_{AUTHOR}_rf_shap_roles.png"))
        print(roles.round(3).to_string(index=False))
        return
    dr.write(perf, dr.free_path(RESULTS / f"{day}_{AUTHOR}_FV1_rf_shap_cv.csv"), meta)
    diag = RESULTS / "diagnostics"
    dr.write(feats, dr.free_path(diag / f"{day}_{AUTHOR}_rf_shap_features.csv"), meta)
    dr.write(fams, dr.free_path(diag / f"{day}_{AUTHOR}_rf_shap_families.csv"), meta)
    dr.write(comp, dr.free_path(diag / f"{day}_{AUTHOR}_rf_shap_ab_compare.csv"), meta)
    fig = FIGS / f"{day}_{AUTHOR}_rf_shap_families.png"
    plot(fams, fig if not fig.exists() else dr.free_path(fig))
    print(comp[["metric", "value"]].to_string(index=False))


if __name__ == "__main__":
    main()
