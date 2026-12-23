"""456 테이블 가상계측 되먹임 제어 (탐색). 계획: docs/plans/2026-12-23_김혜연_vm_456_plan.md

    python -m src.r2r.vm_456            # results/<오늘>_김혜연_FV1_vm_456_{runs,summary}.csv (+yaml),
                                        # results/figures/<오늘>_김혜연_FV1_vm_456_fig.png
    python -m src.r2r.vm_456 --out DIR  # 다른 폴더에 (재현 확인용, DIR/figures 포함)

A-456, B-456 각각 그 테이블 자료만 쓴다. same_table과 같은 시작점·계측 마스크·RF(past_model)를
가상계측(VM)으로 두고, 시작점부터 시간순 재생해 (a) 실측만 run_r2r와 (b) 실측+VM run_r2r_vm을 비교한다.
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

from .controller import measurement_mask, run_r2r, run_r2r_vm
from .data import ROOT, SEED, TABLE, load
from .metrics import regression
from .rate_compare import git_state, sha256, versions
from .same_table import N_RECENT, PHASES, TABLES, cuts_for, load_tables, revealed_past
from .transfer_ab import (FAMILIES_FILE, FEATURES_FILE, HEAD, MAIN_N, RF, RF_PARAMS, eval_start,
                          reset_positions)

PLAN = "docs/plans/2026-12-23_김혜연_vm_456_plan.md"
AUTHOR, TAG = "김혜연", "FV1"
SAME_TABLE_RUNS = "results/2026-12-22_김혜연_FV1_same_table_runs.csv"
RATES = (4, 8, 16)
REF_S = 180.
ALPHA, ALPHA_FAST, ALPHA_C = .2, .5, .2
ALPHA_VMS = (.1, .2)
PRIMARY_ALPHA_VM = .1
REF_ALPHA_VM = .1                     # const·oracle 참고값의 α_vm
JUDGE_RATE, JUDGE_MARGIN, JUDGE_MIN_CUTS = 8, .3, 9
WORSE_MARGIN = .3
CHECK_TOL = 1e-6
# (method, model, featureset, alpha, alpha_vm)
METHODS = (("a", "measured_only", "intercept", ALPHA, 0.),
           ("a_fast", "measured_only", "intercept", ALPHA_FAST, 0.),
           ("b", "measured_vm", "features_v1", ALPHA, ALPHA_VMS[0]),
           ("b", "measured_vm", "features_v1", ALPHA, ALPHA_VMS[1]),
           ("const", "measured_vm_const", "features_v1", ALPHA, REF_ALPHA_VM),
           ("oracle", "measured_oracle", "oracle_label", ALPHA, REF_ALPHA_VM))


# ---------------------------------------------------------------- 한 시작점·비율·위상
def replay(d, cut, rate, phase, pool):
    """{(method, alpha_vm): run DataFrame}, VM 예측, 평가 시작 s, 정보."""
    t0 = d.t_start.iloc[cut]
    rev = revealed_past(d, cut, rate, phase)                       # 학습·초기값 (same_table과 같음)
    assert len(rev) > 0 and (rev.t_end.to_numpy() < t0).all()      # 검증 ③
    s = eval_start(d.iloc[cut:].reset_index(drop=True))
    n = s + MAIN_N
    assert cut + n <= len(d)
    target = d.iloc[cut:cut + n].reset_index(drop=True)
    mask = measurement_mask(len(d), rate, phase)[cut:cut + n]      # 테이블 전체 마스크의 조각
    y = target.MRR.to_numpy(float)
    st, en = target.t_start.to_numpy(), target.t_end.to_numpy()
    vm = RF(pool, impute=True).fit(rev).predict(target)
    recent = rev.sort_values("t_end", kind="stable").tail(N_RECENT)
    base = np.full(n, recent.MRR.mean())
    goal = REF_S * base[0]
    fills = dict(b=vm, const=np.full(n, vm[s:].mean()), oracle=y.copy())

    runs = {}
    for method, _, _, alpha, avm in METHODS:
        if method.startswith("a"):
            runs[(method, avm)] = run_r2r(y, base, st, en, rate, phase, alpha, goal, mask=mask)
        else:
            runs[(method, avm)] = run_r2r_vm(y, base, fills[method], st, en, rate, phase, alpha, avm,
                                             goal, alpha_c=ALPHA_C, mask=mask)
    zero = run_r2r_vm(y, base, vm, st, en, rate, phase, ALPHA, 0., goal, alpha_c=ALPHA_C, mask=mask)
    a = runs[("a", 0.)]
    np.testing.assert_allclose(zero.pred.to_numpy(), a.pred.to_numpy(), rtol=0, atol=1e-12)  # 검증 ②
    for r in runs.values():                                                                    # 검증 ④
        assert (r.measured.to_numpy() == mask).all()
    info = dict(n_train=len(rev), n_replay=n, eval_start=s, n_measured_eval=int(mask[s:].sum()),
                n_measured_replay=int(mask.sum()), base=float(base[0]),
                train_end_max=float(rev.t_end.max()), cut_start=float(t0))
    return runs, vm, y, s, info


def run_rows(tables, pool):
    rows = []
    for g, d in tables.items():
        for cut in cuts_for(len(d)):
            for rate in RATES:
                for phase in PHASES:
                    runs, vm, y, s, info = replay(d, cut, rate, phase, pool)
                    common = dict(group=g, fold=cut, cut_no=cut + 1, rate=rate, phase=phase,
                                  eval_start=s, n_train=info["n_train"], n_replay=info["n_replay"],
                                  measured_eval=info["n_measured_eval"], base=info["base"])
                    for method, model, fs, alpha, avm in METHODS:
                        r = runs[(method, avm)]
                        reg = regression(y[s:], r.pred.to_numpy()[s:])
                        err = r.removal_err_pct.to_numpy()[s:]
                        assert abs(np.sqrt(np.mean(err**2)) - reg["rms_pct"]) < 1e-9
                        rows.append(dict(common, row_type="control", method=method, model=model,
                                         featureset=fs, alpha=alpha, alpha_vm=avm, alpha_c=ALPHA_C
                                         if method not in ("a", "a_fast") else np.nan,
                                         n_eval=reg["n_eval"], mse=reg["mse"], mae=reg["mae"],
                                         rmse=reg["rmse"], rms_pct=reg["rms_pct"],
                                         bias_pct=float(err.mean())))
                    reg = regression(y[s:], vm[s:])
                    rows.append(dict(common, row_type="vm_accuracy", method="vm", model="past_model_rf",
                                     featureset="features_v1", n_eval=reg["n_eval"], mse=reg["mse"],
                                     mae=reg["mae"], rmse=reg["rmse"], rms_pct=reg["rms_pct"],
                                     vm_corr=float(np.corrcoef(y[s:], vm[s:])[0, 1]),
                                     vm_bias=float(np.mean(vm[s:] - y[s:]))))
            print(f"{g} 시작점 {cut + 1} 완료", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 검증 ①
def check_same_table(runs):
    ref = pd.read_csv(ROOT / SAME_TABLE_RUNS)
    ref = ref[(ref.model == "past_model") & ref.rate.isin(RATES)]
    vm = runs[runs.row_type == "vm_accuracy"]
    m = vm.merge(ref, on=["group", "fold", "rate", "phase"], suffixes=("", "_ref"), validate="one_to_one")
    assert len(m) == len(vm) == len(ref) == 2 * 13 * len(RATES) * len(PHASES), (len(m), len(vm), len(ref))
    assert (m.eval_start == m.eval_start_ref).all() and (m.n_train == m.n_train_ref).all()
    diff = float((m.rmse - m.rmse_ref).abs().max())
    assert diff <= CHECK_TOL, diff
    return dict(n_compared=len(m), max_abs_diff_rmse=diff, tol=CHECK_TOL, passed=True)


# ---------------------------------------------------------------- 요약·판정·보조
def summarize(runs, tables, all_wafers):
    ctl = runs[runs.row_type == "control"]
    keys = ["group", "method", "model", "featureset", "alpha", "alpha_vm", "fold", "cut_no", "rate"]
    cm = (ctl.groupby(keys, as_index=False)
          .agg(n_phases=("phase", "size"), rms_pct=("rms_pct", "mean"), rmse=("rmse", "mean"),
               mae=("mae", "mean"), mse=("mse", "mean"), bias_pct=("bias_pct", "mean"),
               n_train=("n_train", "mean"), n_eval=("n_eval", "first")))
    a = cm[cm.method == "a"].set_index(["group", "fold", "rate"]).rms_pct
    cm["diff_vs_a"] = [r.rms_pct - a[(r.group, r.fold, r.rate)] for r in cm.itertuples()]
    cm.insert(0, "row_type", "cut_mean")

    med = (cm.groupby(["group", "method", "model", "featureset", "alpha", "alpha_vm", "rate"], as_index=False)
           .agg(n_cuts=("fold", "size"), rms_pct_median=("rms_pct", "median"),
                rms_pct_min=("rms_pct", "min"), rms_pct_max=("rms_pct", "max"),
                diff_vs_a_median=("diff_vs_a", "median"),
                n_cuts_better_03=("diff_vs_a", lambda x: int((x <= -JUDGE_MARGIN).sum())),
                n_cuts_worse_03=("diff_vs_a", lambda x: int((x >= WORSE_MARGIN).sum()))))
    med.insert(0, "row_type", "table_median")

    vm = runs[runs.row_type == "vm_accuracy"]
    vc = (vm.groupby(["group", "fold", "cut_no", "rate"], as_index=False)
          .agg(n_phases=("phase", "size"), vm_rmse=("rmse", "mean"), vm_corr=("vm_corr", "mean"),
               vm_bias=("vm_bias", "mean"), n_train=("n_train", "mean"), n_eval=("n_eval", "first")))
    vc.insert(0, "row_type", "vm_cut")
    vc["method"], vc["model"], vc["featureset"] = "vm", "past_model_rf", "features_v1"

    judg = []
    for g in TABLES:
        x = cm[(cm.group == g) & (cm.method == "b") & (cm.alpha_vm == PRIMARY_ALPHA_VM)
               & (cm.rate == JUDGE_RATE)].set_index("fold").diff_vs_a      # (b) − (a)
        n_ok = int((x <= -JUDGE_MARGIN).sum())
        passed = n_ok >= JUDGE_MIN_CUTS
        judg.append(dict(row_type="judgment", group=g, method="b", model="measured_vm",
                         featureset="features_v1", alpha=ALPHA, alpha_vm=PRIMARY_ALPHA_VM,
                         rate=JUDGE_RATE, n_cuts=len(x), judge_n_cuts=n_ok, judge_passed=passed,
                         judge_diffs=",".join(f"{c + 1}:{v:+.4f}" for c, v in x.items()),
                         verdict="제어에서도 이득 있음" if passed else "이득 확인 안 됨"))
    return pd.concat([cm, med, vc, pd.DataFrame(judg), worse_rows(cm, tables, all_wafers)],
                     ignore_index=True)


def worse_rows(cm, tables, all_wafers):
    rng = {c: all_wafers[f"start_{c}_w"].max() - all_wafers[f"start_{c}_w"].min()
           for c in HEAD + ("DRESSER",)}
    rows = []
    for g, d in tables.items():
        head = [reset_positions(d, rng, c) for c in HEAD]
        assert head[0] == head[1] == head[2], head
        resets = dict(head=head[0], dresser=reset_positions(d, rng, "DRESSER"))
        x = cm[(cm.group == g) & (cm.method == "b") & (cm.alpha_vm == PRIMARY_ALPHA_VM)
               & (cm.rate == JUDGE_RATE)]
        for r in x[x.diff_vs_a >= WORSE_MARGIN].itertuples():
            s = eval_start(d.iloc[r.fold:].reset_index(drop=True))
            lo, hi = r.fold + s, r.fold + s + MAIN_N
            rec = dict(row_type="worse", group=g, method="b", model="measured_vm",
                       featureset="features_v1", alpha=ALPHA, alpha_vm=PRIMARY_ALPHA_VM,
                       rate=JUDGE_RATE, fold=r.fold, cut_no=r.cut_no, rms_pct=r.rms_pct,
                       diff_vs_a=r.diff_vs_a, eval_from_no=lo + 1, eval_to_no=hi)
            for kind, pos in resets.items():
                before = [p for p in pos if p <= r.fold]
                rec[f"last_{kind}_before_no"] = before[-1] + 1 if before else np.nan
                rec[f"{kind}_in_eval_no"] = ";".join(str(p + 1) for p in pos if lo <= p < hi)
            rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 그림
def plot(summary, path):
    import matplotlib.pyplot as plt
    from .plot_report_figs import BLACK, BLUE, RED, finish, line
    med = summary[summary.row_type == "table_median"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    for i, (g, ax) in enumerate(zip(TABLES, axes)):
        for (meth, avm), label, c, k, ls in ((("a", 0.), "(a) 실측만", BLUE, "s", "--"),
                                             (("b", PRIMARY_ALPHA_VM), "(b) 실측+가상계측", RED, "o", "-"),
                                             (("oracle", REF_ALPHA_VM), "참고: oracle", BLACK, "^", ":")):
            q = med[(med.group == g) & (med.method == meth) & (med.alpha_vm == avm)]
            q = q.set_index("rate").rms_pct_median[list(RATES)]
            line(ax, range(len(RATES)), q, c, k, ls, label)
        ax.set_xticks(range(len(RATES)), [str(r) for r in RATES])
        ax.set_xlabel("계측률 (%)")
        ax.set_ylim(4.5, 10)                      # 패널 이름이 점과 겹치지 않게
        ax.text(.03, .91, f"({'ab'[i]}) {g}", transform=ax.transAxes)
    axes[0].set_ylabel("제거량 오차 (%)")
    finish(fig, axes, path)


# ---------------------------------------------------------------- 실행·기록
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    ap.add_argument("--plot-only", action="store_true", help="저장된 summary csv로 그림만 그린다")
    args = ap.parse_args()
    stem = f"{args.date}_{AUTHOR}_{TAG}_vm_456"
    paths = {k: args.out / f"{stem}_{k}" for k in ("runs", "summary")}
    fig_path = args.out / "figures" / f"{stem}_fig.png"
    if args.plot_only:
        if fig_path.exists():
            sys.exit(f"이미 있음, 덮어쓰지 않는다: {fig_path}")
        import matplotlib
        matplotlib.use("Agg")
        from .plot_report_figs import set_style
        set_style()
        plot(pd.read_csv(paths["summary"].with_suffix(".csv")), fig_path)
        print(fig_path)
        return
    for p in [p.with_suffix(e) for p in paths.values() for e in (".csv", ".yaml")] + [fig_path]:
        if p.exists():
            sys.exit(f"이미 있음, 덮어쓰지 않는다: {p}")
    import matplotlib
    matplotlib.use("Agg")
    from .plot_report_figs import set_style
    set_style()                                   # 글꼴이 없으면 계산 전에 멈춘다
    git = git_state()
    t0 = time.time()
    print("실행 시작", flush=True)
    tables, pool = load_tables()
    runs = run_rows(tables, pool)
    check1 = check_same_table(runs)
    print(f"검증 ① 통과: {check1}", flush=True)
    summary = summarize(runs, tables, pd.concat(load().values()))
    runtime = round(time.time() - t0, 1)
    print(f"완료 {runtime}초, runs {len(runs)}행", flush=True)
    judg = summary[summary.row_type == "judgment"]
    config = dict(
        plan=PLAN, author=AUTHOR, tag=TAG, run_date=args.date, script="src/r2r/vm_456.py",
        command="python -m src.r2r.vm_456", git=git, script_dirty=git["uncommitted_files"] > 0,
        environment=versions(), runtime_sec=runtime, seed=SEED,
        rf=dict(RF_PARAMS, note="same_table past_model과 같음 (학습 n_jobs -1, 예측 n_jobs 1), 결측 = 학습 쪽 중앙값"),
        n_jobs=dict(rf_fit=-1, rf_predict=1),
        inputs={TABLE: sha256(TABLE), FEATURES_FILE: sha256(FEATURES_FILE),
                FAMILIES_FILE: sha256(FAMILIES_FILE), SAME_TABLE_RUNS: sha256(SAME_TABLE_RUNS)},
        scope=("A-456·B-456 각각 그 테이블 train+val, 이상치 제외. test·data/locked/ 미사용. "
               "same_table·A-123 VM 결과를 본 뒤 설계한 탐색 분석"),
        cuts={g: [c + 1 for c in cuts_for(len(d))] for g, d in tables.items()},
        replay="시작점부터 eval_start + 100장 (132 또는 133장), 시작 순서",
        eval="transfer_ab.eval_start 규칙부터 100장 (same_table과 같은 구간)",
        mask=("테이블 전체에 measurement_mask(n, rate, phase) 1회. 시작점 시작 전에 끝난 잰 웨이퍼 = 학습·초기값, "
              "재생 구간 안의 잰 웨이퍼 = 제어 갱신 (mask 인자)"),
        rates=RATES, phases=PHASES, n_recent=N_RECENT,
        base="시작점 전에 끝난 잰 웨이퍼 중 끝난 시각이 가장 늦은 8장 평균 (모든 비교군 공통)",
        target=f"{REF_S}초 × 기본 예측 (상대오차에 영향 없음)",
        methods=dict(a=f"run_r2r, α {ALPHA}", a_fast=f"run_r2r, α {ALPHA_FAST} (참고)",
                     b=f"run_r2r_vm, α {ALPHA}, α_c {ALPHA_C}, α_vm {ALPHA_VMS} (주 {PRIMARY_ALPHA_VM})",
                     const=f"run_r2r_vm, α_vm {REF_ALPHA_VM}, 안 잰 웨이퍼 = 평가 구간 VM 평균 상수 (참고, 실제로 쓸 수 없음)",
                     oracle=f"run_r2r_vm, α_vm {REF_ALPHA_VM}, 안 잰 웨이퍼 = 실측값 (참고, 실제로 쓸 수 없음)"),
        vm="same_table past_model: RF(dimred.feature_pool() 106개, impute=True), 시작점에서 1회 학습. "
           "웨이퍼 k의 VM값은 k가 끝난 뒤 시작하는 웨이퍼부터",
        checks={"1_vm_rmse_equals_same_table": check1,
                "2_alpha_vm_0_equals_a": "모든 시작점·비율·위상에서 pred 차이 ≤ 1e-12 assert 통과",
                "3_train_before_cut": "모든 학습 웨이퍼 t_end < 시작점 웨이퍼 t_start assert 통과",
                "4_same_measured": "모든 비교군의 measured = 같은 마스크 조각 assert 통과"},
        judgment=dict(rate=JUDGE_RATE, alpha_vm=PRIMARY_ALPHA_VM, margin_pctp=JUDGE_MARGIN,
                      min_cuts=JUDGE_MIN_CUTS, n_cuts=13,
                      result={r.group: r.verdict for r in judg.itertuples()},
                      n_pass={r.group: r.judge_n_cuts for r in judg.itertuples()}),
        worse=f"8%, α_vm {PRIMARY_ALPHA_VM}에서 (b) − (a) ≥ {WORSE_MARGIN}%p 시작점과 헤드·드레서 교체 위치. 원인은 단정하지 않음",
        cautions=["same_table과 A-123 VM 결과를 본 뒤 설계한 탐색 분석",
                  "시작점과 위상은 독립 표본이 아님",
                  "기록된 데이터를 재생한 시뮬레이션. 연마 시간을 바꿀 때 MRR이 달라지는 효과는 없음"],
        figure=fig_path.resolve().relative_to(ROOT).as_posix() if ROOT in fig_path.resolve().parents
        else str(fig_path),
        pool=pool)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, frame in (("runs", runs), ("summary", summary)):
        frame.to_csv(paths[key].with_suffix(".csv"), index=False, float_format="%.9g")
        cfg = dict(config, this_file=paths[key].with_suffix(".csv").name, rows=len(frame))
        paths[key].with_suffix(".yaml").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plot(summary, fig_path)
    print(judg[["group", "judge_n_cuts", "n_cuts", "verdict", "judge_diffs"]].to_string(index=False))


if __name__ == "__main__":
    main()
