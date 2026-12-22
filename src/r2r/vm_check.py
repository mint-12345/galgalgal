"""R2R 가상계측 되먹임 사후 진단 (판정 미사용). 계획: docs/plans/2026-12-22_김혜연_r2r_vm_plan.md 결과를 본 뒤.

    python -m src.r2r.vm_check            # results/diagnostics/<오늘>_김혜연_r2r_vm_check.csv (+yaml)

안 잰 웨이퍼 자리에 넣는 값만 바꿔 run_r2r_vm을 돌린다:
  vm (XGBoost VM) / const (평가 215장 VM 평균) / oracle (실측값 = 완벽한 VM, 상한 참고)
const·oracle은 평가 구간 전체를 보고 만든 값이라 실제 공정에서는 쓸 수 없다.
기록 누락 센서(wafer_table의 n_allzero_sensors > 0) 유무별 VM 정확도도 낸다.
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
from .predictors import base_predictions
from .rate_compare import XGB_VERSION, git_state, replacement_events, sha256, versions
from .vm_feedback import (ALPHA, ALPHA_C, AUTHOR, EVENTS, KEYS, N_HEAD, PLAN, RATES, REF_S,
                          segments, vm_predictions, with_vm_features)

ALPHA_VM = .1
FILLS = ("vm", "const", "oracle")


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
    fills = dict(vm=vm, const=np.full(n, vm.mean()), oracle=y.copy())
    windows, _, _ = replacement_events(target, pd.concat(groups.values()))
    assert [w["event"] for w in windows] == list(EVENTS)
    segs = segments(windows, n)

    rows = []
    for rate in RATES:
        res = {k: [] for k in ("a",) + FILLS}
        for phase in range(0, 100 if rate else 1, 2):
            runs = dict(a=run_r2r(y, base, s, e, rate, phase, ALPHA, goal))
            for f in FILLS:
                runs[f] = run_r2r_vm(y, base, fills[f], s, e, rate, phase, ALPHA, ALPHA_VM, goal,
                                     alpha_c=ALPHA_C)
            for k, r in runs.items():
                res[k].append([regression(r.y[a:b], r.pred[a:b])["rms_pct"] for _, a, b in segs])
        a = np.array(res["a"])
        for k in ("a",) + FILLS:
            v = np.array(res[k])
            for j, (name, lo, hi) in enumerate(segs):
                rows.append(dict(row_type="rms", group="A-123", fill=k,
                                 alpha_vm=0. if k == "a" else ALPHA_VM, rate=rate, event=name,
                                 win_start=lo, win_stop=hi, n_eval=hi - lo, n_phases=len(v),
                                 rms_pct=v[:, j].mean(), rms_pct_min=v[:, j].min(),
                                 rms_pct_max=v[:, j].max(), diff_vs_a=(v[:, j] - a[:, j]).mean()))

    # 기록 누락 센서 유무별 VM 정확도 (평가 215장)
    nz = pd.read_csv(ROOT / TABLE, usecols=KEYS + ["n_allzero_sensors"])
    m = target[KEYS].merge(nz, on=KEYS, how="left", validate="one_to_one")
    assert len(m) == n and m.n_allzero_sensors.notna().all()
    missing = m.n_allzero_sensors.to_numpy() > 0
    for name, sel in (("all", np.ones(n, bool)), ("allzero_yes", missing), ("allzero_no", ~missing)):
        rows.append(dict(row_type="vm_accuracy", group="A-123", fill="vm", event=name,
                         n_eval=int(sel.sum()),
                         vm_rmse=float(np.sqrt(np.mean((y[sel] - vm[sel]) ** 2))),
                         mean_rmse=float(np.sqrt(np.mean((y[sel] - base[sel]) ** 2))),
                         vm_corr=float(np.corrcoef(y[sel], vm[sel])[0, 1]) if sel.sum() > 2 else np.nan,
                         vm_mean=float(vm[sel].mean()), y_mean=float(y[sel].mean())))
    info = dict(n_eval=n, n_train=len(train), goal=goal, const_value=float(vm.mean()),
                n_allzero_yes=int(missing.sum()), events=windows)
    return pd.DataFrame(rows), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "diagnostics")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    args = ap.parse_args()
    import xgboost
    if xgboost.__version__ != XGB_VERSION:
        sys.exit(f"xgboost {xgboost.__version__}: {XGB_VERSION}가 필요하다")
    path = args.out / f"{args.date}_{AUTHOR}_r2r_vm_check"
    for ext in (".csv", ".yaml"):
        if path.with_suffix(ext).exists():
            sys.exit(f"이미 있음, 덮어쓰지 않는다: {path.with_suffix(ext)}")
    git = git_state()
    t0 = time.time()
    df, info = run_all(load_start10())
    runtime = round(time.time() - t0, 1)
    config = dict(
        kind="사후 진단 (판정 미사용)", plan=PLAN, author=AUTHOR, run_date=args.date,
        script="src/r2r/vm_check.py", command="python -m src.r2r.vm_check", git=git,
        environment=versions(), runtime_sec=runtime, seed=SEED, n_jobs_xgb=2,
        inputs={TABLE: sha256(TABLE), FEATURES_FILE: sha256(FEATURES_FILE)},
        scope="A-123 train+val, 이상치 제외. test·data/locked/ 미사용. VM 되먹임 결과(PR #37)를 본 뒤의 진단",
        rates=RATES, phase_step=2, alpha=ALPHA, alpha_c=ALPHA_C, alpha_vm=ALPHA_VM,
        fills=dict(vm="XGBoost VM (vm_feedback과 같음)",
                   const=f"평가 215장 VM 평균 {info['const_value']:.4f}의 상수",
                   oracle="실측 MRR (완벽한 가상계측, 상한 참고용)"),
        not_usable=("const(VM 평균)와 oracle(실측값)은 평가 구간 전체를 보고 만든 값이라 "
                    "실제 공정에서는 쓸 수 없다. 비교 참고용이다."),
        allzero=dict(source=f"{TABLE} n_allzero_sensors > 0", n_eval=info["n_eval"],
                     n_missing=info["n_allzero_yes"]),
        events=info["events"], rows=len(df), this_file=path.with_suffix(".csv").name)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False, float_format="%.9g")
    path.with_suffix(".yaml").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    r = df[df.row_type == "rms"].pivot_table(index=["rate", "event"], columns="fill", values="rms_pct")
    print(r.round(2).to_string())
    print(df[df.row_type == "vm_accuracy"][["event", "n_eval", "vm_rmse", "mean_rmse", "vm_corr"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
