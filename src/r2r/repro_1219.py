"""12/19 A-123 feedback 표(전준혁)를 src/r2r 모듈로 다시 만들어 행 단위로 비교한다.

결과 파일을 만들지 않는다. 비교 대상 csv를 인자로 받아 차이만 출력한다.
    python -m src.r2r.repro_1219 --orig <폴더>/2026-12-19_전준혁_S_a123_feedback.csv
"""
import argparse

import numpy as np
import pandas as pd

from .controller import run_r2r
from .data import load, split_at
from .metrics import regression, run_events, segment_rms_pct
from .predictors import base_predictions
from .scenarios import SCENARIOS

N_HEAD = 216
RATES = (0, 2, 4, 8, 16)
REF_S = 180.
# 12/19 표의 모델 이름 ↔ 새 예측기 이름 (순서도 12/19와 같게)
MODEL_NAMES = {"rf_start6": "start_RF", "mean": "mean"}
FEATURESET = {"rf_start6": "start6", "mean": "intercept"}
NUMERIC_TOL = dict(rtol=1e-10, atol=1e-12)


def a123_feedback(groups=None):
    d = (groups or load())["A-123"]
    train, target = split_at(d, N_HEAD)
    s, e = target.t_start.to_numpy(), target.t_end.to_numpy()
    n = len(s)
    onset = n // 2
    goal = REF_S * train.MRR.mean()          # 학습 평균 속도로 180초 연마할 양
    rows = []
    for pname in MODEL_NAMES:
        base = base_predictions(pname, train, target)
        for case in ("normal", "step", "drift"):
            y = SCENARIOS[case](target.MRR.to_numpy(), onset)
            for rate in RATES:
                for alpha in ((.2, .5) if rate else (.2,)):
                    for phase in range(0, 100 if rate else 1, 2):
                        run = run_r2r(y, base, s, e, rate, phase, alpha, goal)
                        ev = run_events(run, onset)
                        if case == "normal":
                            ev.update(detect_runs=np.nan, recover_runs=np.nan)
                        rows.append(dict(
                            group="A-123", model=MODEL_NAMES[pname], fold=0, n_train=len(train),
                            featureset=FEATURESET[pname], case=case, rate=rate, alpha=alpha,
                            phase=phase, measured=run.measured.sum(),
                            mean_abs_adjust_s=np.abs(run.time_s - REF_S).mean(),
                            post_pct=segment_rms_pct(run, onset),
                            **regression(run.y, run.pred), **ev))
    return pd.DataFrame(rows)


def compare(new, orig, **tol):
    """(일치 여부, 열별 최대 절대 차이). 키·문자열 열은 정확히, 수치 열은 허용 오차로."""
    tol = tol or NUMERIC_TOL
    assert list(new.columns) == list(orig.columns), (list(new.columns), list(orig.columns))
    assert len(new) == len(orig)
    text = [c for c in orig.columns if not pd.api.types.is_numeric_dtype(orig[c])]
    num = [c for c in orig.columns if c not in text]
    ok = all((new[c].astype(str).to_numpy() == orig[c].astype(str).to_numpy()).all() for c in text)
    diff = {}
    for c in num:
        a, b = new[c].to_numpy(float), orig[c].to_numpy(float)
        ok &= bool(np.allclose(a, b, equal_nan=True, **tol))
        both = ~(np.isnan(a) & np.isnan(b))
        diff[c] = float(np.nanmax(np.abs(a[both] - b[both]))) if both.any() else 0.
    return ok, diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True, help="12/19 스크립트 출력 S_a123_feedback.csv")
    args = ap.parse_args()
    orig = pd.read_csv(args.orig)
    new = a123_feedback()
    # 12/19 csv는 float_format="%.9g"로 저장됐다 → 같은 형식으로 왕복시킨 뒤 비교
    new = pd.read_csv(pd.io.common.StringIO(new.to_csv(index=False, float_format="%.9g")))
    ok, diff = compare(new, orig)
    print("행", len(new), "일치" if ok else "불일치")
    for c, v in diff.items():
        print(f"  {c:20s} 최대 |차이| {v:.3g}")


if __name__ == "__main__":
    main()
