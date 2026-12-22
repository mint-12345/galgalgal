"""R2R 사후 진단: 계측 0%에서 예측기별 예측 수준과 이상 방향의 영향 (판정에 쓰지 않음).

    python -m src.r2r.level_check     # results/diagnostics/<오늘>_김혜연_r2r_level_check.csv (+yaml)

A-123, rate_compare와 같은 분할(앞 216 학습, 뒤 215 평가, onset 107), onset 이후 108장.
계측 0%면 보정값이 0이라 예측 = 기본 예측이다 (run_r2r와 같음).
- 예측 평균, 실제 평균, 예측-실제 상관 (피어슨)
- 상대오차 RMS = 100·sqrt(mean((y_s/예측 − 1)²)), y_s = y, 0.9y(급락과 같음), 1.1y(반대 방향)
- 수준 맞춤: 예측에서 자기 평균을 빼고 mean 예측기 값(학습 평균)을 더한 뒤의 RMS (정상, 0.9y)
train+val만 쓴다. 기존 파일이 있으면 멈춘다.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FEATURES_FILE, ROOT, SEED, TABLE, load_start10, split_at
from .predictors import base_predictions
from .rate_compare import FEATURESETS, N_HEAD, git_state, sha256, versions

MODELS = ("mean", "rf_start6", "xgb_start10")


def rms(y, p):
    return 100 * np.sqrt(np.mean((y / p - 1) ** 2))


def check(groups):
    train, target = split_at(groups["A-123"], N_HEAD)
    onset = len(target) // 2
    y = target.MRR.to_numpy(float)[onset:]
    preds = {m: base_predictions(m, train, target)[onset:] for m in MODELS}
    ref = preds["mean"].mean()
    rows = []
    for m, p in preds.items():
        q = p - p.mean() + ref
        rows.append(dict(group="A-123", model=m, featureset=FEATURESETS[m], n_train=len(train),
                         n_eval=len(y), onset=onset, pred_mean=p.mean(), actual_mean=y.mean(),
                         # 상수 예측(mean)은 상관이 정의되지 않음 (std는 부동소수점 오차로 0이 아닐 수 있어 ptp로 판별)
                         corr=np.corrcoef(p, y)[0, 1] if np.ptp(p) > 0 else np.nan,
                         rms_normal=rms(y, p), rms_x09=rms(.9 * y, p), rms_x11=rms(1.1 * y, p),
                         level_ref=ref, rms_level_normal=rms(y, q), rms_level_x09=rms(.9 * y, q)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.date.today().isoformat())
    args = ap.parse_args()
    path = ROOT / "results" / "diagnostics" / f"{args.date}_김혜연_r2r_level_check"
    if path.with_suffix(".csv").exists() or path.with_suffix(".yaml").exists():
        sys.exit(f"이미 있음, 덮어쓰지 않는다: {path}")
    git = git_state()
    out = check(load_start10())
    out.to_csv(path.with_suffix(".csv"), index=False, float_format="%.9g")
    cfg = dict(kind="사후 진단 (판정에 쓰지 않음)", author="김혜연", run_date=args.date,
               script="src/r2r/level_check.py", command="python -m src.r2r.level_check",
               purpose="보고서 3절 결과 ② 해석 확인: 낮은 계측률에서 모델 간 차이가 초기 예측 수준과 이상 방향의 영향인지",
               related_plan="docs/plans/2026-12-22_김혜연_r2r_rate_plan.md (이 진단은 계획 밖)",
               related_results="results/2026-12-22_김혜연_FV1_r2r_rate_{runs,summary}.csv",
               git=git, environment=versions(), seed=SEED,
               inputs={TABLE: sha256(TABLE), FEATURES_FILE: sha256(FEATURES_FILE)},
               scope="A-123 train+val, 이상치 제외. test·data/locked/ 미사용",
               setting="계측 0% (예측 = 기본 예측), onset 이후 108장",
               definitions=dict(rms="100·sqrt(mean((y_s/pred − 1)²))", x09="y_s = 0.9·y (step과 같음)",
                                x11="y_s = 1.1·y (반대 방향, 시나리오 밖)",
                                level="pred − mean(pred) + level_ref, level_ref = mean 예측기 값(학습 평균)",
                                corr="피어슨, 예측 대 실제 y"),
               rows=len(out))
    path.with_suffix(".yaml").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
