"""R2R 시간순 재생: 계측 마스크 → EWMA 보정 → 연마 시간 → 제거량 상대오차.

12/19 replay()와 같은 규칙:
- 계측 대상은 시작 순서(행 번호)만으로 정한다: rate %, 시작 위상 phase.
- 계측 웨이퍼의 실측값은 그 웨이퍼가 끝난 뒤(end < 다음 웨이퍼 start) 시작하는 웨이퍼부터 반영한다.
- 보정량 state ← state + alpha·(y − base − state), 실측이 끝난 순서로 갱신.
- 예측 = base + state, 연마 시간 = target / 예측, 제거량 = 시간 × 실제 MRR.

비교군은 같은 함수로 돈다: 제어 없음 = rate 0, 평균+EWMA = base에 mean, 모델+EWMA = base에 모델.
"""
import numpy as np
import pandas as pd


def measurement_mask(n, rate, phase):
    """rate(%)·phase(0~99)로 n장 중 계측할 웨이퍼. 12/19와 같은 결정적 규칙."""
    return np.diff((phase + rate * np.arange(n + 1)) // 100).astype(bool)


def run_r2r(y, base_pred, starts, ends, rate, phase, alpha, target, sigma=None, mask=None,
            sigma_ref=None):
    """웨이퍼별 결과 DataFrame.

    y, base_pred, starts, ends: 시작 순서로 정렬된 길이 n 배열 (starts는 오름차순)
    rate, phase: 계측 비율(%)과 시작 위상. mask를 주면 그 마스크를 대신 쓴다 (샘플링 정책용).
    alpha: EWMA 가중치. target: 목표 제거량 (MRR 단위 × 초).
    sigma: None이면 12/19와 동일. 길이 n의 예측 표준편차를 주면 계측 웨이퍼 k의 가중을
           α_k = clip(α·sigma_ref²/sigma_k², 0, 1)로 바꾼다 (계획 2026-12-22 4절). sigma_ref 필수.
    """
    if sigma is not None:
        sigma = np.asarray(sigma, float)
        assert sigma_ref is not None and sigma_ref > 0 and (sigma > 0).all()
        gains = np.clip(alpha * sigma_ref**2 / sigma**2, 0., 1.)
    else:
        assert sigma_ref is None
        gains = None
    y, base = np.asarray(y, float), np.asarray(base_pred, float)
    starts, ends = np.asarray(starts), np.asarray(ends)
    n = len(y)
    assert base.shape == starts.shape == ends.shape == (n,)
    assert (np.diff(starts) >= 0).all() and (ends >= starts).all()
    mask = measurement_mask(n, rate, phase) if mask is None else np.asarray(mask, bool)
    assert mask.shape == (n,)

    ids = np.flatnonzero(mask)
    ids = ids[np.argsort(ends[ids], kind="stable")]
    state, j = 0., 0
    adjust = np.empty(n)
    n_used = np.empty(n, dtype=int)
    for i, t in enumerate(starts):
        while j < len(ids) and ends[ids[j]] < t:
            k = ids[j]
            a = alpha if gains is None else gains[k]
            state += a * (y[k] - base[k] - state)
            j += 1
        adjust[i] = state
        n_used[i] = j
    pred = base + adjust
    time = target / pred
    return pd.DataFrame(dict(
        y=y, base=base, adjust=adjust, pred=pred, measured=mask, n_labels_used=n_used,
        time_s=time, removal_err_pct=100 * (time * y / target - 1),
        start=starts, end=ends))
