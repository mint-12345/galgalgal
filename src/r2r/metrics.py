"""R2R 평가 지표. 정의는 src/r2r_recalibration.py의 metrics()·event_metrics()와 같다."""
import numpy as np

TOL_PCT = 5        # 경보·복귀 허용 오차 (탐색 기준)
SUSTAINED = 5      # 복귀 판정 연속 장수


def regression(y, pred):
    """MRR 오차와 상대오차 RMS(%). rms_pct = 제거량 상대오차 RMS와 같은 양 (y/pred − 1)."""
    y, p = np.asarray(y, float), np.asarray(pred, float)
    assert (p > 0).all()
    e = y - p
    return dict(n_eval=len(e), mse=np.mean(e**2), mae=np.mean(abs(e)),
                rmse=np.sqrt(np.mean(e**2)), rms_pct=100 * np.sqrt(np.mean((y / p - 1)**2)))


def segment_rms_pct(run, start=0, stop=None):
    """run_r2r 결과의 [start, stop) 구간 상대오차 RMS(%)."""
    seg = run.iloc[start:stop]
    return regression(seg.y, seg.pred)["rms_pct"]


def events(errors, mask, starts, ends, onset, tol=TOL_PCT, sustained=SUSTAINED):
    """감지 장수, 복귀 장수 (onset부터 셈), 주입 전 오경보.

    감지: onset 이후 계측 웨이퍼 중 |오차| > tol인 실측이 처음 도착(가장 이른 종료)한 뒤
          시작하는 첫 웨이퍼까지의 장수.
    복귀: 그 웨이퍼부터 sustained장 연속 |오차| ≤ tol인 구간의 마지막 장까지 (사후 전체 관측).
    """
    errors, mask = np.asarray(errors, float), np.asarray(mask, bool)
    alerts = mask & (np.abs(errors) > tol)
    hit = np.flatnonzero(alerts & (np.arange(len(mask)) >= onset))
    result = dict(detect_runs=np.nan, recover_runs=np.nan,
                  false_count=alerts[:onset].sum(), pre_count=mask[:onset].sum())
    if len(hit):
        available = np.searchsorted(starts, ends[hit].min(), side="right")
        result["detect_runs"] = available - onset
        for j in range(available + sustained - 1, len(errors)):
            if np.all(np.abs(errors[j - sustained + 1:j + 1]) <= tol):
                result["recover_runs"] = j + 1 - onset
                break
    return result


def run_events(run, onset, **kw):
    return events(run.removal_err_pct.to_numpy(), run.measured.to_numpy(),
                  run.start.to_numpy(), run.end.to_numpy(), onset, **kw)
