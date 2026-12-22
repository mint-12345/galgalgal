# R2R 공통 뼈대 (`src/r2r/`)

2026-12-23 김혜연 · 기준 코드 `src/r2r_recalibration.py`(전준혁 12/19, 수정 없음) · train+val만, 이상치 제외

③ 계측 비율 비교와 ④ A→B 재보정·이상 신호가 같은 코드 위에서 돌도록 12/19 구현을 모듈로 나눴다. 이번 단계는 뼈대와 재현 확인까지이고, 새 결과는 만들지 않았다.

## 모듈

| 파일 | 내용 |
|---|---|
| `data.py` | `load()`: 그룹별 시작 시각 순 표 (12/19와 같은 필터·assert). `split_at(d, n)`: 앞 n장 중 대상 시작 전에 끝난 것 = 학습 |
| `predictors.py` | `base_predictions(이름 또는 인스턴스, train, target)`: 인과성 assert 후 기본 예측. `mean`, `rf_start6` |
| `scenarios.py` | `SCENARIOS[이름](y, onset, size=-0.10)`: `normal`, `step`, `drift` |
| `controller.py` | `run_r2r(...)`: 계측 마스크, EWMA 보정, 연마 시간, 제거량 오차 |
| `metrics.py` | `regression`, `segment_rms_pct`(구간 상대오차 RMS), `events`·`run_events`(감지·복귀 장수) |
| `repro_1219.py` | 12/19 A-123 feedback 표를 이 모듈로 다시 만들어 비교 (파일 출력 없음) |

## `run_r2r(y, base_pred, starts, ends, rate, phase, alpha, target, sigma=None, mask=None)`

- **입력:** 시작 순서로 정렬된 길이 n 배열 `y`(실제 MRR), `base_pred`, `starts`, `ends`.
  - `rate`(%)·`phase`(0~99): 계측 위치를 행 번호만으로 정한다. `mask`를 주면 그것을 대신 쓴다 (샘플링 정책용).
  - `target`: 목표 제거량 (12/19는 180초 × 학습 평균 MRR).
  - `sigma`: 불확실성 가중 자리. 지금은 `None`만 지원한다.
- **규칙:** 계측 웨이퍼 k의 실측은 `ends[k] < starts[i]`인 웨이퍼 i부터 반영한다.
  보정량은 `state += alpha·(y_k − base_k − state)`(끝난 순서대로), 예측은 `base + state`, 시간은 `target / 예측`이다.
- **출력:** 웨이퍼별 DataFrame `y, base, adjust, pred, measured, n_labels_used, time_s, removal_err_pct, start, end`.
- **비교군:** 같은 함수 하나로 돈다. 제어 없음은 `rate=0`, 평균+EWMA는 `base=mean`, 모델+EWMA는 `base=rf_start6` 등.

```python
from src.r2r.data import load, split_at
from src.r2r.predictors import base_predictions
from src.r2r.scenarios import SCENARIOS
from src.r2r.controller import run_r2r
from src.r2r.metrics import segment_rms_pct, run_events

train, target = split_at(load()["A-123"], 216)
onset = len(target) // 2
y = SCENARIOS["step"](target.MRR.to_numpy(), onset)
base = base_predictions("rf_start6", train, target)
run = run_r2r(y, base, target.t_start.to_numpy(), target.t_end.to_numpy(),
              rate=8, phase=0, alpha=.2, target=180 * train.MRR.mean())
segment_rms_pct(run, onset), run_events(run, onset)
```

## 추가하는 방법 (④용 예시)

```python
# 예측기: A-456으로 학습한 RF를 B-456 대상에 (assert_causal은 base_predictions가 확인)
from src.r2r.predictors import RFStart6, PREDICTORS, base_predictions
g = load(); b = g["B-456"].iloc[495:]; a = g["A-456"]
base = base_predictions(RFStart6(), a[a.t_end < b.t_start.iloc[0]], b)

# 시나리오: 함수 하나를 등록한다 (원본 y를 바꾸지 말고 새 배열을 반환)
from src.r2r.scenarios import SCENARIOS
def offset(y, onset, size=-0.10):
    z = np.array(y, float); z[onset:] += size * z[:onset].mean(); return z
SCENARIOS["offset"] = offset
```

웨이퍼마다 다시 학습하는 예측기(XGBoost 시간순 재학습, A-123 GP)는 `Predictor.predict_sequential`을 구현하고, 웨이퍼 i의 학습 집합으로 `available_before(pool, t_start_i)`만 쓴다.

## 재현 확인

12/19 스크립트를 저장소 밖에서 다시 실행한 결과와 새 모듈 결과를 비교했다 (`python -m src.r2r.repro_1219 --orig <csv>`).

| 비교 | 결과 |
|---|---|
| A-123 feedback 2,406행 × 21열 (rtol 1e-10, atol 1e-12) | 전부 일치 (최대 차이 0, 비트 단위로 같음) |
| 8% 급락, 후반 상대오차 RMS: RF / 평균 | 5.99% / 5.93% (5.989 / 5.929) |
| 계측률 2·4·8·16%: 급락 감지 중앙값 | 30 / 15 / 8 / 4장 |
| 계측률 2·4·8·16%: 복귀한 설정 수 | 0 / 32 / 50 / 50 |

**참고:** 12/19 스크립트를 이 환경(Python 3.13.2, scikit-learn 1.9.1, numpy 2.5.3)에서 다시 돌리면 커밋된 csv와 RF 행만 조금 다르다.
- 평균 예측기 행은 완전히 같다.
- RF 행의 차이: feedback의 MRR RMSE는 최대 0.009, A→B offset은 최대 0.61.
- 입력과 코드는 같으므로 실행 환경 차이로 보인다. 12/19 yaml에 라이브러리 버전이 없어서 확정하지는 못했다.
- 위 표의 보고서 수치는 소수 둘째 자리까지 같다.

테스트 `tests/test_r2r_core.py`가 확인하는 것:
- 12/19 행 단위 재현과 위 요약값
- 미래 라벨·미계측 라벨을 바꿔도 예측이 같음 (누수를 일부러 넣으면 실패하는 것을 확인함)
- 학습 집합 시간 겹침 시 assert
- `rate=0`이면 예측 = 기본 예측
- 시나리오·지표가 12/19 함수와 같음

## 아직 안 한 것

- ③ 계측 비율 비교 본 실험: 계획을 먼저 고정한 뒤 실행한다.
- 새 예측기 (시간순 재학습 XGBoost, A-123 GP), `sigma` 가중
- 시나리오 추가 (부품 교체 직후 구간, A→B 전환), 12/19의 A→B offset 실험(`transfer`) 이식
