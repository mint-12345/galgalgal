"""R2R 공통 뼈대 (2026-12-23 김혜연). 구조는 src/r2r_recalibration.py(전준혁 12/19)를 따른다.

data        그룹별 시간순 데이터 로드
predictors  기본 예측기 (mean, rf_start6, 추가 자리)
scenarios   MRR 시나리오 (normal, step, drift, 추가 자리)
controller  run_r2r: 계측 마스크 + EWMA 보정 + 연마 시간·제거량 오차
metrics     구간별 상대오차 RMS, 감지·복귀 장수
repro_1219  12/19 A-123 feedback 표를 이 모듈로 다시 만드는 재현 확인
"""
