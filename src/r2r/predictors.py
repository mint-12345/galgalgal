"""기본 예측기 (R2R 보정 전 예측 base).

규칙: 예측기는 대상 웨이퍼가 시작하기 전에 끝난 웨이퍼만으로 학습한다.
base_predictions()가 이것을 assert로 확인하므로, 예측기는 반드시 이 함수를 거쳐 쓴다.

새 예측기 추가:
    class MyPredictor(Predictor):
        name, featureset = "my_model", "start6"
        def fit(self, train): ...; return self
        def predict(self, target): return np.ndarray (len(target),  > 0)
    PREDICTORS["my_model"] = MyPredictor

시간순 재학습 예측기(XGBoost 재학습, A-123 GP 등)는 웨이퍼마다 학습 집합이 달라진다.
그때는 Predictor.predict_sequential을 구현하고, 웨이퍼 i의 학습 집합으로
available_before(pool, t_start_i)만 쓴다. 기본 구현은 한 번 학습 후 일괄 예측이다.
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .data import FEATURES_START6, SEED


def assert_causal(train, target):
    """학습 웨이퍼가 모두 대상 웨이퍼들의 가장 이른 시작보다 먼저 끝났는지."""
    assert len(train) > 0
    assert train.t_end.max() < target.t_start.min(), "학습 집합에 대상 시작 이후 끝난 웨이퍼가 있음"


def available_before(pool, t):
    """시각 t에 라벨이 공개돼 있는 웨이퍼 (t 이전에 끝남). 시간순 재학습 예측기용."""
    return pool[pool.t_end < t]


class Predictor:
    name = "base"
    featureset = ""

    def fit(self, train):
        raise NotImplementedError

    def predict(self, target):
        raise NotImplementedError

    def predict_sequential(self, train, target):
        """기본: train으로 한 번 학습해 대상 전체를 예측."""
        assert_causal(train, target)
        return self.fit(train).predict(target)


class MeanPredictor(Predictor):
    """학습 평균."""
    name, featureset = "mean", "intercept"

    def fit(self, train):
        self.mean_ = train.MRR.mean()
        return self

    def predict(self, target):
        return np.full(len(target), self.mean_)


class RFStart6(Predictor):
    """시작 시점 소모품 카운터 6개 RF. 12/19 전준혁 설정과 같다."""
    name, featureset = "rf_start6", "start6"
    features = FEATURES_START6

    def __init__(self, n_estimators=200, min_samples_leaf=5, random_state=SEED):
        self.params = dict(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                           random_state=random_state)

    def fit(self, train):
        self.model_ = RandomForestRegressor(**self.params).fit(train[self.features], train.MRR)
        return self

    def predict(self, target):
        return self.model_.predict(target[self.features])


PREDICTORS = {"mean": MeanPredictor, "rf_start6": RFStart6}
# TODO: 시간순 재학습 XGBoost, A-123 GP (predict_sequential 구현)


def base_predictions(predictor, train, target):
    """인과성 assert 후 기본 예측. predictor는 이름(str) 또는 Predictor 인스턴스."""
    if isinstance(predictor, str):
        predictor = PREDICTORS[predictor]()
    assert_causal(train, target)
    p = np.asarray(predictor.predict_sequential(train, target), dtype=float)
    assert p.shape == (len(target),) and (p > 0).all()
    return p
