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
import warnings

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .data import FEATURES_START6, FEATURES_START10, SEED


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


class XGBStart10(Predictor):
    """팀 3.2 고정 설정 XGBoost, 시작 시점 입력 10개 (start 6 + since 4). NaN 그대로."""
    name, featureset = "xgb_start10", "start10"
    features = FEATURES_START10
    params = dict(n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=3, random_state=SEED, n_jobs=2)

    def fit(self, train):
        from xgboost import XGBRegressor
        self.model_ = XGBRegressor(**self.params).fit(train[self.features].to_numpy(float),
                                                      train.MRR.to_numpy(float))
        return self

    def predict(self, target):
        return self.model_.predict(target[self.features].to_numpy(float)).astype(float)


class GPStart10(Predictor):
    """전이학습 T1과 같은 GP 설정, 시작 시점 입력 10개 전부 (select_delta 미사용).
    결측은 학습 쪽 중앙값, 표준화도 학습 쪽 기준. predict 후 sd_(대상), sd_ref_(학습 sd 중앙값)."""
    name, featureset = "gp_start10", "start10"
    features = FEATURES_START10

    def _z(self, df):
        X = df[self.features].to_numpy(float)
        return (np.where(np.isnan(X), self.med_, X) - self.mu_) / self.sd_x_

    def fit(self, train):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
        T = train[self.features].to_numpy(float)
        med = np.nanmedian(T, axis=0)
        self.med_ = np.where(np.isnan(med), 0.0, med)
        T = np.where(np.isnan(T), self.med_, T)
        self.mu_, self.sd_x_ = T.mean(0), T.std(0)
        self.sd_x_[self.sd_x_ == 0] = 1.0
        kernel = (ConstantKernel(1.0, (1e-2, 1e2)) * RBF(np.ones(T.shape[1]), (1e-2, 1e2))
                  + WhiteKernel(1.0, (1e-3, 10.0)))
        self.model_ = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=5,
                                               random_state=SEED)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.model_.fit(self._z(train), train.MRR.to_numpy(float))
        self.n_warnings_ = len(w)
        self.sd_ref_ = float(np.median(self.model_.predict(self._z(train), return_std=True)[1]))
        return self

    def predict(self, target):
        mean, self.sd_ = self.model_.predict(self._z(target), return_std=True)
        return mean


PREDICTORS = {"mean": MeanPredictor, "rf_start6": RFStart6,
              "xgb_start10": XGBStart10, "gp_start10": GPStart10}
# TODO: 시간순 재학습 예측기 (predict_sequential 구현)


def base_predictions(predictor, train, target):
    """인과성 assert 후 기본 예측. predictor는 이름(str) 또는 Predictor 인스턴스."""
    if isinstance(predictor, str):
        predictor = PREDICTORS[predictor]()
    assert_causal(train, target)
    p = np.asarray(predictor.predict_sequential(train, target), dtype=float)
    assert p.shape == (len(target),) and (p > 0).all()
    return p
