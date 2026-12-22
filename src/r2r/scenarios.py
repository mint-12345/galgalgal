"""MRR 시나리오: 관측 MRR y에 변화를 주입한다. 원본 y는 바꾸지 않고 새 배열을 반환한다.

새 시나리오 추가:
    def my_case(y, onset, **kw): z = y.copy(); ...; return z
    SCENARIOS["my_case"] = my_case
"""
import numpy as np


def normal(y, onset, size=-0.10):
    return np.array(y, dtype=float, copy=True)


def step(y, onset, size=-0.10):
    """onset부터 MRR을 (1+size)배 (기본 −10% 급락)."""
    z = normal(y, onset)
    z[onset:] *= 1 + size
    return z


def drift(y, onset, size=-0.10):
    """onset에서 1배, 마지막 웨이퍼에서 (1+size)배까지 선형."""
    z = normal(y, onset)
    z[onset:] *= np.linspace(1., 1 + size, len(z) - onset)
    return z


SCENARIOS = {"normal": normal, "step": step, "drift": drift}
# TODO: 부품 교체 직후 구간 (리셋 웨이퍼 기준 onset), A→B 전환 (④ 전준혁)
