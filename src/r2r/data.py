"""그룹별 시간순 웨이퍼 데이터. 필터·assert는 src/r2r_recalibration.load()와 같다.

test 웨이퍼와 data/locked/는 읽지 않는다 (split ∈ {train, val}, is_outlier = 0).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLE = "data/processed/wafer_table.csv"
SEED = 42
FEATURES_START6 = [f"start_{x}_w" for x in
                   ("BACKING_FILM", "DRESSER", "POLISH_TABLE", "DRESSER_TABLE", "MEMBRANE", "PSHEET")]
COLUMNS = ["WAFER_ID", "STAGE", "group", "split", "is_outlier", "MRR", "t_start",
           "t_end", "dur_POLISH_s1", "dur_POLISH_s2"] + FEATURES_START6
EXPECTED_SIZES = {"A-123": 431, "A-456": 983, "B-456": 987}


def load(table=TABLE):
    """{group: 시작 시각 순 DataFrame}. 행 번호 = 그룹 안 시작 순서."""
    w = pd.read_csv(ROOT / table, usecols=COLUMNS)
    w = w[w.split.isin(["train", "val"]) & (w.is_outlier == 0)].sort_values("t_start")
    assert w.groupby("group").size().to_dict() == EXPECTED_SIZES
    assert not w.duplicated(["WAFER_ID", "STAGE"]).any()
    assert w[FEATURES_START6 + ["MRR"]].notna().all().all() and (w.t_end >= w.t_start).all()
    return {g: d.reset_index(drop=True) for g, d in w.groupby("group")}


FEATURES_FILE = "data/processed/features_v1.csv"
# since_POLISH_TABLE_w는 리셋 누락 오류 열이라 제외 (#24)
SINCE4 = [f"since_{x}_w" for x in ("BACKING_FILM", "DRESSER", "MEMBRANE", "PSHEET")]
FEATURES_START10 = FEATURES_START6 + SINCE4


def load_start10(table=TABLE, features=FEATURES_FILE):
    """load() + features_v1의 since_* 4개를 키로 병합. MRR은 wafer_table 것만 쓴다."""
    groups = load(table)
    f = pd.read_csv(ROOT / features, usecols=["WAFER_ID", "STAGE"] + SINCE4)
    assert not f.duplicated(["WAFER_ID", "STAGE"]).any()
    out = {}
    for g, d in groups.items():
        m = d.merge(f, on=["WAFER_ID", "STAGE"], how="left", validate="one_to_one")
        assert len(m) == len(d) and (m.t_start.to_numpy() == d.t_start.to_numpy()).all()
        out[g] = m
    return out


def split_at(d, n_head):
    """앞 n_head장 중 대상 첫 웨이퍼 시작 전에 끝난 것 = 학습, 나머지 = 대상 (12/19 feedback과 같음)."""
    start = d.t_start.iloc[n_head]
    train = d.iloc[:n_head].loc[lambda x: x.t_end < start]
    target = d.iloc[n_head:]
    return train, target
