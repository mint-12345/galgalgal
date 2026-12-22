"""같은 테이블 과거 모델 그림 (보고서 2절용). summary csv만 읽는다.

    python -m src.r2r.plot_same_table --date 2026-12-22
테이블별 2칸: 과거 라벨 공개 비율 대 RMSE. 선 = 시작점 13곳 중앙값, 옅은 점 = 시작점별 값(위상 평균).
기존 파일이 있으면 멈춘다.
"""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ROOT
from .plot_rate_compare import COLORS, INK, INK2, SURFACE
from .plot_transfer_ab import style

RATES = [4, 8, 16, 100]
SERIES = [("recent_mean", "최근 잰 8장 평균", COLORS[0], "o"),
          ("past_mean", "공개된 과거 전체 평균", COLORS[3], "D"),
          ("past_model", "과거 자료로 만든 센서 모델(RF)", COLORS[2], "^")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    args = ap.parse_args()
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    path = ROOT / "results" / "figures" / f"{args.date}_김혜연_FV1_same_table_fig.png"
    if path.exists():
        sys.exit(f"이미 있음, 덮어쓰지 않는다: {path}")
    s = pd.read_csv(ROOT / "results" / f"{args.date}_김혜연_FV1_same_table_summary.csv")
    cm, med = s[s.row_type == "cut_mean"], s[s.row_type == "table_median"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, facecolor=SURFACE)
    rng = np.random.default_rng(0)
    off = dict(zip([m for m, *_ in SERIES], (-.18, 0., .18)))
    for ax, g in zip(axes, ("A-456", "B-456")):
        style(ax)
        for m, label, col, mk in SERIES:
            pts = cm[(cm.group == g) & (cm.model == m)]
            x = pts.rate.map(RATES.index) + off[m] + rng.uniform(-.05, .05, len(pts))
            ax.scatter(x, pts.rmse, color=col, alpha=.22, s=14, marker=mk, linewidths=0)
            line = med[(med.group == g) & (med.model == m)].set_index("rate").reindex(RATES)
            ax.plot(np.arange(len(RATES)) + off[m], line.rmse_median, color=col, marker=mk, ms=7, lw=2,
                    label=label)
        ax.set_xticks(range(len(RATES)), [f"{r}%" for r in RATES])
        ax.set_xlabel("과거 웨이퍼 중 잰 비율", color=INK2, fontsize=9)
        ax.set_title(f"{g} 테이블", color=INK, fontsize=11, loc="left")
    axes[0].set_ylabel("MRR 예측 RMSE (시작점 후 33~132번째)", color=INK2, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.02),
               labelcolor=INK)
    fig.suptitle("같은 테이블의 과거 자료: 선은 시작점 13곳 중앙값, 옅은 점은 시작점별 값", x=.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, .08, 1, .95))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    print(path)


if __name__ == "__main__":
    main()
