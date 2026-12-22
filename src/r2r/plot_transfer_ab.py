"""④ A→B 재보정 그림 (보고서 2절용). 결과 csv만 읽는다.

    python -m src.r2r.plot_transfer_ab --date 2026-12-22
그림 1: 전환점별 3칸, 공개 B 장수 k 대 주 구간 RMSE (b_mean·rf6·rf_full, rf_bpast 가로 점선)
그림 2: B 진행 순서에 따른 테이블 간 수준 차이 (B 50장 평균 − 직전 A 50장 평균), 헤드·드레서 교체 세로선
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
from .plot_rate_compare import COLORS, GRID, INK, INK2, SURFACE

KS = [0, 1, 2, 4, 8, 16, 32]
SERIES = [("b_mean", "B 평균만", COLORS[0], "o"), ("rf6", "RF (카운터 6개)", COLORS[1], "s"),
          ("rf_full", "RF (센서 포함)", COLORS[2], "^")]
BPAST = ("전환 전 B로 학습한 RF (참고)", INK2)


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def fig1(main, path):
    d = main[(main.row_type == "rmse") & (main.window == "main")]
    cuts = sorted(d.cut_no.unique())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, facecolor=SURFACE)
    pos = {k: i for i, k in enumerate(KS)}
    for ax, c in zip(axes, cuts):
        style(ax)
        x = d[d.cut_no == c]
        for m, label, col, mk in SERIES:
            s = x[x.model == m].dropna(subset=["k"]).sort_values("k")
            ax.plot([pos[int(k)] for k in s.k], s.rmse, color=col, marker=mk, ms=6, lw=2, label=label)
        ref = x[x.model == "rf_bpast"].rmse.iloc[0]
        ax.axhline(ref, color=BPAST[1], ls="--", lw=1.3, label=BPAST[0])
        ax.set_xticks(range(len(KS)), [str(k) for k in KS])
        ax.set_title(f"{int(c)}번째 웨이퍼에서 전환", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("재서 공개한 B 웨이퍼 수(장)", color=INK2, fontsize=9)
    axes[0].set_ylabel("MRR 예측 RMSE (전환 후 33~132번째)", color=INK2, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.02),
               labelcolor=INK)
    fig.suptitle("A 테이블 모델을 B 테이블로 옮길 때: 공개한 B 장수별 예측 오차", x=.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, .08, 1, .95))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig2(level, path):
    blk = level[(level.row_type == "block")].dropna(subset=["diff_b_minus_a"])
    rs = level[level.row_type == "reset"]
    fig, ax = plt.subplots(figsize=(9.5, 3.8), facecolor=SURFACE)
    style(ax)
    ax.axhline(0, color=INK2, lw=.8)
    styles = dict(head=("헤드 부품 교체", "#7a5fc7", "-"), dresser=("드레서 교체", "#b5651d", ":"))
    for kind, (label, col, ls) in styles.items():
        for i, r in enumerate(rs[rs.kind == kind].b_index):
            ax.axvline(r, color=col, ls=ls, lw=1.4, label=label if i == 0 else None)
    xc = (blk.b_from + blk.b_to) / 2
    ax.plot(xc, blk.diff_b_minus_a, color=COLORS[0], marker="o", ms=6, lw=2,
            label="B 50장 평균 − 직전에 끝난 A 50장 평균")
    ax.set_xlabel("B 테이블 진행 순서(장, 시작 순)", color=INK2, fontsize=9)
    ax.set_ylabel("MRR 수준 차이 (B − A)", color=INK2, fontsize=9)
    ax.set_xlim(0, 987)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK, ncol=3,
              bbox_to_anchor=(0, -.18))
    ax.set_title("두 테이블의 MRR 수준 차이는 일정하지 않다", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    args = ap.parse_args()
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    stem = f"{args.date}_김혜연_FV1_transfer_ab"
    out = {k: ROOT / "results" / "figures" / f"{stem}_{k}.png" for k in ("fig1_k_rmse", "fig2_level")}
    for p in out.values():
        if p.exists():
            sys.exit(f"이미 있음, 덮어쓰지 않는다: {p}")
    main_csv = pd.read_csv(ROOT / "results" / f"{stem}_main.csv")
    level = pd.read_csv(ROOT / "results" / "diagnostics" / f"{args.date}_김혜연_transfer_ab_level.csv")
    fig1(main_csv, out["fig1_k_rmse"])
    fig2(level, out["fig2_level"])
    print("\n".join(str(p) for p in out.values()))


if __name__ == "__main__":
    main()
