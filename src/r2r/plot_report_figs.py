"""보고서 2·3절 그림 1~4 (논문 형식). 커밋된 결과 csv만 읽는다.

    python -m src.r2r.plot_report_figs --date 2026-12-22
그림 1 같은 테이블, 그림 2 A→B, 그림 3 급락 알아챔·회복, 그림 4 계측률별 오차.
기존 파일이 있으면 멈춘다.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
RED, BLUE, BLACK = "#C0392B", "#1F5FA8", "#222222"
FONTS = ["Times New Roman", "Liberation Serif", "Batang", "Noto Serif CJK KR"]
MIN_RECOVERED = 10


def set_style():
    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in FONTS if f in have]
    if not {"Batang", "Noto Serif CJK KR"} & set(fonts):
        sys.exit("한글 명조 글꼴(Batang)이 없음")
    plt.rcParams.update({
        "font.family": fonts, "mathtext.fontset": "stix", "font.size": 10,
        "axes.linewidth": .8, "axes.unicode_minus": False, "legend.frameon": False,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})


def line(ax, x, y, color, marker, ls, label):
    ax.plot(x, y, color=color, marker=marker, ls=ls, lw=1.2, ms=5, label=label,
            mfc=color if marker == "o" else "white")


def finish(fig, axes, path, ncol=3, top=.93, dy=1.02, **kw):
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=ncol, loc="upper center", bbox_to_anchor=(.53, dy), **kw)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig1(s, path):
    rates = [4, 8, 16, 100]
    med = s[s.row_type == "table_median"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    for i, (g, ax) in enumerate(zip(("A-456", "B-456"), axes)):
        for m, label, c, k, ls in (("past_model", "센서 모델", RED, "o", "-"),
                                   ("recent_mean", "최근 8장 평균", BLUE, "s", "--"),
                                   ("past_mean", "계측한 과거 전체 평균", BLACK, "^", ":")):
            q = med[(med.group == g) & (med.model == m)].set_index("rate").rmse_median[rates]
            line(ax, range(4), q, c, k, ls, label)
        ax.set_xticks(range(4), [str(r) for r in rates])
        ax.set_xlabel("과거 웨이퍼 중 계측 비율 (%)")
        ax.set_ylim(3, 11)
        ax.text(.03, .91, f"({'ab'[i]}) {g}", transform=ax.transAxes)
    axes[0].set_ylabel("RMSE 중앙값")
    finish(fig, axes, path)


def fig2(a, path):
    a = a[(a.row_type == "rmse") & (a.window == "main")]
    ks = [0, 1, 2, 4, 8, 16, 32]
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.6), sharey=True)
    for i, (cut, ax) in enumerate(zip(sorted(a.cut_no.unique()), axes)):
        d = a[a.cut_no == cut]
        for m, label, c, k, ls in (("rf_full", "A 모델 + 수준 보정", RED, "o", "-"),
                                   ("b_mean", "B 평균", BLUE, "s", "--")):
            q = d[d.model == m].sort_values("k")
            line(ax, [ks.index(int(v)) for v in q.k], q.rmse, c, k, ls, label)
        ax.axhline(d[d.model == "rf_bpast"].rmse.iloc[0], color=BLACK, lw=1, ls=":",
                   label="전환 전 B 자료 모델")
        ax.set_xticks(range(7), [str(k) for k in ks])
        ax.set_xlabel("계측한 B 웨이퍼 수")
        ax.set_ylim(2, 21)
        ax.text(.95, .9, f"({'abc'[i]}) {int(cut)}번째", transform=ax.transAxes, ha="right")
    axes[0].set_ylabel("RMSE")
    finish(fig, axes, path)


PRED = (("mean", "평균+EWMA", BLUE, "s", "--"), ("rf_start6", "RF+EWMA", RED, "o", "-"),
        ("xgb_start10", "XGBoost+EWMA", BLACK, "^", ":"))


def fig3(r, path):
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.35))
    r = r[(r.case == "step") & (r.rate > 0)]
    for i, (col, ylim, ax) in enumerate(zip(("median_detect", "median_recover"),
                                            ((0, 36), (0, 95)), axes)):
        for m, label, c, k, ls in PRED:
            q = r[r.model == m].sort_values("rate")
            if col == "median_recover":
                q = q[q.recovered >= MIN_RECOVERED]
            line(ax, q.rate, q[col], c, k, ls, label)
        ax.set_xticks([2, 4, 8, 16])
        ax.set_xlim(0, 18)
        ax.set_xlabel("계측률 (%)")
        ax.set_ylim(*ylim)
        ax.text(.94, .89, f"({'ab'[i]})", transform=ax.transAxes, ha="right")
    axes[0].set_ylabel("웨이퍼 수 (장)")
    finish(fig, axes, path, top=.92, dy=1.03, fontsize=8, columnspacing=.8, handlelength=1.8,
           handletextpad=.4)


def fig4(r, path):
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.6), sharey=True)
    for i, (case, title, ax) in enumerate(zip(("normal", "step", "drift"),
                                              ("정상", "급락", "점진 하락"), axes)):
        for m, label, c, k, ls in PRED:
            q = r[(r.case == case) & (r.model == m)].sort_values("rate")
            line(ax, q.rate, q.post_pct, c, k, ls, label)
        ax.set_xticks([0, 2, 4, 8, 16])
        ax.set_xlabel("계측률 (%)")
        ax.set_ylim(0, 11.5)
        ax.text(.95, .9, f"({'abc'[i]}) {title}", transform=ax.transAxes, ha="right")
    axes[0].set_ylabel("제거량 오차 (%)")
    finish(fig, axes, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    date = ap.parse_args().date
    res = ROOT / "results"
    paths = [res / "figures" / f"{date}_김혜연_FV1_report_fig{i}.png" for i in range(1, 5)]
    for p in paths:
        if p.exists():
            sys.exit(f"이미 있음, 덮어쓰지 않는다: {p}")
    set_style()
    read = lambda name: pd.read_csv(res / f"{date}_김혜연_FV1_{name}.csv")
    fig1(read("same_table_summary"), paths[0])
    fig2(read("transfer_ab_main"), paths[1])
    r = read("r2r_rate_summary")
    r = r[(r.row_type == "summary") & (r.group == "A-123") & (r.alpha == .2)]
    fig3(r, paths[2])
    fig4(r, paths[3])
    print("\n".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
