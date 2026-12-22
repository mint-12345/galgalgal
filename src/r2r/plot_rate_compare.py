"""③ R2R 계측 비율 비교 그림 초안 (보고서 3절). summary csv만 읽는다.

    python -m src.r2r.plot_rate_compare --date 2026-12-22             # 초안 (v1, 예측기 5개)
    python -m src.r2r.plot_rate_compare --date 2026-12-22 --style v2  # 보고서용 (_v2, 평균·RF·XGBoost)
그림 1: 계측률 대 onset 이후 제거량 상대오차 RMS (normal·step·drift, α 0.2)
그림 2: step α 0.2에서 계측률 대 감지·복귀 장수 중앙값 (두 패널, 축 하나씩)
기존 파일이 있으면 멈춘다.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data import ROOT

MODELS = ["mean", "rf_start6", "xgb_start10", "gp_start10", "gp_start10_sigma"]
LABELS = {"mean": "평균+EWMA", "rf_start6": "RF start6", "xgb_start10": "XGB start10",
          "gp_start10": "GP start10", "gp_start10_sigma": "GP start10 σ가중"}
# 참조 팔레트(dataviz references/palette.md) 범주 슬롯 1~5, 고정 순서. 마커로 2차 구분.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MARKERS = ["o", "s", "^", "D", "v"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
RATES = [0, 2, 4, 8, 16]
# v2 (보고서 3절): GP 두 개는 뺀다 (평균 예측으로 수렴·실효 α 축소, PR #36 해석 주의). 축 단위 표기.
STYLES = {
    "v1": dict(models=MODELS, labels=LABELS, suffix="", xlabel="계측률 (%)",
               ylabel1="onset 이후 제거량 상대오차 RMS (%)", ylabel2="onset 이후 웨이퍼 수",
               gp_note=True, legend_ncol=5),
    "v2": dict(models=["mean", "rf_start6", "xgb_start10"],
               labels={"mean": "평균+EWMA", "rf_start6": "RF", "xgb_start10": "XGBoost"},
               suffix="_v2", xlabel="계측률(%)", ylabel1="제거량 상대오차 RMS(%)",
               ylabel2="웨이퍼 수(장)", gp_note=False, legend_ncol=3),
}


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xticks(RATES)


MIN_RECOVERED = 10   # 복귀 중앙값은 복귀한 위상이 10개 이상일 때만 표시


def series(ax, d, value, rates=RATES, models=MODELS, labels=LABELS):
    for m in models:
        i = MODELS.index(m)                       # 색·마커는 예측기에 고정 (v1과 같은 색)
        x = d[d.model == m].set_index("rate").reindex(rates)
        y = x[value].where(x.recovered >= MIN_RECOVERED) if value == "median_recover" else x[value]
        # GP start10은 평균과 거의 같아 점선으로 그려 아래의 평균 선이 보이게 한다
        ax.plot(rates, y.values, color=COLORS[i], marker=MARKERS[i], ms=6, lw=2,
                ls="--" if m == "gp_start10" else "-", mec=SURFACE, mew=1.2, label=labels[m],
                zorder=4 if m == "gp_start10" else 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--style", choices=sorted(STYLES), default="v1")
    args = ap.parse_args()
    cfg = STYLES[args.style]
    M, L = cfg["models"], cfg["labels"]
    stem = f"{args.date}_김혜연_FV1_r2r_rate"
    src = ROOT / "results" / f"{stem}_summary.csv"
    out = {k: ROOT / "results" / "figures" / f"{stem}_{k}{cfg['suffix']}.png"
           for k in ("fig1_error", "fig2_detect_recover")}
    if any(p.exists() for p in out.values()):
        sys.exit("그림이 이미 있음, 덮어쓰지 않는다")
    out["fig1_error"].parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    s = pd.read_csv(src)
    s = s[(s.row_type == "summary") & (s.alpha == .2)]

    # 그림 1
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, facecolor=SURFACE)
    titles = {"normal": "정상", "step": "급락 −10%", "drift": "점진 하락 −10%"}
    for ax, case in zip(axes, ["normal", "step", "drift"]):
        style(ax)
        series(ax, s[(s.case == case) & (s.event.isna())], "post_pct", models=M, labels=L)
        ax.set_title(titles[case], color=INK, fontsize=11, loc="left")
        ax.set_xlabel(cfg["xlabel"], color=INK2, fontsize=9)
    axes[0].set_ylabel(cfg["ylabel1"], color=INK2, fontsize=9)
    axes[0].set_ylim(bottom=0)
    if cfg["gp_note"]:
        axes[1].text(16, 9.6, "GP start10(점선)은 평균+EWMA와 거의 겹침", ha="right", fontsize=8,
                     color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=cfg["legend_ncol"], frameon=False, fontsize=9,
               bbox_to_anchor=(.5, -.02), labelcolor=INK)
    fig.suptitle("A-123 R2R: 계측률별 오차 (EWMA α 0.2, 위상 50개 평균)", x=.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, .07, 1, .95))
    fig.savefig(out["fig1_error"], dpi=200, facecolor=SURFACE)

    # 그림 2
    st = s[s.case == "step"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), facecolor=SURFACE)
    r = RATES[1:]
    for ax, (value, title) in zip(axes, [("median_detect", "감지 장수 중앙값"),
                                         ("median_recover", "복귀 장수 중앙값 (복귀 위상 ≥10개만)")]):
        style(ax)
        series(ax, st, value, rates=r, models=M, labels=L)
        ax.set_xticks(r)
        ax.set_xlim(1, 17)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel(cfg["xlabel"], color=INK2, fontsize=9)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel(cfg["ylabel2"], color=INK2, fontsize=9)
    rec = st.pivot(index="model", columns="rate", values="recovered").reindex(M)
    txt = "복귀한 위상 수 (50개 중)\n" + "\n".join(
        f"{L[m]}: " + " / ".join(str(int(rec.loc[m, k])) for k in r) for m in M)
    axes[1].text(1.02, .98, txt + "\n(2·4·8·16%)", transform=axes[1].transAxes, va="top",
                 fontsize=8, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=cfg["legend_ncol"], frameon=False, fontsize=9,
               bbox_to_anchor=(.5, -.02), labelcolor=INK)
    fig.suptitle("A-123 R2R 급락 −10%: 계측률별 감지·복귀 (α 0.2)", x=.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, .07, .8, .95))
    fig.savefig(out["fig2_detect_recover"], dpi=200, facecolor=SURFACE)
    print("\n".join(str(p) for p in out.values()))


if __name__ == "__main__":
    main()
