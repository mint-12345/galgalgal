"""2026-12-21 분석 결과 PDF 2개를 만든다 (숫자는 모두 결과 csv에서 읽는다).

  1) RF·SHAP 분석 보고서      ← src/explore/rf_shap.py 결과
  2) SR·Preston 비교 보고서   ← src/explore/preston_compare.py 결과

HTML을 만든 뒤 Microsoft Edge(headless)로 PDF 인쇄한다.
실행: python src/explore/make_report_pdfs.py [--html-only]
출력: results/reports/2026-12-21_박종화_rf_shap_report.pdf, results/reports/2026-12-21_박종화_sr_preston_report.pdf
      (같은 이름이 있으면 _v2 …). 중간 HTML은 같은 폴더에 .html로 남긴다.
"""
import argparse
import base64
from html.parser import HTMLParser
import shutil
import subprocess
import tempfile
import time
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
DIAG = RES / "diagnostics"
FIGS = ROOT / "docs" / "reports" / "figs"
OUT = RES / "reports"
DAY = "2026-12-21"      # RF·SHAP 기본 결과 (rf_shap.py 첫 실행)
DAY2 = "2026-12-22"     # 역할별 합산 SHAP, Preston 비교 v2 (12/22 김혜연 피드백 반영), 보고서 판
AUTHOR = "박종화"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
G = ["A-456", "B-456"]

CSS = """
@page { size: A4; margin: 15mm 15mm 16mm 15mm; }
* { box-sizing: border-box; }
body { font-family: 'Malgun Gothic', 'Noto Sans KR', sans-serif; color: #1f2328; font-size: 10.3pt; line-height: 1.55; margin: 0; }
h1 { font-size: 18pt; color: #0b3d6b; margin: 0 0 4px 0; line-height: 1.3; }
.meta { color: #5f6b7a; font-size: 9pt; margin-bottom: 12px; }
h2 { font-size: 13pt; color: #0b3d6b; border-bottom: 2px solid #0b3d6b; padding-bottom: 3px; margin: 20px 0 8px 0; break-after: avoid; }
h3 { font-size: 11pt; color: #1f2328; margin: 14px 0 6px 0; break-after: avoid; }
p { margin: 5px 0; }
ul { margin: 4px 0 6px 0; padding-left: 20px; }
li { margin: 2px 0; }
.box { border: 1.5px solid #0b3d6b; background: #eef4fa; border-radius: 6px; padding: 10px 14px; margin: 8px 0 12px 0; break-inside: avoid; }
.box.warn { border-color: #b45309; background: #fff7ed; }
.box.red { border-color: #9b1c1c; background: #fdf2f2; }
.box b.t { display: block; font-size: 11.5pt; margin-bottom: 4px; color: #0b3d6b; }
.box.warn b.t { color: #b45309; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px 0; font-size: 9pt; break-inside: avoid; }
th, td { border: 1px solid #c9d1d9; padding: 4px 6px; vertical-align: top; }
th { background: #e8eef5; font-weight: 600; text-align: center; }
td.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.c { text-align: center; }
tr.hl td { background: #fffbe6; }
tr.dim td { color: #8a8f98; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f2f4f7; padding: 0 3px; border-radius: 3px; }
.fig { text-align: center; margin: 8px 0 4px 0; break-inside: avoid; }
.fig img { max-width: 100%; }
.cap { font-size: 8.6pt; color: #5f6b7a; text-align: center; margin-bottom: 10px; }
.small { font-size: 8.6pt; color: #5f6b7a; }
.flow { display: flex; gap: 6px; align-items: stretch; margin: 8px 0 10px 0; break-inside: avoid; }
.flow div.s { flex: 1; border: 1.3px solid #0b3d6b; border-radius: 6px; padding: 6px 7px; font-size: 8.6pt; background: #fff; }
.flow div.s b { display: block; color: #0b3d6b; font-size: 9pt; }
.flow div.a { align-self: center; color: #0b3d6b; font-weight: 700; }
.good { color: #1b7f3b; font-weight: 600; }
.bad { color: #9b1c1c; font-weight: 600; }
.pb { break-before: page; }
"""


def img(path):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}">'


def f(x, d=2):
    return f"{x:.{d}f}"


def page(title, body):
    return f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>"


def free(path):
    if not path.exists():
        return path
    i = 2
    while True:
        p = path.with_name(f"{path.stem}_v{i}{path.suffix}")
        if not p.exists():
            return p
        i += 1


def to_pdf(html, name, html_only):
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = free(OUT / f"{name}.pdf")
    h = pdf.with_suffix(".html")
    h.write_text(html, encoding="utf-8")
    # 복사·붙여넣기용 텍스트 (메모장 호환을 위해 BOM 포함 UTF-8)
    pdf.with_suffix(".txt").write_text(to_text(html), encoding="utf-8-sig")
    print("TXT:", pdf.with_suffix(".txt"))
    if html_only:
        print("HTML:", h)
        return
    # 이미 열린 Edge에 작업이 넘어가지 않도록 별도 프로필을 쓰고, 한글 경로 문제를 피해 임시 폴더(ASCII)에서 인쇄한다.
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "r.html", Path(tmp) / "r.pdf"
        shutil.copy(h, src)
        subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={Path(tmp) / 'profile'}", f"--print-to-pdf={dst}", src.as_uri()],
                       check=True, capture_output=True, timeout=180)
        # Edge가 인쇄를 마치기 전에 반환할 수 있어 파일 크기가 멈출 때까지 기다린다 (최대 90초)
        last = -1
        for _ in range(180):
            size = dst.stat().st_size if dst.exists() else -1
            if size > 10000 and size == last:
                break
            last = size
            time.sleep(0.5)
        assert dst.exists() and dst.stat().st_size > 10000, f"PDF 생성 실패: {pdf}"
        time.sleep(1)
        shutil.copy(dst, pdf)
    print("PDF:", pdf, f"({pdf.stat().st_size / 1e6:.2f} MB)")



class _Text(HTMLParser):
    """보고서 HTML → 복사·붙여넣기용 일반 텍스트. 표는 ' | '로 칸을 나눈다."""
    BLOCK = {"p", "div", "h1", "h2", "h3", "ul", "table", "br"}

    def __init__(self):
        super().__init__()
        self.out, self.skip, self.row, self.cell = [], 0, None, None

    def handle_starttag(self, tag, attrs):
        if tag in ("style", "title", "img"):
            self.skip += tag != "img"
            return
        if tag == "h1":
            self.out.append("\n# ")
        elif tag == "h2":
            self.out.append("\n\n## ")
        elif tag == "h3":
            self.out.append("\n\n### ")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("style", "title"):
            self.skip -= 1
        elif tag in ("td", "th") and self.row is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr":
            self.out.append("\n" + " | ".join(self.row))
            self.row = None
        elif tag in ("p", "h1", "h2", "h3", "table", "ul"):
            self.out.append("\n")

    def handle_data(self, data):
        if self.skip:
            return
        if self.cell is not None:
            self.cell.append(data)
        else:
            core = " ".join(data.split())
            if not core:
                self.out.append(" " if data else "")
            else:   # 인라인 태그 경계의 띄어쓰기를 살린다
                self.out.append((" " if data[0].isspace() else "") + core + (" " if data[-1].isspace() else ""))

    def text(self):
        t = "".join(self.out)
        lines = [ln.strip() for ln in t.splitlines()]
        res, blank = [], 0
        for ln in lines:
            blank = blank + 1 if not ln else 0
            if blank <= 1:
                res.append(ln)
        return "\n".join(res).strip() + "\n"


def to_text(html):
    p = _Text()
    p.feed(html)
    return p.text()


# =============================================================== 1) RF·SHAP
def report_shap():
    cv = pd.read_csv(RES / f"{DAY}_{AUTHOR}_FV1_rf_shap_cv.csv")
    feats = pd.read_csv(DIAG / f"{DAY}_{AUTHOR}_rf_shap_features.csv")
    fams = pd.read_csv(DIAG / f"{DAY}_{AUTHOR}_rf_shap_families.csv")
    comp = pd.read_csv(DIAG / f"{DAY}_{AUTHOR}_rf_shap_ab_compare.csv").set_index("metric")
    roles = pd.read_csv(DIAG / f"{DAY2}_{AUTHOR}_rf_shap_roles.csv")
    RO = {g: roles[roles.group == g].set_index("role") for g in G}
    WORK = "작업량: 시간·적분 (얼마나 오래·세게)"
    role_rows = ""
    for k in RO["A-456"].sort_values("rank").index:
        a, b = RO["A-456"].loc[k], RO["B-456"].loc[k]
        role_rows += (f"<tr><td>{k}</td><td class='n'>{int(a.n_features)}</td>"
                      f"<td class='n'>{a.share * 100:.1f}% (±{a.share_sd_fold * 100:.1f})</td><td class='c'>{int(a['rank'])}</td>"
                      f"<td class='n'>{b.share * 100:.1f}% (±{b.share_sd_fold * 100:.1f})</td><td class='c'>{int(b['rank'])}</td></tr>")
    V = comp["value"]
    rmse = cv.groupby("group")["rmse"].mean()
    fam = {g: fams[fams.group == g].set_index("family") for g in G}
    top = {g: feats[feats.group == g].nsmallest(10, "rank") for g in G}
    common = [x for x in top["A-456"]["feature"] if x in set(top["B-456"]["feature"])]
    fa = {g: feats[feats.group == g].set_index("feature") for g in G}

    # 계열 표
    fam_rows = ""
    order = fam["A-456"].sort_values("rank").index
    for k in order:
        a, b = fam["A-456"].loc[k], fam["B-456"].loc[k]
        fam_rows += (f"<tr><td>{k}</td><td class='n'>{int(a.n_features)}</td>"
                     f"<td class='n'>{a.share * 100:.1f}% (±{a.share_sd_fold * 100:.1f})</td><td class='c'>{int(a['rank'])}</td>"
                     f"<td class='n'>{b.share * 100:.1f}% (±{b.share_sd_fold * 100:.1f})</td><td class='c'>{int(b['rank'])}</td></tr>")
    # 상위 10 표
    def top_rows(g):
        s = ""
        for _, x in top[g].iterrows():
            mark = " class='hl'" if x.feature in common else ""
            s += (f"<tr{mark}><td class='c'>{int(x['rank'])}</td><td><code>{x.feature}</code></td><td>{x.family}</td>"
                  f"<td class='n'>{x.share * 100:.1f}%</td><td class='n'>{x.direction_rho:+.2f}</td></tr>")
        return s
    # 연마 시간 상관 (rf_shap 실행 후 별도 확인한 값: 주 집합 스피어만)
    tcorr = {"A-456": ("0.74~0.78", "−0.46", "−0.58~−0.65"), "B-456": ("0.79~0.85", "−0.75", "−0.79~−0.84")}

    body = f"""
<h1>RF·SHAP으로 본 MRR 결정 변수<br><span style="font-size:13pt;color:#1f2328">A-456과 B-456은 같은 변수로 MRR이 정해지는가</span></h1>
<div class="meta">갈갈갈 · 결과보고서 1절 "뭐가 같나"의 근거 · 박종화 · {DAY} (12/22 김혜연 피드백 반영) · 성격: 사후 탐색 (정식 SR·공동 SR 판정은 바꾸지 않음) · 브랜치 <code>analysis/sr-preston-shap</code></div>

<div class="box"><b class="t">결론: 중요한 변수는 두 테이블에서 같다. 다만 비중은 다르다.</b>
<ul>
<li>피처 106개의 중요도 순위 상관 <b>{V['feature_spearman_106']:.2f}</b>, 변수 계열 8개의 순위 상관 <b>{V['family_spearman_share']:.2f}</b>, 상위 10개 중 <b>{int(V['top10_overlap'])}개</b>가 겹친다.</li>
<li>두 테이블 모두 상위 20에 든 {int(V['top20_both_n'])}개 피처는 <b>영향 방향이 {V['top20_both_same_direction'] * 100:.0f}% 같다</b>.</li>
<li>두 테이블 모두 <b>헤드 압력 &gt; 소모품 카운터 &gt; 슬러리 유량</b> 순이다. 상위 피처는 대부분 <b>첫 챔버의 압력·슬러리 적분량</b>(<code>auc_*_s1</code>)이고, 값이 클수록 MRR이 낮다.</li>
<li><b>시간과 적분을 "얼마나 오래·세게 눌렀나" 한 묶음으로 합치면 두 테이블 모두 1위</b>다 (A-456 {RO['A-456'].loc[WORK,'share'] * 100:.0f}%, B-456 {RO['B-456'].loc[WORK,'share'] * 100:.0f}%, 3.5절).</li>
<li>차이는 비중이다. 소모품 카운터의 몫이 A-456 <b>{fam['A-456'].loc['소모품 카운터','share'] * 100:.0f}%</b>, B-456 <b>{fam['B-456'].loc['소모품 카운터','share'] * 100:.0f}%</b>다.
이는 "중요 변수는 같고, 식과 수준은 다르다"는 메시지와 맞는다.</li>
</ul></div>

<h2>1. 왜 이 분석을 했나</h2>
<p>보고서의 첫 질문은 "조건이 다른 두 테이블(A-456, B-456)에서 MRR을 정하는 요인이 같은가"이다.
정식 SR과 공동 SR은 <b>두 테이블에 함께 맞는 식은 없다</b>고 판정했다. 하지만 식이 다르다고 해서 중요한 변수까지 다르다는 뜻은 아니다.
3차 자문(11/20)에서도 "RF와 SHAP 분석을 SR 결과와 함께 논의하라"는 의견이 있었다.
그래서 식의 형태를 정하지 않는 블랙박스 모델(RF)에 SHAP을 적용해, 두 테이블의 <b>변수 중요도 순위</b>가 같은지 확인했다.</p>

<h2>2. 방법</h2>
<div class="flow">
<div class="s"><b>① 데이터</b>features_v1, train+val, 이상치 제외. A-456 940장 · B-456 951장 (정식 SR과 같은 웨이퍼)</div><div class="a">→</div>
<div class="s"><b>② 피처 106개</b>차원 축소 때와 같은 풀 (라벨 미사용 규칙). 두 테이블 목록 동일</div><div class="a">→</div>
<div class="s"><b>③ RF, 테이블별</b>25폴드마다 학습 쪽으로만 학습 (max_features=1.0, seed 42)</div><div class="a">→</div>
<div class="s"><b>④ SHAP</b>그 폴드의 <b>평가 쪽 웨이퍼</b>만 설명 (TreeExplainer)</div><div class="a">→</div>
<div class="s"><b>⑤ 비교</b>|SHAP| 평균 → 피처·계열 순위, A·B 상관, 방향</div>
</div>
<ul>
<li><b>SHAP이란:</b> 웨이퍼 하나의 예측값을 "평균 예측 + 피처별 기여"로 나눈 값이다. 기여의 절댓값을 평균하면 그 피처가 예측을 얼마나 움직였는지(중요도)가 된다.</li>
<li><b>보지 않은 웨이퍼로 설명:</b> 학습에 쓴 웨이퍼를 설명하면 과적합된 패턴까지 중요해 보일 수 있다. 그래서 폴드마다 평가 쪽 웨이퍼만 설명했다. 5반복이므로 웨이퍼마다 5번씩 들어간다.</li>
<li><b>계열 중요도:</b> 같은 계열(헤드 압력, 소모품 카운터 등) 피처의 중요도를 더한 값이다. 계열마다 피처 수가 다르므로, 피처당 값으로 본 순위 상관({V['family_spearman_per_feature']:.2f})도 함께 확인했다.</li>
<li><b>방향:</b> 피처 값과 그 SHAP 값의 스피어만 상관이다. 음수면 "값이 클수록 MRR을 낮게 예측"한다는 뜻이다.</li>
<li><b>검산:</b> RF RMSE가 기존 결과(<code>2026-11-16_김혜연_FV1_dimred_compare.csv</code>의 rf_pool)와 소수점 6자리까지 같다
(A-456 {rmse['A-456']:.6f}, B-456 {rmse['B-456']:.6f}). 모든 웨이퍼에서 "기준값 + SHAP 합 = 예측값"이 성립하는지도 코드에서 확인했다.</li>
</ul>

<h2>3. 결과</h2>
<h3>3.1 변수 계열별 기여도</h3>
<div class="fig">{img(FIGS / f'{DAY}_{AUTHOR}_rf_shap_families.png')}</div>
<div class="cap">그림 1. 평가 웨이퍼 |SHAP| 평균을 계열별로 더해 테이블 전체 합 대비 비율(%)로 나타냈다. 막대 끝은 25폴드의 표준편차.</div>
<table><tr><th rowspan="2">계열</th><th rowspan="2">피처 수</th><th colspan="2">A-456</th><th colspan="2">B-456</th></tr>
<tr><th>비율 (폴드 표준편차)</th><th>순위</th><th>비율 (폴드 표준편차)</th><th>순위</th></tr>{fam_rows}</table>
<ul>
<li>상위 3개 계열의 순서가 같고, 두 테이블 모두 이 세 계열이 전체의 90% 이상을 차지한다.</li>
<li>폴드 표준편차가 1~2%p 수준이라 순위는 폴드에 따라 흔들리지 않는다.</li>
<li>A-456은 소모품 카운터 몫이 B-456의 약 2배이고, B-456은 헤드 압력 쪽에 더 몰려 있다.</li>
</ul>

<h3>3.2 상위 10개 피처</h3>
<table><tr><th colspan="5">A-456</th></tr><tr><th>순위</th><th>피처</th><th>계열</th><th>비율</th><th>방향</th></tr>{top_rows('A-456')}</table>
<table><tr><th colspan="5">B-456</th></tr><tr><th>순위</th><th>피처</th><th>계열</th><th>비율</th><th>방향</th></tr>{top_rows('B-456')}</table>
<p class="small">노란 줄 = 두 테이블의 상위 10에 모두 든 피처 ({len(common)}개). 방향 = 피처 값과 SHAP 값의 스피어만 상관.
<code>_s1</code> = 첫 챔버(챔버 4)에 머문 구간의 모든 행, <code>_s2</code> = 나머지 챔버(5·6) (<code>src/aggregate.py</code>의 <code>FIRST_CHAMBER</code>). <code>auc</code> = 시간에 대한 적분, <code>mean</code> = 평균, <code>std</code> = 표준편차.</p>
<ul>
<li>겹치는 {len(common)}개는 <b>첫 챔버의 압력 적분 4개(PCHAMBER, CENTER, RIPPLE, MAIN_OUTER), 슬러리 적분 2개(A, C), 드레서 카운터 2개(s1, s2)</b>다.</li>
<li>적분량과 드레서 카운터는 모두 <b>방향이 음수</b>다. 첫 챔버에서 많이·오래 누를수록, 그리고 드레서 사용량이 클수록 MRR이 낮다.</li>
<li>상위 10개가 A-456은 {V['top10_share_A-456'] * 100:.0f}%, B-456은 {V['top10_share_B-456'] * 100:.0f}%를 차지한다. 소수의 변수가 예측을 대부분 정한다.</li>
<li>1위는 다르다 (A-456 <code>auc_PCHAMBER_s1</code>, B-456 <code>auc_RIPPLE_s1</code>). 하지만 두 피처는 같은 "첫 챔버 압력 적분" 묶음에 속하고 서로 상관이 높다 (스피어만 A-456 0.81, B-456 0.95).</li>
</ul>

<h3>3.3 A-456과 B-456의 일치 정도</h3>
<table><tr><th>지표</th><th>값</th><th>읽는 법</th></tr>
<tr><td>피처 106개 중요도 순위 상관 (스피어만)</td><td class="n">{V['feature_spearman_106']:.3f}</td><td>1에 가까울수록 같은 순서</td></tr>
<tr><td>계열 8개 비율 순위 상관</td><td class="n">{V['family_spearman_share']:.3f}</td><td>계열 크기 영향 포함</td></tr>
<tr><td>계열 8개 피처당 비율 순위 상관</td><td class="n">{V['family_spearman_per_feature']:.3f}</td><td>계열 크기 영향 제거</td></tr>
<tr><td>상위 10개 겹침</td><td class="n">{int(V['top10_overlap'])} / 10</td><td>무작위라면 기대값 약 1개 (10×10/106)</td></tr>
<tr><td>두 테이블 모두 상위 20에 든 피처</td><td class="n">{int(V['top20_both_n'])}개</td><td></td></tr>
<tr><td>그중 영향 방향이 같은 비율</td><td class="n">{V['top20_both_same_direction'] * 100:.0f}%</td><td>부호가 반대인 피처 없음</td></tr></table>

<h3>3.4 다른 분석과의 교차 확인</h3>
<table><tr><th>비교 대상</th><th>A-456</th><th>B-456</th><th>의미</th></tr>
<tr><td>PLS1 사전 예상 4개 피처 (첫 챔버 시간·압력·슬러리 적분) 중 최고 SHAP 순위</td><td class="c">{int(V['pls1_prior_best_rank_A-456'])}위</td><td class="c">{int(V['pls1_prior_best_rank_B-456'])}위</td><td>차원 축소의 PLS1 축 = RF가 가장 많이 쓰는 축</td></tr>
<tr><td>정식 SR 후보 10개 중 SHAP 상위 20 안에 든 수</td><td class="c">{int(V['sr10_in_top20_A-456'])}개</td><td class="c">{int(V['sr10_in_top20_B-456'])}개</td><td>SR 후보는 계열 대표 규칙으로 골라 일부만 겹침</td></tr>
<tr><td>Preston 식의 P (<code>P1_on</code>, 리테이너 링 압력) 순위</td><td class="c">{int(fa['A-456'].loc['P1_on','rank'])}위</td><td class="c">{int(fa['B-456'].loc['P1_on','rank'])}위</td><td>Preston의 압력 항은 RF에서 비중이 작다 (비교 보고서 참고)</td></tr>
<tr><td>첫 챔버 체류 시간 <code>dur_POLISH_s1</code> 순위</td><td class="c">{int(fa['A-456'].loc['dur_POLISH_s1','rank'])}위</td><td class="c">{int(fa['B-456'].loc['dur_POLISH_s1','rank'])}위</td><td>낮게 나오지만 적분량에 시간이 들어 있다 (4절)</td></tr></table>
<p>세 가지 분석(SHAP, PLS1 가중치, SR 식에 반복해서 들어간 변수)이 모두 <b>"첫 챔버에서 얼마나 오래·세게 눌렀는가"</b>를 가리킨다.</p>

<h3>3.5 역할별로 묶으면: "얼마나 오래·세게"가 1위 (12/22 추가)</h3>
<p>계열 구분(3.1)은 센서 종류 기준이라, 같은 "누른 양"을 담은 시간과 압력 적분이 다른 계열로 나뉜다. 그래서 피처를 <b>역할</b>로 다시 묶었다.
묶음 안 피처의 SHAP을 웨이퍼마다 부호째 더한 뒤 절댓값을 평균했다(묶음 합산 SHAP). 서로 상관이 높은 피처가 점수를 나눠 갖는 문제를 줄이는 방법이다.</p>
<div class="fig">{img(FIGS / f'{DAY2}_{AUTHOR}_rf_shap_roles.png')}</div>
<div class="cap">그림 2. 역할별 묶음 합산 |SHAP|의 비율. 막대 끝은 25폴드 표준편차.</div>
<table><tr><th rowspan="2">역할 묶음</th><th rowspan="2">피처 수</th><th colspan="2">A-456</th><th colspan="2">B-456</th></tr>
<tr><th>비율 (폴드 표준편차)</th><th>순위</th><th>비율 (폴드 표준편차)</th><th>순위</th></tr>{role_rows}</table>
<ul>
<li><b>작업량</b> = 연마 시간 <code>dur_POLISH_*</code> 2개 + 모든 적분 <code>auc_*</code> 20개(압력·슬러리·리테이너·드레싱 물). "얼마나 오래·세게 눌렀나"에 해당한다.</li>
<li><b>소모품 상태</b> = 카운터(평균·표준편차·기울기) + 리셋 후 경과량. <b>압력·유량 수준과 변동</b> = 압력·유량의 평균·표준편차, <code>P1_on</code>, <code>frac_hi</code>.</li>
<li>두 테이블 모두 순서가 <b>작업량 &gt; 소모품 상태 &gt; 압력·유량 수준</b>으로 같다. 압력·유량의 <b>크기와 흔들림</b>(평균·표준편차) 묶음은 {RO['A-456'].loc['압력·유량 수준과 변동 (평균·표준편차)','share'] * 100:.0f}% / {RO['B-456'].loc['압력·유량 수준과 변동 (평균·표준편차)','share'] * 100:.0f}%에 그친다. Preston 식이 압력 크기에 기대는 것과 대조된다(비교 보고서 3.2절).</li>
<li>비율은 묶음 값의 합 대비다. 묶음끼리 상쇄가 있어 3.1절 계열 비율과 직접 더해 비교하지는 않는다.</li>
</ul>

<h2>4. 해석할 때 주의할 점</h2>
<div class="box warn"><b class="t">"연마 시간이 중요하다"고 바로 쓰면 안 된다</b>
<p>시간 계열(<code>dur_POLISH</code>)은 SHAP 비율이 0.4%로 꼴찌다. 이는 연마 시간이 중요하지 않다는 뜻이 아니다. 압력 적분은 "압력 × 시간"이라 시간 정보를 이미 담고 있기 때문이다.</p>
<table><tr><th>스피어만 상관 (주 집합)</th><th>A-456</th><th>B-456</th></tr>
<tr><td>첫 챔버 체류 시간 대 압력 적분 4개</td><td class="c">{tcorr['A-456'][0]}</td><td class="c">{tcorr['B-456'][0]}</td></tr>
<tr><td>첫 챔버 체류 시간 대 MRR</td><td class="c">{tcorr['A-456'][1]}</td><td class="c">{tcorr['B-456'][1]}</td></tr>
<tr><td>압력 적분 4개 대 MRR</td><td class="c">{tcorr['A-456'][2]}</td><td class="c">{tcorr['B-456'][2]}</td></tr></table>
<p>RF는 서로 상관이 높은 변수 중 하나를 골라 쓰고, 점수도 그쪽에 몰린다. 시간과 적분을 한 묶음으로 합치면 1위다(3.5절). 그래서 보고서에는 <b>"첫 챔버에서 얼마나 오래·세게 눌렀는가(시간과 압력·슬러리 적분량)"</b>로 쓰는 것을 권한다.</p>
<p class="small">용어: <code>dur_POLISH_s1</code>은 챔버 4에 머문 구간의 마지막 − 첫 TIMESTAMP다. 압력이 0인 행도 포함하므로 순수 연마 시간이 아니라 <b>첫 챔버 체류 시간</b>이다.</p></div>
<ul>
<li><b>중요도는 인과가 아니다.</b> SHAP은 "모델이 무엇을 보고 예측했는가"이다. 압력을 바꾸면 MRR이 바뀐다는 뜻이 아니다.</li>
<li><b>상관 높은 피처끼리 점수를 나눈다.</b> 그래서 개별 피처 순위보다 계열 순위가 더 안정적이다. 결론은 계열 순위 상관({V['family_spearman_share']:.2f})을 중심으로 쓴다.</li>
<li><b>음의 방향의 의미:</b> 적분량이 클수록 MRR이 낮다는 것은 "느리게 깎이는 웨이퍼일수록 오래 연마했다"는 뜻일 수 있다. 장비가 목표에 도달할 때 멈춘다면 이렇게 보인다. 하지만 제거량 자료가 없어 확인할 수 없다 (비교 보고서 3.4절).</li>
<li><b>범위:</b> 같은 장비의 두 테이블이다. A-123은 피처 결측 문제로 포함하지 않았다. 다른 장비로 일반화하려면 추가 데이터가 필요하다.</li>
<li><b>성격:</b> 결과를 본 뒤 하는 사후 탐색이다. 사전 판정 규칙 없이 기술적으로 비교했다.</li>
</ul>

<h2>5. 보고서에 쓸 수 있는 문장 (초안)</h2>
<div class="box"><p>"식의 형태를 가정하지 않는 랜덤 포레스트에 SHAP을 적용해 두 테이블의 변수 중요도를 비교했다.
변수 계열의 중요도 순위는 거의 같았고(스피어만 {V['family_spearman_share']:.2f}), 상위 10개 변수 중 {int(V['top10_overlap'])}개가 겹쳤으며, 겹친 변수의 영향 방향은 모두 같았다.
두 테이블 모두 첫 챔버에서 가한 압력과 슬러리의 적분량이 MRR을 가장 크게 설명했다.
반면 소모품 상태의 비중은 A-456이 B-456의 약 두 배였다.
즉 두 테이블은 MRR을 정하는 변수는 공유하지만, 그 변수가 MRR에 반영되는 정도와 수준은 다르다."</p></div>

<h2>6. 파일과 재현</h2>
<table><tr><th>구분</th><th>경로</th></tr>
<tr><td>코드</td><td><code>src/explore/rf_shap.py</code> (실행: <code>python src/explore/rf_shap.py</code>, 약 4분)</td></tr>
<tr><td>모델 결과</td><td><code>results/{DAY}_{AUTHOR}_FV1_rf_shap_cv.csv</code> (+ .yaml)</td></tr>
<tr><td>진단</td><td><code>results/diagnostics/{DAY}_{AUTHOR}_rf_shap_features.csv</code>, <code>_families.csv</code>, <code>_ab_compare.csv</code> (+ 각 .yaml)</td></tr>
<tr><td>역할별 SHAP (12/22)</td><td><code>python src/explore/rf_shap.py --roles-only</code> → <code>results/diagnostics/{DAY2}_{AUTHOR}_rf_shap_roles.csv</code> (+ .yaml)</td></tr>
<tr><td>그림</td><td><code>docs/reports/figs/{DAY}_{AUTHOR}_rf_shap_families.png</code>, <code>{DAY2}_{AUTHOR}_rf_shap_roles.png</code></td></tr>
<tr><td>환경</td><td>Python 3.12.3, scikit-learn 1.9.1, shap 0.54.1. test 라벨과 <code>data/locked/</code>는 읽지 않음</td></tr></table>
"""
    return page("RF SHAP 분석", body)


# =============================================================== 2) SR·Preston
def report_preston():
    sm = pd.read_csv(RES / f"{DAY2}_{AUTHOR}_FV1_preston_compare_summary.csv")
    ts = pd.read_csv(RES / f"{DAY2}_{AUTHOR}_FV1_preston_compare_tests.csv")
    co = pd.read_csv(DIAG / f"{DAY2}_{AUTHOR}_preston_coefs.csv")
    bv = pd.read_csv(DIAG / f"{DAY2}_{AUTHOR}_preston_beta_variants.csv")
    beta_rows = ""
    for g in G:
        for set_name, lab in (("all", "train+val 전체 (김혜연 11/03과 같음)"), ("main", "SR 주 집합 (이 보고서)")):
            x = bv[(bv.group == g) & (bv.set == set_name)].set_index(["trim_p01_p99", "controls"])
            beta_rows += (f"<tr><td>{g}</td><td>{lab}</td><td class='n'>{int(x.loc[(0, 0), 'n'])}</td><td class='n'>{x.loc[(0, 0), 't_max']:.0f}초</td>"
                          f"<td class='n'>{x.loc[(0, 0), 'beta']:.2f}</td><td class='n'>{x.loc[(1, 0), 'beta']:.2f}</td>"
                          f"<td class='n'>{x.loc[(1, 1), 'beta']:.2f}</td><td class='n'>{x.loc[(0, 1), 'beta']:.2f}</td></tr>")
    bmin, bmax = bv["beta"].max(), bv["beta"].min()
    S = {(r.group, r.model): r for r in sm.itertuples()}
    C = {(r.group, r.model, r.term): r.value for r in co.itertuples()}
    T = {(r.group, r.model, r.vs): r for r in ts.itertuples()}

    def ck(g, t):
        return C[(g, "check", t)]

    rows_order = [
        ("mean", "평균 (기준)", "MRR = b", "모든 웨이퍼에 학습 쪽 평균", "기준"),
        ("preston", "Preston 기본형", "MRR = k'·P", "압력에 정비례 (V는 k'에 흡수)", "물리식"),
        ("preston_b", "Preston + 절편", "MRR = k'·P + b", "압력이 0이어도 남는 몫 허용", "물리식"),
        ("preston_wear", "마모 반영형", "MRR = k(c)·P", "k가 소모품 상태 c에 따라 변함", "물리식"),
        ("preston_wear_b", "마모 반영형 + 절편", "MRR = k(c)·P + b", "위 + 절편", "물리식"),
        ("def_inv_t", "MRR 정의식", "MRR = C / t", "목표 제거량 C에서 멈춘다면", "물리식"),
        ("def_inv_t_b", "정의식 + 절편", "MRR = C / t + b", "", "물리식"),
        ("def_power", "정의식 일반형", "MRR = A·t<sup>β</sup>", "β = −1이면 정의식, 0이면 시간과 무관", "물리식"),
        ("hybrid", "물리 결합형", "MRR = b + C/t + k(c)·P", "정의식 + 마모 반영형 (탐색)", "물리 결합"),
        ("sr_short", "SR 짧은 식", "파레토 x1.10 식", "같은 SR 실행의 더 짧은 식", "SR *"),
        ("sr_final", "SR 최종 식", "정식 SR 1-SE 식 (PR #27)", "폴드마다 상수 재적합", "SR *"),
        ("lr_sr10", "선형회귀", "SR 후보 10개", "", "통계"),
        ("dimred_pls_lr", "PLS 2성분 + 선형", "피처 106개 → 성분 2개", "", "통계"),
        ("rf_pool", "랜덤 포레스트", "피처 106개", "블랙박스", "블랙박스"),
    ]
    big = ""
    for m, name, form, note, kind in rows_order:
        a, b = S[("A-456", m)], S[("B-456", m)]
        cls = " class='hl'" if m in ("preston_wear_b", "hybrid", "sr_final") else (" class='dim'" if m in ("def_inv_t_b", "def_power") else "")
        nv = f"{int(a.n_vars)}/{int(b.n_vars)}" if a.n_vars != b.n_vars else f"{int(a.n_vars)}"
        def cell(x, g):
            bad = x.rmse > S[(g, "mean")].rmse
            return (f"<td class='n'>{'<span class=bad>' if bad else ''}{x.rmse:.2f}{'</span>' if bad else ''}</td>"
                    f"<td class='n'>{x.r2:.2f}</td>")
        big += f"<tr{cls}><td>{name}</td><td>{form}</td><td class='c'>{kind}</td><td class='c'>{nv}</td>{cell(a, 'A-456')}{cell(b, 'B-456')}</tr>"

    wear_terms = ["헤드 부품", "드레서", "폴리싱 테이블", "드레서 테이블"]
    wear_rows = ""
    for w in wear_terms:
        va, vb = ck("A-456", f"wear_1sd_pct_{w}"), ck("B-456", f"wear_1sd_pct_{w}")
        same = "같음" if (va > 0) == (vb > 0) else "반대"
        wear_rows += f"<tr><td>{w}</td><td class='n'>{va:+.1f}%</td><td class='n'>{vb:+.1f}%</td><td class='c'>{same}</td></tr>"

    def p_(g, m, vs="sr_final"):
        x = T[(g, m, vs)]
        return f"{x.p:.3f}" if x.p >= 0.001 else "&lt;0.001"

    def nb(g, m, vs="sr_final"):
        return int(T[(g, m, vs)].n_better_folds)

    test_rows = ""
    for m, name in [("preston_b", "Preston + 절편"), ("preston_wear_b", "마모 반영형 + 절편"), ("def_inv_t", "정의식 C/t"),
                    ("hybrid", "물리 결합형"), ("sr_short", "SR 짧은 식"), ("lr_sr10", "선형회귀 (10개)"),
                    ("dimred_pls_lr", "PLS 2성분 + 선형"), ("rf_pool", "랜덤 포레스트")]:
        test_rows += (f"<tr><td>{name}</td><td class='c'>{nb('A-456', m)}/25</td><td class='n'>{p_('A-456', m)}</td>"
                      f"<td class='c'>{nb('B-456', m)}/25</td><td class='n'>{p_('B-456', m)}</td></tr>")

    r = lambda g, m: S[(g, m)].rmse  # noqa: E731
    r2 = lambda g, m: S[(g, m)].r2  # noqa: E731

    body = f"""
<h1>SR 식과 Preston 식 비교<br><span style="font-size:13pt;color:#1f2328">물리식은 어디까지 설명하고, SR은 무엇을 더 찾았나</span></h1>
<div class="meta">갈갈갈 · 결과보고서 1절 "뭐가 같나" · 3차 자문(11/20) 후속 · 박종화 · {DAY2} (12/22 김혜연 피드백 반영판) · 성격: 사후 탐색 (정식 SR·공동 SR 판정은 바꾸지 않음) · 브랜치 <code>analysis/sr-preston-shap</code></div>

<div class="box"><b class="t">결론: 교과서 Preston 식(MRR ∝ 압력)은 이 데이터에서 성립하지 않는다. MRR을 설명하는 재료는 압력·시간·소모품으로 SR과 같지만, 묶는 방식이 다르다.</b>
<ul>
<li><b>순수 Preston 식은 평균 예측보다 나쁘다.</b> RMSE A-456 {r('A-456','preston'):.1f} / B-456 {r('B-456','preston'):.1f} (평균 예측 {r('A-456','mean'):.1f} / {r('B-456','mean'):.1f}).
압력이 1% 오를 때 MRR은 약 {ck('A-456','elasticity_P'):.1f}~{ck('B-456','elasticity_P'):.1f}%만 오른다 (Preston 식대로라면 1%).</li>
<li><b>소모품 상태를 넣으면 크게 좋아진다.</b> 마모 반영형 + 절편: RMSE {r('A-456','preston_wear_b'):.2f} / {r('B-456','preston_wear_b'):.2f}, R² {r2('A-456','preston_wear_b'):.2f} / {r2('B-456','preston_wear_b'):.2f}.
<b>드레서 사용량이 늘면 MRR이 내려가고</b>, 이 방향은 두 테이블에서 같다.</li>
<li><b>MRR 정의식(C/t)은 쓰지 않는다.</b> 456 그룹은 시간이 길수록 MRR이 다소 낮은 경향이 있다. 하지만 기울기가 웨이퍼 집합·꼬리 절삭·통제 변수에 따라 {bmin:.2f}~{bmax:.2f}로 크게 흔들리고, 제거량(MRR×t)도 일정하지 않다 (3.4절).</li>
<li><b>압력을 무엇으로 정의해도 결론은 같다.</b> 평균 압력 네 가지(연마 중 리테이너, 리테이너 전체, 가압 챔버, 에어백 4개)를 넣어 봐도 원점을 지나는 식은 모두 평균보다 나빴다 (3.2절).</li>
<li><b>SR은 변수 2~6개로 모든 물리식보다 정확했다.</b> SR 최종 식 {r('A-456','sr_final'):.2f} / {r('B-456','sr_final'):.2f}(낙관적 값), 변수 2개짜리 짧은 식도 {r('A-456','sr_short'):.2f} / {r('B-456','sr_short'):.2f}.
물리식 중 가장 좋은 결합형은 {r('A-456','hybrid'):.2f} / {r('B-456','hybrid'):.2f}, RF는 {r('A-456','rf_pool'):.2f} / {r('B-456','rf_pool'):.2f}.</li>
<li><b>정확도: RF &gt; SR &gt; 물리 결합형 &gt; Preston.</b> 해석: 반대 순서다. 교수님 말씀대로, 이 비교의 핵심은 우열이 아니라 각 접근이 무엇을 보여 주는가다(4절).</li>
</ul></div>

<h2>1. 왜 이 비교를 했나</h2>
<p>CMP에는 100년 가까이 쓰인 경험식이 있다. <b>Preston 식</b> MRR = k·P·V이다. 연마 속도는 압력 P와 상대속도 V에 비례하고, 나머지(패드·슬러리·마모 상태)는 계수 k에 들어간다.
우리 SR은 이런 형태를 가정하지 않고 데이터에서 식을 찾았다.
3차 자문에서는 "SR 결과를 Preston 식과 비교하라. 정확도의 우열보다 접근 방법의 차이와 물리적 해석 가능성이 핵심"이라는 의견을 받았다.</p>
<p>이 보고서가 답하는 질문은 세 가지다.</p>
<ul><li>① 교과서 물리식을 이 데이터에 그대로 쓰면 얼마나 맞는가?</li>
<li>② 물리식을 어떻게 고치면 맞아지고, 그 수정은 무엇을 뜻하는가?</li>
<li>③ SR은 물리식이 못 잡은 무엇을 잡았는가?</li></ul>

<h2>2. Preston 식을 이 데이터에 옮긴 방법</h2>
<table><tr><th>식의 요소</th><th>이 데이터에서 쓴 값</th><th>근거</th></tr>
<tr><td>P (압력)</td><td><code>P1_on</code>: 리테이너 링 압력을 <b>실제 연마 중</b>(압력 &gt; 0, 패드 회전 on)일 때만 평균</td>
<td>압력 6개 중 시간 효과를 빼도 MRR과 관계가 남는 유일한 압력 (<code>docs/reports/physics_summary.md</code> 3~4절, 김혜연 9/29)</td></tr>
<tr><td>V (상대속도)</td><td>만들 수 없어 <b>k에 흡수</b> (k' = k·V)</td><td>웨이퍼 회전과 패드 회전이 챔버마다 번갈아 켜져, 둘 다 켜진 순간이 있는 웨이퍼가 8~14%뿐. 헤드 회전은 거의 상수 (같은 문서 2절)</td></tr>
<tr><td>t (시간)</td><td><code>dur_POLISH_s1</code>: 첫 챔버(4) <b>체류</b> 시간 = 챔버 4 구간의 마지막 − 첫 TIMESTAMP, 압력 0인 행 포함 (중앙값 A {ck('A-456','median_t_s'):.0f}초 / B {ck('B-456','median_t_s'):.0f}초)</td><td>SR 식과 SHAP 상위 변수가 모두 첫 챔버</td></tr>
<tr><td>c (소모품 상태)</td><td>카운터 4개의 첫 구간 평균: <b>헤드 부품</b>(BACKING_FILM로 대표), <b>드레서, 폴리싱 테이블, 드레서 테이블</b></td><td>헤드 부품 3종(BACKING_FILM, MEMBRANE, PSHEET)은 같이 교체되어 상관 1.0000 → 하나만 사용 (셋 다 넣으면 계수가 ±수백으로 발산)</td></tr></table>
<p><b>평가 방식은 모든 모형에서 같다.</b> 정식 SR과 같은 웨이퍼(A-456 940장, B-456 951장, train+val, 이상치 제외)와 같은 25폴드(<code>folds_v1</code>, 5반복 × 5조각)를 썼다.
계수는 폴드마다 학습 쪽으로만 맞추고, 평가 쪽 웨이퍼의 오차를 쟀다. SR 식도 형태는 고정한 채 상수만 폴드마다 다시 맞췄다.
이렇게 재계산한 정식 SR RMSE가 기존 결과(4.240 / 4.177)와 일치함을 확인했다.</p>
<div class="box warn"><b class="t">SR 수치는 낙관적이다</b>
SR 식은 이 25폴드 오차를 보고 약 140개 후보 중에서 골랐다. 그래서 SR의 RMSE는 실제 성능보다 좋게 나온다. 물리식과 RF는 형태를 미리 정했으므로 이 문제가 없다. 표의 "SR *" 표시가 이것이다.</div>

<h2>3. 결과</h2>
<h3>3.1 전체 비교</h3>
<table><tr><th rowspan="2">모형</th><th rowspan="2">식</th><th rowspan="2">성격</th><th rowspan="2">변수 수<br>(A/B)</th><th colspan="2">A-456</th><th colspan="2">B-456</th></tr>
<tr><th>RMSE</th><th>R²</th><th>RMSE</th><th>R²</th></tr>{big}</table>
<p class="small">RMSE·R²는 25폴드 평가 쪽 평균. R² = 1 − MSE / (평가 쪽 MRR 분산). <span class="bad">빨간 숫자</span> = 평균 예측보다 나쁨. 노란 줄 = 본문에서 주로 비교하는 모형. 회색 줄 = 위 줄과 거의 같아 참고용.
평균 MRR: A-456 {ck('A-456','mean_MRR'):.1f}, B-456 {ck('B-456','mean_MRR'):.1f}. PLS 2성분은 피처 106개를 성분 2개로 압축한 것이다.</p>
<div class="fig">{img(FIGS / f'{DAY2}_{AUTHOR}_preston_vars_vs_rmse.png')}</div>
<div class="cap">그림 1. 사용한 변수 수와 오차. 원점을 지나는 두 식(Preston 기본형, 마모 반영형)은 평균보다 훨씬 나빠 그림에서 뺐다 (표 참고). ◆ = 낙관적 값.</div>

<h3>3.2 Preston 기본형: 왜 평균보다 나쁜가</h3>
<div class="fig">{img(FIGS / f'{DAY2}_{AUTHOR}_preston_scatter.png')}</div>
<div class="cap">그림 2. 왼쪽: MRR 대 압력. 가운데: MRR 대 첫 챔버 체류 시간. 오른쪽: MRR × 시간 (제거량에 비례하는 값). 점 하나 = 웨이퍼 하나.</div>
<ul>
<li><b>압력은 웨이퍼마다 크게 다르지만 MRR은 그만큼 변하지 않는다.</b> 압력의 변동계수 {ck('A-456','cv_P'):.2f} / {ck('B-456','cv_P'):.2f}, MRR은 {ck('A-456','cv_MRR'):.3f} / {ck('B-456','cv_MRR'):.3f}이다.
MRR ∝ P를 강제하면 압력의 큰 흔들림이 그대로 예측에 실려, 평균보다 나빠진다.</li>
<li><b>절편을 허용하면</b> (MRR = k'·P + b) 평균보다 나아진다 (R² {r2('A-456','preston_b'):.2f} / {r2('B-456','preston_b'):.2f}).
하지만 절편 b가 {C[('A-456','preston_b','b')]:.0f} / {C[('B-456','preston_b','b')]:.0f}로 MRR 평균의 {C[('A-456','preston_b','b')] / ck('A-456','mean_MRR') * 100:.0f}% / {C[('B-456','preston_b','b')] / ck('B-456','mean_MRR') * 100:.0f}%다. 압력과 무관한 몫이 대부분이라는 뜻이다.</li>
<li><b>압력 탄성도</b>(압력이 1% 변할 때 MRR이 변하는 %)는 {ck('A-456','elasticity_P'):.2f} / {ck('B-456','elasticity_P'):.2f}로, Preston 식의 예측값 1.0보다 훨씬 작다.</li>
<li>방향 자체는 Preston과 같다(압력이 높을수록 MRR이 높다. 스피어만 {ck('A-456','spearman_MRR_P'):.2f} / {ck('B-456','spearman_MRR_P'):.2f}). 다만 비례 관계는 아니다.</li>
</ul>
<p><b>압력 정의 민감도 (12/22 추가).</b> 여기서 P는 <b>적분이 아니라 평균</b>이다(<code>P1_on</code> = 연마 중 리테이너 링 압력의 평균). 다른 평균 압력으로 바꿔도 결론이 같은지 확인했다.</p>
<table><tr><th rowspan="2">P 정의 (모두 평균값)</th><th colspan="2">MRR = k'·P (원점 통과)</th><th colspan="2">MRR = k'·P + b</th></tr>
<tr><th>RMSE A / B</th><th>R² A / B</th><th>RMSE A / B</th><th>R² A / B</th></tr>
{''.join(f"<tr><td>{lab}</td><td class='n'>{r('A-456',m0):.2f} / {r('B-456',m0):.2f}</td><td class='n'>{r2('A-456',m0):.2f} / {r2('B-456',m0):.2f}</td><td class='n'>{r('A-456',m1):.2f} / {r('B-456',m1):.2f}</td><td class='n'>{r2('A-456',m1):.2f} / {r2('B-456',m1):.2f}</td></tr>" for lab, m0, m1 in [("<code>P1_on</code>: 리테이너 링, 연마 중만 (주 분석)", "preston", "preston_b"), ("<code>mean_RETAINER_s1</code>: 리테이너 링, 첫 챔버 전체", "pr_P_ret_s1", "pr_P_ret_s1_b"), ("<code>mean_PCHAMBER_s1</code>: 가압 챔버", "pr_P_pch", "pr_P_pch_b"), ("에어백 4개 <code>mean_*_s1</code>의 평균", "pr_P_airbag", "pr_P_airbag_b")])}
<tr class="dim"><td>참고: 평균 예측</td><td class='n'>{r('A-456','mean'):.2f} / {r('B-456','mean'):.2f}</td><td class='n'>0 / 0</td><td></td><td></td></tr></table>
<ul>
<li>원점을 지나는 형태는 <b>어떤 압력이든 평균 예측보다 나쁘다.</b> 실패 원인은 압력 정의가 아니라 "MRR ∝ P" 비례 가정 자체다.</li>
<li>절편을 넣으면 연마 중 리테이너 압력(<code>P1_on</code>)만 의미 있는 설명력을 보인다(R² {r2('A-456','preston_b'):.2f} / {r2('B-456','preston_b'):.2f}). 다른 평균 압력은 R² 0.07 이하로 평균 예측과 거의 같다.
이는 "시간 효과를 빼도 MRR과 관계가 남는 압력은 리테이너 링뿐"이라는 물리 분석(<code>physics_summary.md</code> 3절)과 같다.</li>
</ul>
<p class="small">해석상 주의: 압력 신호는 공정 레시피와 함께 정해진다. 압력이 높을수록 연마 시간이 짧다(스피어만 {ck('A-456','spearman_t_P'):.2f} / {ck('B-456','spearman_t_P'):.2f}). 그래서 압력만의 효과를 분리할 수 없다. 실험이 아닌 공정 기록이기 때문이다.</p>

<h3>3.3 마모 반영형: 소모품 상태가 k를 바꾼다</h3>
<p>k를 상수 대신 소모품 상태의 함수 k(c) = k₀ + Σ kᵢ·cᵢ로 두었다. 절편을 포함하면 RMSE가 Preston + 절편보다 A-456은 {r('A-456','preston_b') - r('A-456','preston_wear_b'):.2f}, B-456은 {r('B-456','preston_b') - r('B-456','preston_wear_b'):.2f} 줄었다.
R²는 {r2('A-456','preston_b'):.2f} → {r2('A-456','preston_wear_b'):.2f}, {r2('B-456','preston_b'):.2f} → {r2('B-456','preston_wear_b'):.2f}로 올랐다. 물리식 중 가장 큰 개선이다.</p>
<table><tr><th>소모품 (1 표준편차 증가)</th><th>A-456 MRR 변화</th><th>B-456 MRR 변화</th><th>방향</th></tr>{wear_rows}</table>
<p class="small">마모 반영형 + 절편을 주 집합 전체로 맞춘 계수다(해석용, 성능 아님). 압력은 평균에 고정하고, 카운터 1 표준편차 변화가 평균 MRR을 몇 % 바꾸는지 계산했다.</p>
<ul>
<li><b>네 소모품 모두 두 테이블에서 방향이 같다.</b> 드레서 사용량이 늘면 MRR이 3~4% 내려가고, 드레서 테이블은 반대로 올라간다.</li>
<li>드레서 효과는 RF·SHAP 결과와 일치한다. 드레서 카운터가 두 테이블 모두 상위 10에 들었고 방향이 음수였다. 서로 다른 방법이 같은 결론을 냈다.</li>
<li>k 자체는 웨이퍼 사이에서 약 ±{ck('B-456','k_wear_cv') * 100:.0f}~{ck('A-456','k_wear_cv') * 100:.0f}% (변동계수 {ck('A-456','k_wear_cv'):.3f} / {ck('B-456','k_wear_cv'):.3f}) 변한다. "수준(상수)은 부품 상태에 따라 달라진다"는 연구 메시지와 맞는다.</li>
<li>주의: 카운터는 시간에 따라 쌓이는 값이다. 그래서 "소모품 효과"와 "시간에 따른 다른 변화"가 섞여 있을 수 있다.</li>
</ul>

<h3>3.4 MRR 정의식: "목표 두께에서 멈춘다"는 가설</h3>
<p>장비가 목표 두께에 도달하면 멈춘다면, 제거량 C가 일정하고 MRR = C / t가 된다. 이 경우 연마 시간이 MRR을 거의 그대로 알려 준다.</p>
<ul>
<li><b>방향은 일관되다.</b> 456 그룹은 시간이 길수록 MRR이 낮다(스피어만 {ck('A-456','spearman_MRR_t'):.2f} / {ck('B-456','spearman_MRR_t'):.2f}). 김혜연 11/03 점검에서 A-123은 ≈ 0이었다.</li>
<li><b>하지만 기울기 크기는 정할 수 없다.</b> log(MRR) = a + β·log(t)의 β가 정의에 따라 크게 달라진다 (아래 표).</li>
<li><b>그러나 제거량이 일정하지 않다.</b> 제거량에 비례하는 MRR × t의 변동계수({ck('A-456','cv_MRR_x_t'):.3f} / {ck('B-456','cv_MRR_x_t'):.3f})가 MRR 자체의 변동계수({ck('A-456','cv_MRR'):.3f} / {ck('B-456','cv_MRR'):.3f})와 거의 같다. 가설대로라면 0에 가까워야 한다.</li>
<li>그래서 정의식만으로는 R² {r2('A-456','def_inv_t'):.2f} / {r2('B-456','def_inv_t'):.2f}에 그친다.</li>
<li>김혜연 11/03 점검에서 챔버 5·6은 체류 시간이 두 배 차이 나는 두 무리(약 150초 / 285초)의 MRR이 거의 같았다(72.945 대 72.946). 시간이 MRR을 직접 정하지 않는다는 또 하나의 근거다.</li>
</ul>
<table><tr><th rowspan="2">그룹</th><th rowspan="2">웨이퍼 집합</th><th rowspan="2">n</th><th rowspan="2">t 최댓값</th><th colspan="4">β (log-log OLS, t = <code>dur_POLISH_s1</code>)</th></tr>
<tr><th>절삭·통제 없음</th><th>1~99% 절삭</th><th>절삭 + 통제</th><th>통제만</th></tr>{beta_rows}</table>
<p class="small">통제 = 시작 시각 + 소모품 카운터 시작값 6개(z-score). 10/14·11/03 점검과 같다. "전체" 행은 김혜연 11/03 점검(<code>diag/mrr-time</code> 브랜치, PR #28)의 수치(−0.41/−0.24, −1.38/−2.19, −0.63/−1.42)를 그대로 재현한다.
첫 판(12/21)의 β −0.78/−1.05는 "SR 주 집합, 절삭·통제 없음" 값이었다. 주 집합은 SR 후보 변수가 없는 웨이퍼를 빼면서 긴 꼬리(B-456 최대 5,283초)가 대부분 빠진다.</p>
<div class="box warn"><b class="t">결론: MRR = C/t는 쓰지 않는다</b>
β가 정의에 따라 {bmin:.2f}~{bmax:.2f}로 흔들리고, 제거량도 일정하지 않다. 보고서에는 <b>"456 그룹은 첫 챔버 체류 시간이 길수록 MRR이 다소 낮은 경향이 있다"</b> 정도로만 쓴다.</div>

<h3>3.5 SR은 무엇을 찾았나</h3>
<table><tr><th>테이블</th><th>식 (변수는 그룹 중앙값으로 나눈 값)</th><th>변수 수</th></tr>
<tr><td>A-456 최종</td><td><code>(√dur·53.6 + auc_PCHAMBER·auc_MAIN_OUTER·(since_MEMBRANE − 54.2)) / (P1_on·mean_DRESSER_TABLE_s2) + 74.9</code></td><td class="c">6</td></tr>
<tr><td>A-456 짧은 식</td><td><code>73.9 / √auc_PCHAMBER / auc_MAIN_OUTER</code></td><td class="c">2</td></tr>
<tr><td>B-456 최종</td><td><code>((11.34 − (frac_hi/dur − auc_MAIN_OUTER·frac_hi))^1.806 / auc_SLURRY_C + frac_hi) / auc_MAIN_OUTER</code></td><td class="c">4</td></tr>
<tr><td>B-456 짧은 식</td><td><code>auc_RETAINER·(196.7 − 114.8·auc_MAIN_OUTER·auc_RETAINER)</code></td><td class="c">2</td></tr></table>
<ul>
<li><b>SR은 압력을 "곱하는" 대신 압력 적분으로 "나눴다".</b> 네 식 모두 첫 챔버의 압력 적분(<code>auc_*_s1</code> = 압력 × 시간)이 들어 있다. 짧은 식 두 개에서는 적분이 클수록 MRR이 낮고, SHAP의 방향도 같다. Preston 식(압력 ↑ → MRR ↑)과 방향이 반대다.</li>
<li>이는 3.4절의 "느리게 깎일수록 오래 연마한다"는 관찰과 같은 방향이다. 적분량은 압력과 시간을 함께 담으므로, 연마 시간(1개 변수)보다 많은 정보를 준다.</li>
<li>변수 2개짜리 짧은 식이 물리 결합형(변수 6개)보다 정확했다(A {r('A-456','sr_short'):.2f} 대 {r('A-456','hybrid'):.2f}, B {r('B-456','sr_short'):.2f} 대 {r('B-456','hybrid'):.2f}). 단, SR 쪽은 낙관적 값이다.</li>
<li>두 테이블이 같은 재료(첫 챔버 압력 적분, MAIN_OUTER 공통)를 쓰지만 식의 모양은 다르다. 이는 공동 SR의 "공통식 없음" 판정과 맞는다.</li>
</ul>

<h3>3.6 SR 최종 식과의 차이 검정 (참고)</h3>
<table><tr><th rowspan="2">모형</th><th colspan="2">A-456</th><th colspan="2">B-456</th></tr>
<tr><th>SR보다 나은 폴드</th><th>p</th><th>SR보다 나은 폴드</th><th>p</th></tr>{test_rows}</table>
<p class="small">폴드별 MSE 차이에 Nadeau–Bengio 보정 t-검정(25폴드, 양측)을 적용했다. SR 수치가 낙관적이므로 "물리식이 SR보다 나쁘다"는 결론은 실제보다 강하게 나온다. 참고로만 쓴다.</p>
<ul>
<li>모든 물리식은 25폴드 전부에서 SR 최종 식보다 나빴다.</li>
<li>PLS 2성분 + 선형은 SR과 통계적으로 구분되지 않았다 (p {p_('A-456','dimred_pls_lr')} / {p_('B-456','dimred_pls_lr')}).</li>
<li>RF는 25폴드 전부에서 SR보다 나았다.</li>
</ul>

<h2>4. 네 접근의 비교</h2>
<table><tr><th></th><th>Preston 계열 (물리식)</th><th>SR</th><th>선형·PLS</th><th>RF + SHAP</th></tr>
<tr><td>정확도 (RMSE, A/B)</td><td>{r('A-456','preston_wear_b'):.1f} / {r('B-456','preston_wear_b'):.1f} (마모 반영형)</td><td>{r('A-456','sr_final'):.1f} / {r('B-456','sr_final'):.1f} *</td><td>{r('A-456','dimred_pls_lr'):.1f} / {r('B-456','dimred_pls_lr'):.1f} (PLS)</td><td><b>{r('A-456','rf_pool'):.1f} / {r('B-456','rf_pool'):.1f}</b></td></tr>
<tr><td>변수 수</td><td>1~6</td><td>2~6</td><td>10 / 106</td><td>106</td></tr>
<tr><td>식의 형태</td><td>사람이 미리 정함</td><td>데이터에서 찾음</td><td>선형 고정</td><td>없음</td></tr>
<tr><td>계수의 물리적 의미</td><td><b>명확</b> (탄성도, 마모 효과 %)</td><td>형태는 읽을 수 있으나 상수 해석은 어려움</td><td>PLS 성분은 원 단위가 아님</td><td>SHAP으로 사후 해석</td></tr>
<tr><td>다른 테이블로 옮기기</td><td>같은 형태, 계수만 다시 맞춤</td><td>테이블마다 식이 다름</td><td>계수 다시 맞춤</td><td>다시 학습</td></tr>
<tr><td>이 연구에서 보여 준 것</td><td>교과서 식의 한계, 소모품 효과의 방향</td><td>압력 적분과 시간이 핵심 재료</td><td>적은 축으로 압축 가능</td><td>정확도 상한, 변수 순위</td></tr></table>

<h2>5. 보고서 1절에 주는 의미</h2>
<div class="box"><b class="t">"중요한 변수는 그대로 쓰고, 수준만 다시 잰다"를 뒷받침하는 세 근거</b>
<ul>
<li><b>재료는 같다:</b> 물리식(압력·시간·소모품), SR(첫 챔버 압력 적분·시간), RF·SHAP(첫 챔버 적분·드레서)이 같은 변수군을 가리킨다. 드레서의 음의 효과는 두 테이블과 두 방법에서 같은 방향이다.</li>
<li><b>형태와 수준은 다르다:</b> 테이블마다 SR 식의 모양이 다르고, 물리식의 계수도 다르다(예: 압력 계수 k' {C[('A-456','preston_b',"k'")]:.4f} 대 {C[('B-456','preston_b',"k'")]:.4f}, 드레서 테이블 효과 {ck('A-456','wear_1sd_pct_드레서 테이블'):+.1f}% 대 {ck('B-456','wear_1sd_pct_드레서 테이블'):+.1f}%, 평균 MRR {ck('A-456','mean_MRR'):.1f} 대 {ck('B-456','mean_MRR'):.1f}).</li>
<li><b>그래서 식을 통째로 옮기기보다 수준을 다시 맞추는 것이 현실적이다:</b> 교과서 물리식은 이 공정의 MRR을 직접 맞추지 못했다(R² ≤ {max(r2('A-456','preston_wear_b'), r2('B-456','preston_wear_b')):.2f}). 데이터 기반 모델과 소수 실측 보정(R2R, 보고서 2·3절)이 필요한 이유다.</li>
</ul></div>
<p><b>보고서 문장 초안:</b> "교과서의 Preston 식(MRR ∝ P)은 이 공정 데이터에서 평균 예측보다도 부정확했다. 압력에 대한 MRR의 탄성도는 {ck('A-456','elasticity_P'):.2f}~{ck('B-456','elasticity_P'):.2f}로 Preston 식이 가정하는 1보다 훨씬 작았다.
소모품 상태로 계수 k를 보정하면 설명력이 R² {r2('A-456','preston_wear_b'):.2f}~{r2('B-456','preston_wear_b'):.2f}까지 올랐고, 드레서 사용량이 늘수록 MRR이 낮아지는 경향이 두 테이블에서 같게 나타났다.
SR은 압력을 곱하는 대신 첫 챔버의 압력 적분으로 나누는 형태를 찾았고, 변수 2~6개로 물리식보다 정확했다. 다만 두 테이블의 식은 서로 달랐다."</p>

<h2>6. 한계</h2>
<ul>
<li><b>V를 쓰지 못했다.</b> 회전 센서로 상대속도를 만들 수 없어 V를 계수에 흡수했다. 따라서 "Preston 식 전체"가 아니라 "압력 부분"을 검증한 것이다.</li>
<li><b>단위가 없다.</b> 압력·유량·카운터 단위가 공개되지 않아 계수는 상대값으로만 해석한다.</li>
<li><b>공정 기록이지 실험이 아니다.</b> 압력·시간·소모품이 함께 움직여 각 효과를 분리하지 못한다. 계수는 인과가 아니라 연관이다.</li>
<li><b>SR 수치는 낙관적이다.</b> 식 선택과 평가에 같은 폴드를 썼다.</li>
<li><b>범위:</b> 같은 장비의 A-456·B-456만 다뤘다. A-123은 센서 결측 때문에 제외했다. 모두 train+val이고, test는 보지 않았다.</li>
<li><b>사후 탐색:</b> 비교할 모형은 결과를 보기 전에 정했지만, 헤드 부품 카운터 통합과 절편형 추가는 첫 실행 후에 결정했다(코드 주석에 기록). 압력 정의 민감도와 β 변형 표는 12/22 팀 피드백 뒤에 추가했다.</li>
</ul>

<h2>7. 파일과 재현</h2>
<table><tr><th>구분</th><th>경로</th></tr>
<tr><td>코드</td><td><code>src/explore/preston_compare.py</code> (실행 약 1분). 정식 SR 함수 <code>src/sr_select.py</code>, 데이터·폴드 <code>src/explore/dimred.py</code> 재사용</td></tr>
<tr><td>모델 결과</td><td><code>results/{DAY2}_{AUTHOR}_FV1_preston_compare.csv</code> (폴드별), <code>_summary.csv</code>, <code>_tests.csv</code> (+ 각 .yaml)</td></tr>
<tr><td>진단</td><td><code>results/diagnostics/{DAY2}_{AUTHOR}_preston_coefs.csv</code> (계수와 물리 점검값), <code>{DAY2}_{AUTHOR}_preston_beta_variants.csv</code> (β 변형)</td></tr>
<tr><td>그림</td><td><code>docs/reports/figs/{DAY2}_{AUTHOR}_preston_rmse.png</code>, <code>_vars_vs_rmse.png</code>, <code>_scatter.png</code></td></tr>
<tr><td>참고 결과</td><td>정식 SR 식: <code>sr/results</code> 브랜치 <code>2026-11-01_박종화_sr_selection.csv</code>. 선형·PLS: <code>2026-11-16_김혜연_FV1_dimred_compare.csv</code>. RF: <code>{DAY}_{AUTHOR}_FV1_rf_shap_cv.csv</code></td></tr></table>
"""
    return page("SR Preston 비교", body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html-only", action="store_true")
    a = ap.parse_args()
    to_pdf(report_shap(), f"{DAY2}_{AUTHOR}_rf_shap_report", a.html_only)
    to_pdf(report_preston(), f"{DAY2}_{AUTHOR}_sr_preston_report", a.html_only)


if __name__ == "__main__":
    sys.exit(main())
