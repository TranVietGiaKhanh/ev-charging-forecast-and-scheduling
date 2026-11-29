"""Thêm/làm mới: trục thời gian UTC (3.1), bootstrap khối (5.10), mục 5.11 kiểm thử nhiều giai đoạn, và các phần liên quan.
Chạy được nhiều lần (mục 5.11 được dựng lại, các dòng thêm có kiểm tra trùng).
Chạy SAU refresh_report.py:  python refresh_backtest.py <thư mục dự án> <thư mục unpacked>"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from docx_tools import *

ROOT, U = Path(sys.argv[1]), Path(sys.argv[2])
R = ROOT / "results"
DOC = U / "word" / "document.xml"
head, els, tail = split_body(DOC.read_text(encoding="utf-8"))
sys.path.insert(0, str(ROOT))
from src import config as C
from src import timeaxis as T
from src import session_model as SM

def vn(x, d=0):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
def has(s): return any(s in ptext(e) for e in els if 'w:val="TOC' not in e)
def set_if(key, s, start=0):
    try:
        i = find(els, key, start)
    except KeyError:
        return None
    els[i] = para(els[i], s); return i
cells = lambda r: [ptext(c) for c in re.findall(r'<w:tc>.*?</w:tc>', r, re.S)]

bs = pd.read_csv(R / "backtest_summary.csv")
bf = pd.read_csv(R / "backtest_forecast_metrics.csv")
bq = pd.read_csv(R / "backtest_session_quantiles.csv")
st = pd.read_csv(R / "stats_backtest.csv")
ses = pd.read_csv(C.DATA_PROC / "sessions.csv", parse_dates=["connect"])
main = pd.read_csv(R / "schedule_summary.csv").set_index(["info", "p_max_kW", "policy"])
NF = "LP-rolling-nofc"                       # cùng LP nhưng không dùng dự báo
W = C.BACKTEST_WINDOWS
K = len(W)
ndays = sum((pd.Timestamp(b) - pd.Timestamp(a)).days for a, b in W)
dfmt = lambda a: pd.Timestamp(a).strftime("%d/%m/%y")
wlabel = lambda a, b: f"{dfmt(a)} – {dfmt(pd.Timestamp(b) - pd.Timedelta(days=1))}"
nh = len(pd.read_csv(R / "backtest_forecast_predictions.csv", usecols=[0]))

def g(wid, tariff, info, p, pol, c):
    x = bs[(bs.window == wid) & (bs.tariff == tariff) & (bs["info"] == info) & (bs.p_max_kW == p) & (bs.policy == pol)]
    return float(x[c].iloc[0])

# ------------------------------------------------------------------ 3.1: trục thời gian
hl = pd.to_datetime(pd.read_csv(C.DATA_PROC / "hourly.csv", usecols=["local_time"]).local_time)
nday = hl.dt.date.value_counts()
d25 = " và ".join(f"{d:%d/%m/%Y}" for d in sorted(nday[nday == 25].index))
d23 = " và ".join(f"{d:%d/%m/%Y}" for d in sorted(nday[nday == 23].index))
set_if("Trục thời gian nội bộ là giờ thực",
       f"Trục thời gian nội bộ là giờ thực (UTC): {vn(len(hl))} giờ liên tiếp, mỗi giờ xuất hiện đúng một lần, không có ô trống. "
       "Giờ địa phương (Los Angeles) chỉ dùng cho đặc trưng lịch, khung giờ giá điện, gom theo ngày khi thống kê và "
       f"hiển thị; vì vậy ngày {d25} có 25 giờ địa phương (giờ 01:00 xuất hiện hai lần, ở hai giờ thực khác nhau) và ngày "
       f"{d23} có 23 giờ. Thời lượng đỗ và trễ (lag) tính theo giờ thực, nên trong vài ngày sau khi chuyển giờ, lag24/lag168 ứng "
       "với giờ địa phương lệch 1 giờ. Bản trước dùng giờ địa phương bỏ múi giờ nên gộp một giờ (04/11/2018) và tạo một giờ trống "
       "(10/03/2019); có test kiểm tra cả hai ngày này.")

# ------------------------------------------------------------------ 5.10: bootstrap khối
set_if("Mọi con số ở chương 4 và chương 5",
       "Mọi con số ở chương 4 và chương 5 được tính trên một khoảng kiểm thử 40 ngày. Mục này kiểm tra các khác biệt đó có thật hay "
       "chỉ do 40 ngày này tình cờ thuận lợi (src/stats_tests.py, run_04_stats.py); mục 5.11 lặp lại toàn bộ trên nhiều giai đoạn.")
set_if("cho cả dự báo và lập lịch",
       f"**Bootstrap khối theo ngày** (moving block bootstrap, dạng vòng) cho cả dự báo và lập lịch: ghép ngẫu nhiên các khối "
       f"{C.BOOT_BLOCK_DAYS} ngày liên tiếp cho đủ số ngày, lặp 10.000 lần, tính lại chỉ số trên tổng các ngày được chọn; khoảng tin "
       "cậy (KTC) 95% là phân vị 2,5% và 97,5%. Lấy theo khối thay vì từng ngày lẻ vì các ngày liền nhau phụ thuộc nhau (xe đỗ qua "
       "đêm, chu kỳ tuần), nên KTC không bị hẹp giả tạo. Ngày tính theo lịch địa phương. Một khác biệt có ý nghĩa khi KTC không chứa 0.")
set_if("Bảng 17. Bootstrap", f"Bảng 17. Bootstrap khối {C.BOOT_BLOCK_DAYS} ngày cho các kết luận lập lịch (40 ngày, 10.000 lần)")

# ------------------------------------------------------------------ mục 5.11 (dựng lại mỗi lần)
if has("5.11. Kiểm thử nhiều giai đoạn"):
    a = find(els, "5.11. Kiểm thử nhiều giai đoạn")
    b = find(els, "Nhận xét", a)
    del els[a:b]
i_nx = find(els, "Nhận xét", find(els, "5.10. Kiểm định thống kê"))
els[i_nx] = para(els[i_nx], "5.12. Nhận xét")

T_body = els[find(els, "Mục 5.5 cho thấy")]
T_bullet = els[find(els, "Mỗi xe có cổng riêng")]
T_h2 = els[find(els, "5.9. Giá trị của dự báo")]
i = find(els, "Bảng 15. LP-rolling có và không")
T_cap, T_spacer = els[i], els[i + 2]
T7 = els[find(els, "Tối ưu: thiếu", kind="t")]
P, BL, CAP = (lambda s: para(T_body, s)), (lambda s: para(T_bullet, s)), (lambda s: para(T_cap, s))

TF = C.TARIFFS[C.TARIFF]
SUMMER = next(s["months"] for s in TF["seasons"] if 7 in s["months"])
is_summer = lambda a, b: any(m in SUMMER for m in pd.date_range(a, pd.Timestamp(b) - pd.Timedelta(days=1)).month)
n_sum = sum(is_summer(a, b) for a, b in W)
summer_txt = (f", và {n_sum} cửa sổ có ngày thuộc mùa hè 06–09 khi giá cao điểm lên "
              f"${vn(max(s['weekday_price'][2] for s in TF['seasons']), 5)}/kWh" if n_sum else "")
PREV_SUMMER = (5, 6.5)                       # bản dùng chung tham số mùa đông: số cửa sổ hè đắt hơn LP-basic, mức đắt nhất (%)
PREV_Q, PREV_RED = "0,85 / 0,15", 55        # kết quả bản trước (chọn phân vị trên 4 tuần, LP cũ), ghi lại để so sánh
# bản 28/11 (LP chưa dùng dự báo): LP-rolling so với LP-basic (predicted 40 kW) giảm kWh thiếu, số cửa sổ, chi phí tăng (%);
# LP so với không điều khiển gộp và ở khoảng chính (%), phí đỉnh khoảng chính ($)
PREV_FC = dict(u=630, uw="15/18", c=0.6, sav=44.8, main=43.15, main_d=789.63)
ch_main = bq[bq.window == C.SIM_START[:10]].iloc[0]
red_w_main = 100 * (1 - g(C.SIM_START[:10], C.TARIFF, "predicted", 40, "LP-rolling", "unmet_energy_kWh")
                    / g(C.SIM_START[:10], C.TARIFF, "declared", 40, "LP-rolling", "unmet_energy_kWh"))
rows18 = []
for a, b in W:
    w0, w1 = T.utc(a), T.utc(b)
    n_s = int(((ses.connect >= w0) & (ses.connect < w1)).sum())
    fN = bf[(bf.window == a) & (bf.target == "N")].set_index("model")["MAE"]
    sav = g(a, C.TARIFF, "oracle", 40, "LP-rolling", "cost_saving_vs_uncontrolled_%")
    ud, up = g(a, C.TARIFF, "declared", 40, "LP-rolling", "unmet_energy_kWh"), g(a, C.TARIFF, "predicted", 40, "LP-rolling", "unmet_energy_kWh")
    lp, nf = g(a, C.TARIFF, "predicted", 40, "LP-rolling", "unmet_energy_kWh"), g(a, C.TARIFF, "predicted", 40, NF, "unmet_energy_kWh")
    q = bq[bq.window == a].iloc[0]
    rows18.append([wlabel(a, b) + ("*" if is_summer(a, b) else ""), vn(n_s), f"{vn(fN['SeasonalNaive_24h'], 2)} → {vn(fN['MLP'], 2)}", vn(sav, 2) + "%",
                   (vn(100 * (1 - up / ud)) + "%") if ud > 0.05 else "–", vn(nf - lp, 1) + " kWh", f"{vn(q.q_kwh, 2)} / {vn(q.q_dur, 2)}"])
t18 = table(T7, ["Cửa sổ", "Số phiên", "MAE N: SN24 → MLP", "LP tiết kiệm (oracle, 40 kW)", "Dự báo từng xe: giảm kWh thiếu (40 kW)",
                 "Dùng dự báo trong LP: giảm kWh thiếu (predicted, 40 kW)", "Phân vị chọn (kWh / đỗ)"], rows18)

lab = {f"LP-rolling so với FCFS-Uncontrolled": "LP so với không điều khiển: tiết kiệm",
       "predicted so với declared (LP-rolling)": "Dự báo từng xe so với khai báo: giảm thiếu",
       "LLF so với LP-rolling": "LLF so với LP: giảm thiếu",
       "LP-rolling so với LP-rolling-nofc": "LP dùng dự báo so với không dự báo",
       "LP-rolling so với LP-basic": "LP cải tiến so với LP cơ bản"}
def flab(c, metric=""):
    if c in ("LP-rolling so với LP-basic", "LP-rolling so với LP-rolling-nofc"):
        return lab[c] + (": tiết kiệm" if "chi phí" in metric else ": giảm thiếu")
    if c in lab: return lab[c]
    m = re.match(r"(\w+) so với (\w+)", c)
    nm = {"SeasonalNaive_24h": "SN24", "RandomForest": "RF"}
    return f"Dự báo {nm.get(m.group(1), m.group(1))} so với {nm.get(m.group(2), m.group(2))}: giảm MAE"
def fcfg(c):
    c = c.replace(f"{C.TARIFF}, ", "")
    c = re.sub(r"\(DM p = ([\d.]+)\)", lambda m: "(DM p < 0,001)" if float(m.group(1)) < 0.001 else f"(DM p = {vn(float(m.group(1)), 3)})", c)
    return c.replace(f", {K} cửa sổ", "")
rows19 = []
for _, r in st.iterrows():
    unit, d = ("%", 1) if r.metric.startswith("%") else (" kWh", 1)
    rows19.append([flab(r.comparison, r.metric), fcfg(r.config), f"{vn(r.estimate, d)}{unit}", f"{vn(r.CI95_low, d)} – {vn(r.CI95_high, d)}{unit}",
                   r.windows_positive, f"{vn(r.window_min, d)} – {vn(r.window_max, d)}{unit}", r.significant_95.capitalize()])
t19 = table(T7, ["Kết luận", "Cấu hình", f"Gộp {K} cửa sổ", "KTC 95%", "Số cửa sổ cùng chiều", "Theo cửa sổ: nhỏ nhất – lớn nhất",
                 "Có ý nghĩa?"], rows19)

# diễn giải sinh từ dữ liệu
def phrase(r):
    unit, d = ("%", 1) if r.metric.startswith("%") else (" kWh", 1)
    lb = flab(r.comparison, r.metric)
    lb = lb if lb[1:2].isupper() else lb[0].lower() + lb[1:]       # giữ nguyên chữ viết tắt như "LP"
    return (f"{lb}, {fcfg(r.config)}: {vn(r.estimate, d)}{unit} (KTC {vn(r.CI95_low, d)} – "
            f"{vn(r.CI95_high, d)}{unit}, {r.windows_positive} cửa sổ cùng chiều)")
sig, nsig = st[st.significant_95 == "có"], st[st.significant_95 == "không"]
mw = C.SIM_START[:10]                                     # cửa sổ trùng khoảng kiểm thử chính
consistent = abs(g(mw, C.TARIFF, "oracle", 40, "LP-rolling", "total_cost_USD") - float(main.loc[("oracle", 40.0, "LP-rolling"), "total_cost_USD"])) < 0.01
sec = [
    para(T_h2, "5.11. Kiểm thử nhiều giai đoạn (rolling-origin)"),
    P(f"Khoảng kiểm thử 40 ngày chỉ là một giai đoạn và nằm hoàn toàn trong chế độ ít xe. Để xem các kết luận có ổn định theo thời "
      f"gian không, toàn bộ quy trình được lặp lại trên {K} cửa sổ liên tiếp từ {dfmt(W[0][0])} đến "
      f"{dfmt(pd.Timestamp(W[-1][1]) - pd.Timedelta(days=1))} ({ndays} ngày, gồm cả giai đoạn chuyển chế độ 11/2018 và {int((nday != 24).sum())} lần chuyển "
      f"giờ DST{summer_txt}; src/backtest.py, run_05_backtest.py). Cửa sổ {wlabel(mw, dict(W)[mw])} là khoảng kiểm thử chính. "
      "Với mỗi cửa sổ:"),
    BL("huấn luyện lại 7 mô hình dự báo chỉ trên dữ liệu trước cửa sổ (từ 08/05/2018);"),
    BL(f"huấn luyện lại mô hình nhu cầu từng xe trên các phiên đã kết thúc trước cửa sổ, chọn phân vị bằng mô phỏng LP trên "
       f"{C.BACKTEST_VAL_DAYS} ngày ngay trước cửa sổ; giá trị mặc định cho phiên không khai báo cũng chỉ học từ các phiên trước đó;"),
    BL("mô phỏng các chiến lược cần cho kết luận chính ở P_max " + " và ".join(vn(p) for p in C.BACKTEST_PMAX) +
       f" kW, biểu giá {C.TARIFFS[C.TARIFF]['name']}, cả ba kịch bản thông tin."),
    P(f"Kết quả theo ngày của mọi cửa sổ được ghép thành {ndays} ngày liên tiếp và kiểm định bằng bootstrap khối {C.BOOT_BLOCK_DAYS} "
      f"ngày; dự báo được kiểm định thêm bằng Diebold–Mariano trên toàn bộ {vn(nh)} giờ."
      + (f" Cửa sổ {wlabel(mw, dict(W)[mw])} cho đúng các con số của mục 5.5–5.9, xác nhận quy trình nhiều giai đoạn nhất quán với quy trình chính." if consistent else "")),
    CAP(f"Bảng 18. Kết quả theo từng cửa sổ ({wlabel(mw, dict(W)[mw])} là khoảng kiểm thử chính; * = giá mùa hè)"), t18, T_spacer,
    CAP(f"Bảng 19. Kiểm định gộp {K} cửa sổ (bootstrap khối {C.BOOT_BLOCK_DAYS} ngày, 10.000 lần; “cùng chiều” = số cửa sổ có ước "
        "lượng dương)"), t19, T_spacer,
    P("Có ý nghĩa thống kê khi gộp mọi cửa sổ: " + ("; ".join(phrase(r) for _, r in sig.iterrows()) if len(sig) else "không có kết luận nào") + "."),
    P("Không có ý nghĩa khi gộp: " + ("; ".join(phrase(r) for _, r in nsig.iterrows()) if len(nsig) else "không có") + ". "
      "Một kết luận chỉ đứng vững ở khoảng kiểm thử chính mà không đứng vững khi gộp nhiều giai đoạn thì không nên khái quát hóa."),
]
tot = lambda a, pol, c="total_cost_USD": g(a, C.TARIFF, "oracle", 40, pol, c)
SW = [a for a, b in W if is_summer(a, b)]
WW = [a for a, _ in W if a not in SW]
rr = lambda xs: f"{vn(min(xs), 1)}–{vn(max(xs), 1)}"
if SW:
    sav_s = [g(a, C.TARIFF, "oracle", 40, "LP-rolling", "cost_saving_vs_uncontrolled_%") for a in SW]
    sav_w = [g(a, C.TARIFF, "oracle", 40, "LP-rolling", "cost_saving_vs_uncontrolled_%") for a in WW]
    dsh = lambda ws: [100 * tot(a, "FCFS-Uncontrolled", "demand_cost_USD") / tot(a, "FCFS-Uncontrolled") for a in ws]
    sec.append(P(f"**Mùa hè.** Ở {len(SW)} cửa sổ có giá mùa hè, LP tiết kiệm {rr(sav_s)}% so với sạc không điều khiển (các cửa "
                 f"sổ còn lại: {rr(sav_w)}%). Chênh lệch giá theo giờ lớn hơn nhưng mức tiết kiệm lại thấp hơn, vì phần tiết kiệm chính "
                 f"đến từ phí công suất đỉnh mà phí này chỉ chiếm {rr(dsh(SW))}% hóa đơn không điều khiển vào mùa hè (các cửa sổ còn "
                 f"lại: {rr(dsh(WW))}%)."))
lpb = {a: 100 * (1 - tot(a, "LP-rolling") / tot(a, "LP-basic")) for a, _ in W}
rb_c = st[(st.comparison == "LP-rolling so với LP-basic") & st.config.str.contains("predicted") & st.metric.str.contains("chi phí")].iloc[0]
rb_u = st[(st.comparison == "LP-rolling so với LP-basic") & st.config.str.contains("predicted") & ~st.metric.str.contains("chi phí")].iloc[0]
rb_o = st[(st.comparison == "LP-rolling so với LP-basic") & st.config.str.contains("oracle")].iloc[0]
ci = lambda r, u, s=1: f"KTC {vn(min(s * r.CI95_low, s * r.CI95_high), 1)} – {vn(max(s * r.CI95_low, s * r.CI95_high), 1)}{u}"
lp_txt = (f"**LP cải tiến so với LP-basic.** Gộp {K} cửa sổ (kịch bản predicted, 40 kW), phí đỉnh trong hàm mục tiêu, khoảng "
          f"đệm trước giờ rời và các phần dùng dự báo (đoạn “LP dùng dự báo” dưới đây) giảm {vn(rb_u.estimate, 1)} kWh thiếu ({ci(rb_u, ' kWh')}, {rb_u.windows_positive} cửa sổ cùng chiều), "
          f"đổi lại chi phí {'tăng' if rb_c.estimate < 0 else 'giảm'} {vn(abs(rb_c.estimate), 1)}% ({ci(rb_c, '%', -1 if rb_c.estimate < 0 else 1)}). "
          f"Ở kịch bản oracle, LP cải tiến {'đắt' if rb_o.estimate < 0 else 'rẻ'} hơn LP-basic {vn(abs(rb_o.estimate), 1)}% "
          f"({ci(rb_o, '%', -1 if rb_o.estimate < 0 else 1)}, {rb_o.significant_95} ý nghĩa thống kê). ")
if SW:
    neg_s = [lpb[a] for a in SW]
    dE = sum(tot(a, "LP-rolling", "energy_cost_USD") - tot(a, "LP-basic", "energy_cost_USD") for a in SW)
    dD = sum(tot(a, "LP-rolling", "demand_cost_USD") - tot(a, "LP-basic", "demand_cost_USD") for a in SW)
    pen_s, dem_s = C.LP_LATE_PENALTY["Mùa hè"], C.LP_DEMAND_BY_SEASON["Mùa hè"]
    tn = pd.read_csv(R / "tune_lp_summer.csv").groupby(["penalty", "demand"])[["unmet", "objective"]].sum()
    off_all = (tn.xs(False, level="demand").objective < tn.xs(True, level="demand").objective).all()
    u0, uS = tn.loc[(0.0, dem_s), "unmet"], tn.loc[(pen_s, dem_s), "unmet"]
    gp = lambda a, pol, c: g(a, C.TARIFF, "predicted", 40, pol, c)
    pr_s = [100 * (gp(a, "LP-rolling", "total_cost_USD") / gp(a, "LP-basic", "total_cost_USD") - 1) for a in SW]
    du_s = sum(gp(a, "LP-basic", "unmet_energy_kWh") - gp(a, "LP-rolling", "unmet_energy_kWh") for a in SW)
    lp_s = (f"**Theo mùa (oracle, 40 kW).** Khi dùng chung tham số mùa đông, LP cải tiến đắt hơn LP-basic ở {PREV_SUMMER[0]}/"
               f"{len(SW)} cửa sổ mùa hè, tới {vn(PREV_SUMMER[1], 1)}%: mức phạt khoảng đệm đẩy việc sạc khỏi giờ cuối (thường sau "
               "18 giờ, giá rẻ) vào 12–18 giờ (giá cao điểm), và phí đỉnh trong hàm mục tiêu cũng trải tải sang giờ cao điểm. Vì vậy "
               "hai tham số này được chọn lại cho mùa hè trên 06–09/2018, trước mọi khoảng kiểm thử (tools/tune_lp_season.py; P_max "
               "60 và 80 kW vì hè 2018 tải trạm gấp đôi khoảng chọn tham số mùa đông). "
               + ("Tắt phí đỉnh trong hàm mục tiêu cho kết quả kiểm định tốt hơn ở mọi mức phạt" if off_all and not dem_s else
                  f"Phí đỉnh trong hàm mục tiêu: {'bật' if dem_s else 'tắt'}")
               + f"; mức phạt tốt nhất vẫn là {vn(pen_s, 1)} $/kWh, vì hè 2018 trạm đông nên khoảng đệm giảm kWh thiếu từ "
               f"{vn(u0)} xuống {vn(uS)} kWh (cộng mọi cấu hình kiểm định). Với tham số mới, ở mùa hè 2019 LP cải tiến vẫn đắt hơn "
               f"LP-basic ở {sum(x < 0 for x in neg_s)}/{len(SW)} cửa sổ nhưng tối đa {vn(-min(neg_s), 1)}% ("
               + (f"phí đỉnh {'giảm' if dD < 0 else 'tăng'} ${vn(abs(dD))}, " if abs(dD) >= 0.5 else "phí đỉnh như nhau, ")
               + f"tiền điện năng {'tăng' if dE > 0 else 'giảm'} ${vn(abs(dE))}); ở kịch bản predicted, phần đắt thêm {rr(pr_s)}% đổi được {vn(du_s)} kWh thiếu ít hơn. "
               "Phần còn lại là cái giá của khoảng đệm: hè 2019 trạm vắng hơn hè 2018 nhiều nên khoảng đệm ít khi cần đến. Ở các cửa "
               f"sổ không thuộc mùa hè, LP cải tiến rẻ hơn LP-basic ở {sum(lpb[a] > 0 for a in WW)}/{len(WW)} cửa sổ.")
sec.append(P(lp_txt))
if SW:
    sec.append(P(lp_s))
# LP dùng dự báo: tham số chọn trên khoảng kiểm định (tools/tune_lp_forecast.py) và so với bản trước (PREV_FC)
tf = pd.read_csv(R / "tune_lp_forecast.csv")
t1, t2 = tf[tf.stage == 1], tf[tf.stage == 2]
o0 = t1[(t1.gate == 0) & (t1.unc_h == 0)].objective.sum()
o1 = sum(t1[(t1.gate == C.LP_GATE_ARRIVALS) & (t1["info"] == i) & (t1.unc_h == C.LP_SAFETY_UNC_H[i])].objective.sum()
         for i in C.INFO_SCENARIOS)
s2 = t2.groupby(["alpha", "coef"])[["cost", "unmet", "objective"]].sum()
b2, c2 = s2.loc[(0.0, "proxy")], s2.loc[(C.LP_PEAK_ALPHA or 0.0, C.LP_PEAK_COEF)]
od = t2[(t2["info"] == "oracle") & (t2.p_max == t2.p_max.max())].set_index(["alpha", "coef"]).demand_cost
fa = od.xs("full", level="coef").idxmin()
r_sav = st[st.comparison == "LP-rolling so với FCFS-Uncontrolled"].iloc[0]
nf_st = st[st.comparison == "LP-rolling so với LP-rolling-nofc"]
nf_u, nf_c = nf_st[~nf_st.metric.str.contains("chi phí")].iloc[0], nf_st[nf_st.metric.str.contains("chi phí")].iloc[0]
gm = lambda c: g(mw, C.TARIFF, "oracle", 40, "LP-rolling", c)
fc_txt = (f"**LP dùng dự báo.** LP-rolling dùng dự báo Random Forest ngoài mẫu theo ba cách: (1) phần đệm chống dồn tải chỉ bật cho "
          f"xe mà dự báo còn ít nhất {vn(C.LP_GATE_ARRIVALS, 1)} xe đến trước giờ rời của nó; (2) phần đệm cho độ bất định của giờ "
          "rời theo kịch bản thông tin (" + ", ".join(f"{k} {vn(v, 1)} giờ" for k, v in C.LP_SAFETY_UNC_H.items()) +
          f"); (3) mục tiêu đỉnh tháng bằng {vn(C.LP_PEAK_ALPHA or 0, 1)} × tải dự báo lớn nhất trong tầm nhìn. Trên khoảng kiểm "
          f"định {dfmt(C.SESSION_VAL_START)}–{dfmt(pd.Timestamp(C.SIM_START) - pd.Timedelta(days=1))}, (1)–(2) giảm mục tiêu kiểm "
          f"định (hóa đơn + {vn(C.BIG_M)} $/kWh thiếu) {vn(100 * (1 - o1 / o0), 1)}%; (3) giảm thêm "
          f"{vn(100 * (1 - c2.objective / b2.objective), 1)}%, gần như toàn bộ nhờ ít kWh thiếu hơn ({vn(b2.unmet)} → "
          f"{vn(c2.unmet)} kWh), còn chi phí tăng ${vn(c2.cost - b2.cost)}. Mục tiêu đỉnh không giảm được phí đỉnh: đỉnh lớn nhất "
          f"vẫn bằng P_max ở mọi cấu hình; tính cả phí tháng cho phần vượt mục tiêu (α = {vn(fa, 1)}) chỉ giảm phí đỉnh "
          f"{vn(100 * (1 - od[(fa, 'full')] / od[(0.0, 'proxy')]), 1)}% ở oracle {vn(t2.p_max.max())} kW nhưng làm tăng kWh thiếu. "
          f"Trên {K} cửa sổ kiểm thử, so với bản trước khi LP dùng dự báo, LP-rolling giảm {vn(rb_u.estimate)} kWh thiếu so với "
          f"LP-basic (predicted, 40 kW; bản trước {vn(PREV_FC['u'])} kWh), {rb_u.windows_positive} cửa sổ cùng chiều (bản trước "
          f"{PREV_FC['uw']}), chi phí {'tăng' if rb_c.estimate < 0 else 'giảm'} {vn(abs(rb_c.estimate), 1)}% (bản trước tăng "
          f"{vn(PREV_FC['c'], 1)}%). Cái giá nằm ở kịch bản oracle: mục tiêu đỉnh làm LP dùng công suất tới mức tải dự báo ngay cả "
          f"khi đỉnh thực của tháng thấp hơn, nên LP tiết kiệm {vn(r_sav.estimate, 1)}% so với sạc không điều khiển (bản trước "
          f"{vn(PREV_FC['sav'], 1)}%); ở khoảng kiểm thử chính {vn(gm('cost_saving_vs_uncontrolled_%'), 2)}% (bản trước "
          f"{vn(PREV_FC['main'], 2)}%), phí đỉnh tăng từ ${vn(PREV_FC['main_d'], 2)} lên ${vn(gm('demand_cost_USD'), 2)}. So với "
          f"cùng LP không dùng dự báo (predicted, 40 kW, gộp {K} cửa sổ), dự báo giảm {vn(nf_u.estimate)} kWh thiếu "
          f"({ci(nf_u, ' kWh')}, {nf_u.windows_positive} cửa sổ cùng chiều), chi phí {'tăng' if nf_c.estimate < 0 else 'giảm'} "
          f"{vn(abs(nf_c.estimate), 1)}% ({ci(nf_c, '%', -1 if nf_c.estimate < 0 else 1)}).")
sec.append(P(fc_txt))
qd_mode = bq.q_dur.mode().iloc[0]
red_m = st[(st.comparison == "predicted so với declared (LP-rolling)") & st.config.str.contains(", 40")].iloc[0]
sec.append(P(f"**Độ ổn định của mô hình từng xe.** Với khoảng chọn phân vị {C.BACKTEST_VAL_DAYS // 7} tuần, phân vị thời gian đỗ "
             f"là {vn(qd_mode, 2)} ở {int((bq.q_dur == qd_mode).sum())}/{K} cửa sổ, còn phân vị kWh đổi "
             f"{int((bq.q_kwh.diff().fillna(0) != 0).sum())} lần giữa hai cửa sổ liền nhau. Dự báo từng xe giảm kWh thiếu ở "
             f"{red_m.windows_positive} cửa sổ (40 kW). Kết quả của một cửa sổ đơn lẻ vẫn phụ thuộc nhiều vào phân vị chọn được: ở "
             f"khoảng kiểm thử chính, bản trước chọn trên 4 tuần (q = {PREV_Q}) và giảm {PREV_RED}% kWh thiếu; bản này chọn trên "
             f"{C.BACKTEST_VAL_DAYS // 7} tuần (q = {vn(ch_main['q_kwh'], 2)} / {vn(ch_main['q_dur'], 2)}) và chỉ giảm "
             f"{vn(red_w_main)}%. Vì vậy nên dựa vào số gộp nhiều cửa sổ hơn là một khoảng kiểm thử."))
ud_w = {a: g(a, C.TARIFF, "declared", 40, "LP-rolling", "unmet_energy_kWh") for a, _ in W}
top = max(ud_w, key=ud_w.get)
share = ud_w[top] / max(sum(ud_w.values()), 1e-9)
if share > 0.4:
    wb = dict(W)[top]
    n_top = int(((ses.connect >= T.utc(top)) & (ses.connect < T.utc(wb))).sum())
    sec.append(P(f"Lưu ý khi đọc số gộp: các tổng kWh thiếu bị chi phối bởi cửa sổ {wlabel(top, wb)} ({vn(n_top)} phiên, chiếm "
                 f"{vn(100 * share)}% tổng kWh thiếu của LP ở kịch bản khai báo, 40 kW), khi lượng xe còn ở chế độ đông và 40 kW không "
                 "đủ. Tỷ lệ % gộp cũng được tính trên tổng nên cũng nghiêng về cửa sổ này; vì vậy cần đọc kèm cột “Số cửa sổ cùng "
                 "chiều” và khoảng nhỏ nhất – lớn nhất theo cửa sổ."))
i_nx = find(els, "5.12. Nhận xét")
els[i_nx:i_nx] = sec

# ------------------------------------------------------------------ tóm tắt
def short(comp, cfg_part, unmet=False):
    r = st[(st.comparison == comp) & st.config.str.contains(cfg_part, regex=False)]
    r = (r[~r.metric.str.contains("chi phí")] if unmet else r).iloc[0]
    unit = "%" if r.metric.startswith("%") else " kWh"
    return r, f"{vn(r.estimate, 1)}{unit} (KTC {vn(r.CI95_low, 1)} – {vn(r.CI95_high, 1)}{unit}, {r.windows_positive} cửa sổ cùng chiều)"
r1, s1 = short("LP-rolling so với FCFS-Uncontrolled", f"{C.TARIFF}, oracle, 40")
r2, s2 = short("predicted so với declared (LP-rolling)", f"{C.TARIFF}, predicted/declared, 40")
r3, s3 = short("LP-rolling so với LP-rolling-nofc", f"{C.TARIFF}, predicted, 40", unmet=True)
sum_txt = (f"Kiểm thử trên {K} cửa sổ liên tiếp ({ndays} ngày): LP tiết kiệm {s1}; dự báo từng xe giảm kWh thiếu {s2}"
           f"{'' if r2.significant_95 == 'có' else ' – không có ý nghĩa khi gộp'}; dùng dự báo trong LP giảm kWh thiếu (predicted, 40 kW) {s3}"
           f"{'' if r3.significant_95 == 'có' else ' – không có ý nghĩa khi gộp'}.")
if has("Kiểm thử trên") and has("cửa sổ liên tiếp ("):
    set_if("cửa sổ liên tiếp (", sum_txt)
else:
    i = find(els, "Dự báo số xe đến và tải trạm giúp LP")
    els[i + 1:i + 1] = [para(els[i], sum_txt)]
set_if("Bản cập nhật ngày 25/11/2026",
       "Bản cập nhật ngày 25/11/2026 bổ sung hai hướng gắn dự báo với lập lịch: (1) dự báo nhu cầu của từng xe (kWh cần, thời gian "
       "đỗ) bằng học máy từ lịch sử của chính người dùng, tạo thành kịch bản thông tin thứ ba “predicted”; (2) LP+forecast, đưa dự báo "
       "số xe đến vào LP dưới dạng “xe ảo” (đã bỏ ở bản 29/11 vì tác dụng nhỏ). Chi phí điện tính theo biểu giá SCE TOU-EV-4 khớp với nơi lấy dữ liệu, gồm phí công suất đỉnh (mục 5.3). Trục thời "
       "gian nội bộ dùng giờ thực (UTC) nên không gộp hay thiếu giờ khi chuyển giờ mùa hè/đông. Các kết luận được kiểm định bằng "
       f"Diebold–Mariano và bootstrap khối {C.BOOT_BLOCK_DAYS} ngày, rồi lặp lại trên {K} cửa sổ kiểm thử liên tiếp (mục 5.10–5.11).")

lp_sum = (f"LP cải tiến (mới): thêm phí công suất đỉnh vào hàm mục tiêu, khoảng đệm {vn(C.LP_SAFETY_H, 1)} giờ trước giờ rời "
          "(bật theo dự báo số xe đến) và mục tiêu đỉnh tháng từ dự báo tải. "
          f"Gộp {K} cửa sổ, kWh thiếu giảm {vn(rb_u.estimate, 1)} kWh so với LP-basic (kịch bản predicted, 40 kW; "
          f"{rb_u.windows_positive} cửa sổ cùng chiều), đổi lại chi phí {'tăng' if rb_c.estimate < 0 else 'giảm'} "
          f"{vn(abs(rb_c.estimate), 1)}%" + (f". Mùa hè dùng tham số riêng chọn trên hè 2018 (tắt phí đỉnh trong hàm mục tiêu), "
                                             f"nhưng vẫn đắt hơn LP-basic tới {vn(-min(neg_s), 1)}% (trước khi chọn riêng: "
                                             f"{vn(PREV_SUMMER[1], 1)}%) vì hè 2019 trạm vắng nên khoảng đệm ít khi cần."
                                             if SW and min(neg_s) < 0 else "."))
if has("LP cải tiến (mới)"):
    set_if("LP cải tiến (mới)", lp_sum)
else:
    i = find(els, "cửa sổ liên tiếp (")
    els[i + 1:i + 1] = [para(els[i], lp_sum)]
upd = (f"Bản cập nhật ngày 28/11/2026 mở rộng dữ liệu lên 22 tháng (thêm 05/2019–02/2020, gồm mùa hè 2019) và {K} cửa sổ kiểm "
       f"thử; đưa phí công suất đỉnh và khoảng đệm trước giờ rời vào LP (giữ bản cũ là LP-basic để so sánh); và kéo dài khoảng "
       f"chọn phân vị của mô hình từng xe lên {C.BACKTEST_VAL_DAYS // 7} tuần.")
if has("Bản cập nhật ngày 28/11/2026"):
    set_if("Bản cập nhật ngày 28/11/2026", upd)
else:
    i = find(els, "Bản cập nhật ngày 25/11/2026")
    els[i + 1:i + 1] = [para(els[i], upd)]
upd2 = ("Bản cập nhật ngày 29/11/2026 cho LP dùng dự báo ngoài mẫu: bật khoảng đệm chống dồn tải theo dự báo số xe đến, thêm "
        "khoảng đệm cho độ bất định của giờ rời theo kịch bản thông tin, và đặt mục tiêu đỉnh tháng từ dự báo tải. Kết quả: ít kWh "
        f"thiếu hơn ({rb_u.windows_positive} cửa sổ cùng chiều so với LP-basic), nhưng mục tiêu đỉnh không giảm được phí đỉnh và ở "
        "kịch bản oracle làm chi phí tăng nhẹ (mục 5.11). Cùng đợt này, mô hình chính được thu gọn: bỏ LP+reserve, LP+forecast "
        "(“xe ảo”) và ba mô hình dự báo phụ (trung bình lịch sử, Decision Tree, Seasonal Naive 168h); giá trị của dự báo được đo "
        "bằng cùng LP không dùng dự báo (mục 5.9).")
if has("Bản cập nhật ngày 29/11/2026"):
    set_if("Bản cập nhật ngày 29/11/2026", upd2)
else:
    i = find(els, "Bản cập nhật ngày 28/11/2026")
    els[i + 1:i + 1] = [para(els[i], upd2)]

# ------------------------------------------------------------------ 5.12: lợi ích dự báo từng xe theo nhiều giai đoạn
bm = pd.read_csv(R / "stats_bootstrap.csv")
red_main = bm[(bm.comparison == "predicted so với declared (LP-rolling)") & (bm.config == f"{C.TARIFF}, 40 kW")].iloc[0]
maxgap = max(float(main.loc[("oracle", p, "LP-rolling"), "unmet_energy_kWh"]) - float(main.loc[("oracle", p, "Offline-optimal"), "unmet_energy_kWh"])
             for p in C.P_MAX_LIST)
stable = r2.significant_95 == "có" and r2.window_min > 0
set_if("Dự báo nhu cầu từng xe có giá trị",
       f"**Dự báo nhu cầu từng xe có giá trị lớn{'' if stable else ' nhưng không ổn định'}.** Ở khoảng kiểm thử chính, thay khai báo "
       f"bằng dự báo học máy giảm {vn(red_main.estimate)}% năng lượng thiếu của LP ở 40 kW; gộp {K} cửa sổ, mức giảm là "
       f"{vn(r2.estimate)}% (KTC {vn(r2.CI95_low)} – {vn(r2.CI95_high)}%), dao động từ {vn(r2.window_min)}% đến {vn(r2.window_max)}% "
       f"theo cửa sổ ({r2.windows_positive} cửa sổ cùng chiều). Lợi ích tối đa của dự báo số xe đến (khoảng cách giữa LP và tối ưu "
       f"biết trước) chỉ tối đa {vn(maxgap, 1)} kWh ở khoảng kiểm thử chính. Nếu đầu tư cho dự báo, nên ưu tiên dự "
       "báo nhu cầu của từng xe" + ("." if stable else ", nhưng cần thêm dữ liệu người dùng (userID chỉ có từ khoảng 10/2018) để lợi "
       "ích ổn định."))

# ------------------------------------------------------------------ chương 7
set_if("Chỉ có dữ liệu của một trạm",
       f"Chỉ có dữ liệu của một trạm: kiểm thử nhiều giai đoạn gồm {K} cửa sổ ({ndays} ngày), nhưng các cửa sổ đầu có ít dữ "
       "liệu huấn luyện và nằm sát giai đoạn chuyển chế độ; chưa kiểm tra trên trạm khác. Bootstrap khối vẫn coi các khối là độc lập.")
sa = pd.read_csv(C.DATA_PROC / "sessions.csv", parse_dates=["connect", "disconnect", "done_charging", "requested_departure"])
sa = sa.sort_values("connect").reset_index(drop=True)
ins = (sa.connect >= T.utc(C.SIM_START)) & (sa.connect < T.utc(C.SIM_END))
no_hist = 100 * (SM.session_features(sa).loc[ins, "u_n"] == 0).mean()   # lúc cắm xe chưa có phiên nào đã kết thúc
set_if("Mô hình nhu cầu từng xe cần userID",
       f"Mô hình nhu cầu từng xe cần userID; phiên không có lịch sử người dùng lúc cắm xe (ẩn danh hoặc người dùng mới: "
       f"{vn(no_hist)}% phiên trong khoảng mô phỏng, riêng ẩn danh {vn(100 * sa.loc[ins, 'user_id'].isna().mean())}%) chỉ dựa vào "
       f"giờ đến và khai báo. Kể cả khi chọn phân vị trên {C.BACKTEST_VAL_DAYS // 7} tuần, lợi ích ở một cửa sổ đơn lẻ vẫn thay đổi nhiều theo "
       "phân vị chọn được (mục 5.11). Ngay cả với dự báo này, LP vẫn sạc thiếu nhiều hơn LLF khi không biết đúng nhu cầu.")
set_if("kết hợp LP với cơ chế an toàn kiểu LLF",
       "**Lập lịch:** chọn tham số khoảng đệm theo mức đông của trạm chứ không chỉ theo mùa giá (hè 2018 đông gấp đôi hè 2019 "
       "nên mức phạt chọn được vẫn cao); kết hợp LP với cơ chế an "
       "toàn kiểu LLF (buộc sạc ngay xe có độ trễ cho phép nhỏ, dùng công suất dư để sạc tiếp) để giảm năng lượng thiếu khi thông tin không chắc chắn (mục 5.12: khi trạm dư công suất, LP vẫn để một phần xe không sạc đủ còn LLF thì không); LP nhiều kịch "
       "bản dùng cả phân phối dự báo thay vì một phân vị; LP có tầm nhìn tới cuối tháng cho phí công suất đỉnh (mục tiêu đỉnh "
       "bằng α × tải dự báo lớn nhất trong tầm nhìn 24 giờ chưa giảm được phí đỉnh, mục 5.11; khi không bị giới hạn, LP tự để đỉnh cao hơn mức cần, mục 5.12).")
set_if("python download_caltech.py ",
       f"python download_caltech.py --start {pd.Timestamp(C.DATA_START):%Y-%m-%d} --end "
       f"{pd.Timestamp(C.DATA_END) - pd.Timedelta(days=1):%Y-%m-%d}   # tải dữ liệu (cần mạng)")
set_if("python run_05_backtest.py", "python run_05_backtest.py               # kiểm thử nhiều giai đoạn (~70 phút)")

# ------------------------------------------------------------------ chương 6, 8, phụ lục
i = find(els, "Mở rộng dữ liệu 12 tháng", kind="t")
for name, content, files in [
        ("Trục thời gian UTC", "Lưu mọi mốc theo giờ thực (UTC), đổi sang giờ địa phương chỉ khi tạo đặc trưng lịch, áp khung giờ giá "
         "điện, gom ngày và hiển thị; hết gộp/thiếu giờ khi chuyển DST; test cho hai ngày chuyển giờ",
         "timeaxis.py, preprocess.py, forecasting.py, scheduling.py, tests/test_preprocess.py"),
        ("Bootstrap khối và kiểm thử nhiều giai đoạn", f"Bootstrap khối {C.BOOT_BLOCK_DAYS} ngày; lặp toàn bộ quy trình trên {K} cửa "
         "sổ liên tiếp (huấn luyện lại mọi mô hình cho từng cửa sổ) và kiểm định gộp; chỉ học từ phiên đã kết thúc trước mốc",
         "stats_tests.py, backtest.py, run_05_backtest.py, session_model.py"),
        ("Biểu giá khớp dữ liệu", "Thay biểu giá Việt Nam bằng SCE TOU-EV-4 (biểu giá nhóm ACN dùng với dữ liệu Caltech), đơn vị USD, "
         "tính phí công suất đỉnh vào chi phí", "config.py, scheduling.py, stats_tests.py, backtest.py, make_demo_page.py"),
        ("LP cải tiến", f"Đưa phí công suất đỉnh vào hàm mục tiêu LP; khoảng đệm {vn(C.LP_SAFETY_H, 1)} giờ trước giờ rời (chọn trên "
         "khoảng kiểm định); giữ LP-basic để so sánh", "scheduling.py, config.py, run_03_schedule.py, backtest.py, stats_tests.py"),
        ("Mở rộng dữ liệu 22 tháng", f"Tải thêm 05/2019–02/2020; {K} cửa sổ kiểm thử, gồm mùa hè 2019; khoảng chọn phân vị của mô "
         f"hình từng xe dài {C.BACKTEST_VAL_DAYS // 7} tuần; báo cáo tự làm mới chương 1–3 từ dữ liệu",
         "config.py, download_caltech.py, run_01_preprocess.py, tools/report/refresh_data.py"),
        ("LP dùng dự báo", "Khoảng đệm chống dồn tải bật theo dự báo số xe đến; khoảng đệm cho độ bất định của giờ rời theo kịch "
         "bản; mục tiêu đỉnh tháng từ dự báo tải; tham số chọn trên 25/01–21/03/2019",
         "scheduling.py, config.py, run_03_schedule.py, backtest.py, tools/tune_lp_forecast.py"),
        ("Thu gọn mô hình", "Bỏ LP+reserve, LP+forecast (xe ảo), dự báo hoàn hảo và ba mô hình dự báo phụ (trung bình lịch sử, "
         "Decision Tree, SN168); thêm LP-rolling-nofc để đo giá trị của dự báo; xóa dữ liệu 1 tháng cũ và script sinh dữ liệu giả",
         "scheduling.py, forecasting.py, stats_tests.py, backtest.py, run_03_schedule.py, make_demo_page.py")]:
    if name not in ptext(els[i]):
        rs = rows_of(els[i]); last = rs[-1]
        n0 = int(ptext(re.findall(r'<w:tc>.*?</w:tc>', last, re.S)[0]))
        els[i] = els[i].replace(last, last + shade(set_row(last, [str(n0 + 1), name, content, files]), (len(rs) - 1) % 2 == 1))
if not has("python run_05_backtest.py"):
    i = find(els, "python run_04_stats.py")
    els[i:i] = [para(els[i], "python run_05_backtest.py                # kiểm thử nhiều giai đoạn")]
if not has("python tests/test_preprocess.py"):
    i = find(els, "python tests/test_stats.py")
    els[i + 1:i + 1] = [para(els[i], "python tests/test_preprocess.py         # kiểm tra trục thời gian quanh DST")]
i = find(els, "DATA_START / DATA_END", kind="t")
for row in [["BOOT_BLOCK_DAYS", f"{C.BOOT_BLOCK_DAYS} ngày", "độ dài khối của bootstrap khối"],
            ["BACKTEST_WINDOWS", f"{K} cửa sổ, {dfmt(W[0][0])} – {dfmt(pd.Timestamp(W[-1][1]) - pd.Timedelta(days=1))}",
             f"kiểm thử nhiều giai đoạn; P_max {' và '.join(vn(p) for p in C.BACKTEST_PMAX)} kW"],
            ["BACKTEST_VAL_DAYS", f"{C.BACKTEST_VAL_DAYS} ngày", "khoảng chọn phân vị của mô hình từng xe trước mỗi cửa sổ"],
            ["LP_DEMAND_CHARGE", "True", "đưa phí công suất đỉnh vào hàm mục tiêu LP-rolling (đơn giá / số ngày còn lại của tháng)"],
            ["LP_DEMAND_BY_SEASON", " / ".join(f"{k}: {'bật' if v else 'tắt'}" for k, v in C.LP_DEMAND_BY_SEASON.items()),
             "bật/tắt phí đỉnh trong hàm mục tiêu theo mùa giá điện"],
            ["LP_SAFETY_H, LP_LATE_PENALTY", f"{vn(C.LP_SAFETY_H, 1)} giờ; " +
             " / ".join(f"{k}: {vn(v, 1)} $/kWh" for k, v in C.LP_LATE_PENALTY.items()),
             "khoảng đệm trước giờ rời dự kiến và mức phạt mỗi kWh sạc trong khoảng đó, theo mùa"],
            ["LP_GATE_ARRIVALS, LP_SAFETY_UNC_H", f"{vn(C.LP_GATE_ARRIVALS, 1)} xe; " +
             " / ".join(f"{k}: {vn(v, 1)} giờ" for k, v in C.LP_SAFETY_UNC_H.items()),
             "bật khoảng đệm chống dồn tải khi dự báo còn xe đến; khoảng đệm thêm cho độ bất định của giờ rời"],
            ["LP_PEAK_ALPHA, LP_PEAK_COEF", f"{vn(C.LP_PEAK_ALPHA or 0, 1)}; {C.LP_PEAK_COEF}",
             "mục tiêu đỉnh tháng = α × tải dự báo lớn nhất trong tầm nhìn"]]:
        rs = rows_of(els[i])
        old = [r for r in rs if cells(r)[0] == row[0]]
        if old:
            els[i] = els[i].replace(old[0], set_row(old[0], row), 1)
        else:
            els[i] = els[i].replace(rs[-1], rs[-1] + shade(set_row(rs[-1], row), (len(rs) - 1) % 2 == 1))

DOC.write_text(head + "".join(els) + tail, encoding="utf-8")
print("ok; consistent main window:", consistent)
