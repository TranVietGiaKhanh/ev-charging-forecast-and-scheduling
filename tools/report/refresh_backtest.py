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
        print(f"  set_if: không thấy đoạn \"{key[:50]}\"")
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
       "với giờ địa phương lệch 1 giờ. Nếu dùng giờ địa phương bỏ múi giờ thì sẽ gộp một giờ (04/11/2018) và tạo một giờ trống "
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
ch_main = bq[bq.window == C.SIM_START[:10]].iloc[0]
red_w_main = 100 * (1 - g(C.SIM_START[:10], C.TARIFF, "predicted", 40, "LP-rolling", "unmet_energy_kWh")
                    / g(C.SIM_START[:10], C.TARIFF, "declared", 40, "LP-rolling", "unmet_energy_kWh"))
CLEAN0 = C.SIM_START[:10]          # tham số LP mùa đông chọn trên [SESSION_VAL_START, SIM_START): từ cửa sổ này trở đi mới ngoài mẫu
NCL = sum(a >= CLEAN0 for a, _ in W)
n_pre = sum(pd.Timestamp(b) <= pd.Timestamp(C.SESSION_VAL_START) for a, b in W)
n_ovl = K - NCL - n_pre
rows18 = []
for a, b in W:
    w0, w1 = T.utc(a), T.utc(b)
    n_s = int(((ses.connect >= w0) & (ses.connect < w1)).sum())
    fN = bf[(bf.window == a) & (bf.target == "N")].set_index("model")["MAE"]
    sav = g(a, C.TARIFF, "oracle", 40, "LP-rolling", "cost_saving_vs_uncontrolled_%")
    ud, up = g(a, C.TARIFF, "declared", 40, "LP-rolling", "unmet_energy_kWh"), g(a, C.TARIFF, "predicted", 40, "LP-rolling", "unmet_energy_kWh")
    lp, nf = g(a, C.TARIFF, "predicted", 40, "LP-rolling", "unmet_energy_kWh"), g(a, C.TARIFF, "predicted", 40, NF, "unmet_energy_kWh")
    q = bq[bq.window == a].iloc[0]
    rows18.append([wlabel(a, b) + ("*" if is_summer(a, b) else "") + ("†" if a < CLEAN0 else ""), vn(n_s), f"{vn(fN['SeasonalNaive_24h'], 2)} → {vn(fN['MLP'], 2)}", vn(sav, 2) + "%",
                   (vn(100 * (1 - up / ud)) + "%") if ud > 0.05 else "–", vn(nf - lp, 1) + " kWh", f"{vn(q.q_kwh, 2)} / {vn(q.q_dur, 2)}"])
t18 = table(T7, ["Cửa sổ", "Số phiên", "MAE N: SN24 → MLP", "LP tiết kiệm (oracle, 40 kW)", "Dự báo từng xe: giảm kWh thiếu (40 kW)",
                 "Dùng dự báo trong LP: giảm kWh thiếu (predicted, 40 kW)", "Phân vị chọn (kWh / đỗ)"], rows18)

lab = {f"LP-rolling so với FCFS-Uncontrolled": "LP so với không điều khiển: tiết kiệm",
       "predicted so với declared (LP-rolling)": "Dự báo từng xe so với khai báo: giảm thiếu",
       "LLF so với LP-rolling": "LLF so với LP: giảm thiếu",
       "LP-rolling so với LP-rolling-nofc": "LP dùng dự báo so với không dự báo",
       "LP-hybrid so với LP-rolling": "Hybrid so với LP-rolling",
       "LLF so với LP-hybrid": "LLF so với Hybrid: giảm thiếu",
       "LP-rolling so với LP-basic": "LP cải tiến so với LP cơ bản"}
def flab(c, metric=""):
    if c in ("LP-rolling so với LP-basic", "LP-rolling so với LP-rolling-nofc", "LP-hybrid so với LP-rolling"):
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
                   f"{r.windows_positive}; {vn(r.window_min, d)} – {vn(r.window_max, d)}{unit}",
                   f"{vn(r.clean_estimate, d)}{unit} ({vn(r.clean_CI95_low, d)} – {vn(r.clean_CI95_high, d)}{unit}; {r.clean_windows_positive})",
                   f"{r.significant_95.capitalize()} / {r.clean_significant_95.capitalize()}"])
t19 = table(T7, ["Kết luận", "Cấu hình", f"Gộp {K} cửa sổ", "KTC 95%", "Số cửa sổ cùng chiều; theo cửa sổ: nhỏ nhất – lớn nhất",
                 f"Chỉ {NCL} cửa sổ ngoài mẫu hoàn toàn (KTC 95%; cùng chiều)", f"Có ý nghĩa? ({K} / {NCL} cửa sổ)"], rows19)

# diễn giải sinh từ dữ liệu
def phrase(r):
    unit, d = ("%", 1) if r.metric.startswith("%") else (" kWh", 1)
    lb = flab(r.comparison, r.metric)
    lb = lb if lb[1:2].isupper() else lb[0].lower() + lb[1:]       # giữ nguyên chữ viết tắt như "LP"
    return (f"{lb}, {fcfg(r.config)}: {vn(r.estimate, d)}{unit} (KTC {vn(r.CI95_low, d)} – "
            f"{vn(r.CI95_high, d)}{unit}, {r.windows_positive} cửa sổ cùng chiều)")
sig, nsig = st[st.significant_95 == "có"], st[st.significant_95 == "không"]
fcr, sig = sig[sig.group == "Dự báo"], sig[sig.group != "Dự báo"]       # dự báo tóm gọn một câu, chi tiết ở Bảng 19
csig = st[(st.significant_95 == "có") & (st.clean_significant_95 == "có")]
mw = C.SIM_START[:10]                                     # cửa sổ trùng khoảng kiểm thử chính
consistent = abs(g(mw, C.TARIFF, "oracle", 40, "LP-rolling", "total_cost_USD") - float(main.loc[("oracle", 40.0, "LP-rolling"), "total_cost_USD"])) < 0.01
sec = [
    para(T_h2, "5.11. Kiểm thử nhiều giai đoạn"),
    P(f"Khoảng kiểm thử 40 ngày chỉ là một giai đoạn và nằm hoàn toàn trong chế độ ít xe. Để xem các kết luận có ổn định theo thời "
      f"gian không, toàn bộ quy trình được lặp lại trên {K} cửa sổ liên tiếp từ {dfmt(W[0][0])} đến "
      f"{dfmt(pd.Timestamp(W[-1][1]) - pd.Timedelta(days=1))} ({ndays} ngày, gồm cả giai đoạn chuyển chế độ 11/2018 và {int((nday != 24).sum())} lần chuyển "
      f"giờ DST{summer_txt}; src/backtest.py, run_05_backtest.py). Cửa sổ {wlabel(mw, dict(W)[mw])} là khoảng kiểm thử chính. "
      "Với mỗi cửa sổ:"),
    BL(f"huấn luyện lại {bf.model.nunique()} mô hình dự báo ({', '.join(sorted(bf.model.unique()))}) chỉ trên dữ liệu trước cửa "
       "sổ (từ 08/05/2018);"),
    BL(f"huấn luyện lại mô hình nhu cầu từng xe trên các phiên đã kết thúc trước cửa sổ, chọn phân vị bằng mô phỏng LP trên "
       f"{C.BACKTEST_VAL_DAYS} ngày ngay trước cửa sổ; giá trị mặc định cho phiên không khai báo cũng chỉ học từ các phiên trước đó;"),
    BL("mô phỏng các chiến lược cần cho kết luận chính ở P_max " + " và ".join(vn(p) for p in C.BACKTEST_PMAX) +
       f" kW, biểu giá {C.TARIFFS[C.TARIFF]['name']}, cả ba kịch bản thông tin."),
    P(f"**Cửa sổ nào hoàn toàn ngoài mẫu.** Dự báo, mô hình từng xe và giá trị mặc định được học lại chỉ từ dữ liệu trước mỗi "
      "cửa sổ, nhưng các tham số LP mùa đông (mức phạt khoảng đệm, cổng dự báo, khoảng đệm theo kịch bản, mục tiêu đỉnh) được chọn "
      f"một lần trên {pd.Timestamp(C.SESSION_VAL_START):%d/%m/%Y}–{pd.Timestamp(C.SIM_START) - pd.Timedelta(days=1):%d/%m/%Y}. "
      f"Vì vậy {n_pre} cửa sổ đầu dùng tham số chọn bằng dữ liệu xảy ra sau chúng và {n_ovl} cửa sổ trùng khoảng chọn tham số "
      f"(đánh dấu † ở Bảng 18); chỉ {NCL} cửa sổ từ {dfmt(CLEAN0)} trở đi là ngoài mẫu hoàn toàn (tham số mùa hè chọn trên hè 2018, "
      f"trước mọi cửa sổ). Bảng 19 vì vậy cho kết quả kiểm định trên cả {K} cửa sổ và riêng {NCL} cửa sổ này; {K - NCL} cửa sổ đầu "
      "nên xem là kiểm thử hồi cứu."),
    P(f"Kết quả theo ngày của mọi cửa sổ được ghép thành {ndays} ngày liên tiếp và kiểm định bằng bootstrap khối {C.BOOT_BLOCK_DAYS} "
      f"ngày; dự báo được kiểm định thêm bằng Diebold–Mariano trên toàn bộ {vn(nh)} giờ."
      + (f" Cửa sổ {wlabel(mw, dict(W)[mw])} cho đúng các con số của mục 5.5–5.9, xác nhận quy trình nhiều giai đoạn nhất quán với quy trình chính." if consistent else "")),
    CAP(f"Bảng 18. Kết quả theo từng cửa sổ ({wlabel(mw, dict(W)[mw])} là khoảng kiểm thử chính; * = giá mùa hè; † = trước hoặc trùng "
        "khoảng chọn tham số LP)"), t18, T_spacer,
    CAP(f"Bảng 19. Kiểm định gộp {K} cửa sổ (bootstrap khối {C.BOOT_BLOCK_DAYS} ngày, 10.000 lần; “cùng chiều” = số cửa sổ có ước "
        "lượng dương)"), t19, T_spacer,
    P("Có ý nghĩa thống kê khi gộp mọi cửa sổ: "
      + (f"dự báo: mọi mô hình học máy tốt hơn SN24 ở cả N và L (giảm MAE "
         f"{vn(fcr[fcr.comparison.str.endswith('SeasonalNaive_24h')].estimate.min(), 1)}–"
         f"{vn(fcr[fcr.comparison.str.endswith('SeasonalNaive_24h')].estimate.max(), 1)}%), MLP tốt hơn RF ("
         + ", ".join(f"{r.config[0]}: {vn(r.estimate, 1)}%" for _, r in fcr[fcr.comparison == 'MLP so với RandomForest'].iterrows())
         + "); " if len(fcr) == (st.group == "Dự báo").sum() else "")
      + ("; ".join(phrase(r) for _, r in sig.iterrows()) if len(sig) else "không có kết luận lập lịch nào") + "."),
    P(f"**Chỉ trên {NCL} cửa sổ ngoài mẫu hoàn toàn:** {len(csig)}/{len(st)} kết luận có ý nghĩa khi gộp {K} cửa sổ vẫn có ý nghĩa"
      + (", tức không kết luận nào dựa vào các cửa sổ dùng tham số chọn sau chúng" if len(csig) == len(st) else
         " (" + "; ".join(phrase(r) for _, r in st[(st.significant_95 == "có") & (st.clean_significant_95 != "có")].iterrows())
         + " chỉ có ý nghĩa khi gộp cả các cửa sổ hồi cứu)")
      + f". Các tổng kWh nhỏ hơn vì {NCL} cửa sổ này đều sau lần chuyển chế độ 11/2018 (ví dụ LLF thiếu ít hơn LP-rolling "
      f"{vn(float(st[st.comparison == 'LLF so với LP-rolling'].clean_estimate.iloc[0]), 1)} kWh thay vì "
      f"{vn(float(st[st.comparison == 'LLF so với LP-rolling'].estimate.iloc[0]), 1)} kWh)."),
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
    tsum = pd.read_csv(R / "tune_lp_summer.csv")
    tn = tsum.groupby(["penalty", "demand"])[["unmet", "objective"]].sum()
    off_all = (tn.xs(False, level="demand").objective < tn.xs(True, level="demand").objective).all()
    u0, uS = tn.loc[(0.0, dem_s), "unmet"], tn.loc[(pen_s, dem_s), "unmet"]
    gp = lambda a, pol, c: g(a, C.TARIFF, "predicted", 40, pol, c)
    pr_s = [100 * (gp(a, "LP-rolling", "total_cost_USD") / gp(a, "LP-basic", "total_cost_USD") - 1) for a in SW]
    du_s = sum(gp(a, "LP-basic", "unmet_energy_kWh") - gp(a, "LP-rolling", "unmet_energy_kWh") for a in SW)
    lp_s = (f"**Theo mùa (oracle, 40 kW).** Nếu dùng chung tham số mùa đông, LP cải tiến đắt hơn LP-basic ở mùa hè: mức phạt "
               "khoảng đệm đẩy việc sạc khỏi giờ cuối (thường sau "
               "18 giờ, giá rẻ) vào 12–18 giờ (giá cao điểm), và phí đỉnh trong hàm mục tiêu cũng trải tải sang giờ cao điểm. Vì vậy "
               "hai tham số này được chọn lại cho mùa hè trên 06–09/2018, trước mọi khoảng kiểm thử (tools/tune_lp_season.py; P_max "
               f"{', '.join(vn(p) for p in sorted(tsum.p_max.unique())[:-1])} và {vn(tsum.p_max.max())} kW: tải hè 2018 gấp đôi khoảng chọn tham số mùa đông nên hai "
               "mức đầu tương ứng 30 và 40 kW, mức cuối là giới hạn lỏng). "
               + ("Tắt phí đỉnh trong hàm mục tiêu cho kết quả kiểm định tốt hơn ở mọi mức phạt" if off_all and not dem_s else
                  f"Phí đỉnh trong hàm mục tiêu: {'bật' if dem_s else 'tắt'}")
               + f"; mức phạt tốt nhất vẫn là {vn(pen_s, 1)} $/kWh, vì hè 2018 trạm đông nên khoảng đệm giảm kWh thiếu từ "
               f"{vn(u0)} xuống {vn(uS)} kWh (cộng mọi cấu hình kiểm định). Với tham số mới, ở mùa hè 2019 LP cải tiến vẫn đắt hơn "
               f"LP-basic ở {sum(x < 0 for x in neg_s)}/{len(SW)} cửa sổ nhưng tối đa {vn(-min(neg_s), 1)}% ("
               + (f"phí đỉnh {'giảm' if dD < 0 else 'tăng'} ${vn(abs(dD))}, " if abs(dD) >= 0.5 else "phí đỉnh như nhau, ")
               + f"tiền điện năng {'tăng' if dE > 0 else 'giảm'} ${vn(abs(dE))}); ở kịch bản predicted, phần đắt thêm {rr(pr_s)}% đổi được {vn(du_s)} kWh thiếu ít hơn. "
               "Phần còn lại là cái giá của khoảng đệm; nhiều khả năng vì hè 2019 trạm vắng hơn hè 2018 nhiều nên khoảng đệm ít khi "
               "cần đến (chưa kiểm chứng riêng). Ở các cửa "
               f"sổ không thuộc mùa hè, LP cải tiến rẻ hơn LP-basic ở {sum(lpb[a] > 0 for a in WW)}/{len(WW)} cửa sổ.")
sec.append(P(lp_txt))
if SW:
    sec.append(P(lp_s))
# LP dùng dự báo: tham số chọn trên khoảng kiểm định (tools/tune_lp_forecast.py)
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
          f"{vn(c2.unmet)} kWh), còn chi phí tăng ${vn(c2.cost - b2.cost)}. Mục tiêu đỉnh không giảm được phí đỉnh: ở "
          f"{' và '.join(vn(p) for p in sorted(t2.p_max.unique()) if p <= C.P_MAX_KW)} kW đỉnh lớn nhất vẫn bằng P_max ở mọi cấu "
          f"hình; tính cả phí tháng cho phần vượt mục tiêu (α = {vn(fa, 1)}) chỉ giảm phí đỉnh "
          f"{vn(100 * (1 - od[(fa, 'full')] / od[(0.0, 'proxy')]), 1)}% ở oracle {vn(t2.p_max.max())} kW nhưng làm tăng kWh thiếu. "
          f"Cái giá nằm ở kịch bản oracle: mục tiêu đỉnh làm LP dùng công suất tới mức tải dự báo ngay cả khi đỉnh thực của tháng "
          f"thấp hơn; ở khoảng kiểm thử chính, phí đỉnh của LP-rolling là ${vn(gm('demand_cost_USD'), 2)} so với "
          f"${vn(g(mw, C.TARIFF, 'oracle', 40, NF, 'demand_cost_USD'), 2)} khi không dùng dự báo. So với "
          f"cùng LP không dùng dự báo (predicted, 40 kW, gộp {K} cửa sổ), dự báo giảm {vn(nf_u.estimate)} kWh thiếu "
          f"({ci(nf_u, ' kWh')}, {nf_u.windows_positive} cửa sổ cùng chiều), chi phí {'tăng' if nf_c.estimate < 0 else 'giảm'} "
          f"{vn(abs(nf_c.estimate), 1)}% ({ci(nf_c, '%', -1 if nf_c.estimate < 0 else 1)}).")
sec.append(P(fc_txt))
# mô hình dự báo nào đưa vào LP: MLP (MAE thấp hơn) hay Random Forest (tools/tune_lp_forecast.py --model MLP, tools/compare_forecast_model.py)
if (R / "fc_model_stats.csv").exists():
    sys.path.insert(0, str(ROOT / "tools"))
    from tune_lp_forecast import choose
    fm = pd.read_csv(R / "fc_model_stats.csv")
    ob = {m: choose(pd.read_csv(R / f"tune_lp_forecast{'' if m == C.FORECAST_MODEL else '_' + m}.csv")) for m in ("RandomForest", "MLP")}
    same = ob["MLP"][:4] == ob["RandomForest"][:4]
    mr = st[st.comparison == "MLP so với RandomForest"]
    mr = mr.set_index(mr.config.str[0])
    un = fm[fm.metric.str.contains("thiếu")]
    co = fm[fm.metric.str.contains("chi phí")]
    fu = lambda pol, i: un[(un.policy == pol) & (un["info"] == i) & (un.p_max_kW == 40)].iloc[0]
    lp_p, hy_p = fu("LP-rolling", "predicted"), fu("LP-hybrid", "predicted")
    sec.append(P(
        f"**MAE tốt hơn có cho lịch sạc tốt hơn không?** MLP dự báo tốt hơn Random Forest (gộp {K} cửa sổ, MAE giảm "
        f"{vn(mr.loc['N'].estimate, 1)}% với N và {vn(mr.loc['L'].estimate, 1)}% với L), nhưng LP dùng Random Forest. Chọn lại mọi tham "
        f"số dùng dự báo của LP với dự báo MLP trên cùng khoảng kiểm định cho ra "
        + ("đúng các tham số như Random Forest" if same else "tham số khác") +
        f", và mục tiêu kiểm định tốt nhất là ${vn(ob['MLP'][4])} so với ${vn(ob['RandomForest'][4])} của Random Forest; theo quy "
        f"tắc chọn không nhìn tập kiểm thử, Random Forest được giữ. Trên {K} cửa sổ, thay Random Forest bằng MLP (cùng tham số) "
        f"làm kWh thiếu lệch tối đa {vn(un.estimate.abs().max(), 1)} kWh trên tổng {vn(un.rf_total.min())}–{vn(un.rf_total.max())} kWh "
        f"(ở predicted, 40 kW: LP-rolling {vn(-lp_p.estimate, 1)} kWh, KTC {vn(-lp_p.CI95_high, 1)} – {vn(-lp_p.CI95_low, 1)} kWh; "
        f"Hybrid {vn(-hy_p.estimate, 1)} kWh, KTC {vn(-hy_p.CI95_high, 1)} – {vn(-hy_p.CI95_low, 1)} kWh; số dương = MLP thiếu nhiều hơn), "
        + ("không cấu hình nào có ý nghĩa thống kê" if (un.significant_95 == "không").all() else
           f"{(un.significant_95 == 'có').sum()}/{len(un)} cấu hình có ý nghĩa thống kê ("
           + "; ".join(f"{r.policy}, {r['info']}, {vn(r.p_max_kW)} kW: MLP thiếu {'ít' if r.estimate > 0 else 'nhiều'} hơn "
                       f"{vn(abs(r.estimate), 1)} kWh" for _, r in un[un.significant_95 == "có"].iterrows()) + ")")
        + f", "
        f"và chi phí lệch tối đa {vn(co.estimate.abs().max(), 2)}%. Như vậy độ chính xác dự báo N, L tốt hơn không chuyển thành lịch "
        "sạc tốt hơn: trong thiết kế này dự báo N, L chỉ bật khoảng đệm và đặt mục tiêu đỉnh, nên đóng vai trò nhánh bổ trợ; thông "
        "tin quyết định chất lượng lịch là ước lượng nhu cầu của từng xe (mục 5.8)."))
qd_mode = bq.q_dur.mode().iloc[0]
red_m = st[(st.comparison == "predicted so với declared (LP-rolling)") & st.config.str.contains(", 40")].iloc[0]
sec.append(P(f"**Độ ổn định của mô hình từng xe.** Với khoảng chọn phân vị {C.BACKTEST_VAL_DAYS // 7} tuần, phân vị thời gian đỗ "
             f"là {vn(qd_mode, 2)} ở {int((bq.q_dur == qd_mode).sum())}/{K} cửa sổ, còn phân vị kWh đổi "
             f"{int((bq.q_kwh.diff().fillna(0) != 0).sum())} lần giữa hai cửa sổ liền nhau. Dự báo từng xe giảm kWh thiếu ở "
             f"{red_m.windows_positive} cửa sổ (40 kW). Kết quả của một cửa sổ đơn lẻ vẫn phụ thuộc nhiều vào phân vị chọn được: ở "
             f"khoảng kiểm thử chính (q = {vn(ch_main['q_kwh'], 2)} / {vn(ch_main['q_dur'], 2)}) mức giảm chỉ là "
             f"{vn(red_w_main)}%, so với {vn(red_m.estimate, 1)}% khi gộp. Vì vậy nên dựa vào số gộp nhiều cửa sổ hơn là một khoảng "
             "kiểm thử."))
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
           f"{'' if r3.significant_95 == 'có' else ' – không có ý nghĩa khi gộp'}. "
           + (f"Mọi kết luận này vẫn có ý nghĩa khi chỉ dùng {NCL} cửa sổ sau khoảng chọn tham số LP, tức hoàn toàn ngoài mẫu."
              if len(csig) == len(st) else f"Chỉ dùng {NCL} cửa sổ hoàn toàn ngoài mẫu, {len(csig)}/{len(st)} kết luận vẫn có ý nghĩa."))
if has("Kiểm thử trên") and has("cửa sổ liên tiếp ("):
    set_if("cửa sổ liên tiếp (", sum_txt)
else:
    i = find(els, "Dự báo số xe đến và tải trạm giúp LP")
    els[i + 1:i + 1] = [para(els[i], sum_txt)]
# lịch sử các bản cập nhật nằm ở bảng công việc (chương 6), không kể trong tóm tắt
while has("Bản cập nhật ngày"):
    del els[find(els, "Bản cập nhật ngày")]

# tóm tắt gọn: so sánh LP cải tiến với LP-basic nằm ở mục 5.11, không lặp lại ở tóm tắt
if has("LP-rolling cải tiến:"):
    del els[find(els, "LP-rolling cải tiến:")]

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
       f"biết trước) chỉ là {vn(maxgap, 1)} kWh ở khoảng kiểm thử chính. Nếu đầu tư cho dự báo, nên ưu tiên dự "
       "báo nhu cầu của từng xe" + ("." if stable else ", nhưng cần thêm dữ liệu người dùng (userID chỉ có từ khoảng 10/2018) để lợi "
       "ích ổn định."))

# ------------------------------------------------------------------ chương 7
set_if("Chỉ có dữ liệu của một trạm",
       f"Chỉ có dữ liệu của một trạm: kiểm thử nhiều giai đoạn gồm {K} cửa sổ ({ndays} ngày), nhưng các cửa sổ đầu có ít dữ "
       "liệu huấn luyện và nằm sát giai đoạn chuyển chế độ; chưa kiểm tra trên trạm khác. Tham số LP mùa đông được chọn một lần "
       f"chứ không chọn lại cho từng cửa sổ, nên {K - NCL} cửa sổ đầu chỉ là kiểm thử hồi cứu (mục 5.11). Bootstrap khối vẫn coi "
       "các khối là độc lập.")
sa = pd.read_csv(C.DATA_PROC / "sessions.csv", parse_dates=["connect", "disconnect", "done_charging", "requested_departure"])
sa = sa.sort_values("connect").reset_index(drop=True)
ins = (sa.connect >= T.utc(C.SIM_START)) & (sa.connect < T.utc(C.SIM_END))
no_hist = 100 * (SM.session_features(sa).loc[ins, "u_n"] == 0).mean()   # lúc cắm xe chưa có phiên nào đã kết thúc
set_if("Mô hình nhu cầu từng xe cần userID",
       f"Mô hình nhu cầu từng xe cần userID; phiên không có lịch sử người dùng lúc cắm xe (ẩn danh hoặc người dùng mới: "
       f"{vn(no_hist)}% phiên trong khoảng mô phỏng, riêng ẩn danh {vn(100 * sa.loc[ins, 'user_id'].isna().mean())}%) chỉ dựa vào "
       f"giờ đến và khai báo. Kể cả khi chọn phân vị trên {C.BACKTEST_VAL_DAYS // 7} tuần, lợi ích ở một cửa sổ đơn lẻ vẫn thay đổi nhiều theo "
       "phân vị chọn được (mục 5.11). Ngay cả với dự báo này, LP vẫn sạc thiếu nhiều hơn LLF khi không biết đúng nhu cầu.")
set_if("chọn tham số khoảng đệm theo mức đông",
       "**Lập lịch:** chọn tham số khoảng đệm theo mức đông của trạm chứ không chỉ theo mùa giá (hè 2018 đông gấp đôi hè 2019 "
       "nên mức phạt chọn được vẫn cao); mở rộng Hybrid LP + LLF (mục 5.13) bằng cơ chế an "
       "toàn kiểu LLF (buộc sạc ngay xe có độ trễ cho phép nhỏ, kể cả khi phải vượt đỉnh tháng đã đạt) để giảm năng lượng thiếu khi thông tin không chắc chắn (mục 5.12: khi trạm dư công suất, LP vẫn để một phần xe không sạc đủ còn LLF thì không); LP nhiều kịch "
       "bản dùng cả phân phối dự báo thay vì một phân vị; LP có tầm nhìn tới cuối tháng cho phí công suất đỉnh (mục tiêu đỉnh "
       "bằng α × tải dự báo lớn nhất trong tầm nhìn 24 giờ chưa giảm được phí đỉnh, mục 5.11; khi không bị giới hạn, LP tự để "
       "đỉnh cao hơn mức cần, mục 5.12); đặt mức phạt kWh thiếu theo giá trị thật của việc sạc thiếu với người dùng, vì mục tiêu đỉnh và việc tắt phí "
       "đỉnh mùa hè đều là đánh đổi theo mức phạt này (mục 5.12).")
set_if("python download_caltech.py ",
       f"python download_caltech.py --start {pd.Timestamp(C.DATA_START):%Y-%m-%d} --end "
       f"{pd.Timestamp(C.DATA_END) - pd.Timedelta(days=1):%Y-%m-%d}   # tải dữ liệu (cần mạng)")
set_if("python run_05_backtest.py", "python run_05_backtest.py               # kiểm thử nhiều giai đoạn (~75 phút)")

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
