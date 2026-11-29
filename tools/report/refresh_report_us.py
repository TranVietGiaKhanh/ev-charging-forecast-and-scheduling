"""Làm mới báo cáo cho biểu giá khớp dữ liệu (SCE TOU-EV-4, USD, có phí công suất đỉnh) - thay refresh_report.py.
Chạy được nhiều lần. Chạy:  python refresh_report_us.py <thư mục dự án> <thư mục unpacked>   (rồi refresh_backtest.py)"""
import sys, struct, shutil, json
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

def vn(x, d=0):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
usd = lambda x, d=4: "$" + vn(x, d)                          # $0,0712
money = lambda x: "$" + vn(x, 0)                              # $1.234
TF = C.TARIFFS[C.TARIFF]
new = pd.read_csv(R / "schedule_summary.csv").set_index(["info", "p_max_kW", "policy"])
bt = pd.read_csv(R / "stats_bootstrap.csv")
sm = pd.read_csv(R / "session_model_metrics.csv")
ch = json.loads((R / "session_model_choice.json").read_text(encoding="utf-8"))
ses = pd.read_csv(C.DATA_PROC / "sessions.csv", parse_dates=["connect", "disconnect"])
NF = "LP-rolling-nofc"                                         # cùng LP nhưng không dùng dự báo
g = lambda i, p, pol, c: float(new.loc[(i, float(p), pol), c])
def B(comp, cfg, metric=None):
    r = bt[(bt.comparison == comp) & (bt.config == cfg)]
    if metric:
        r = r[r.metric == metric]
    assert len(r) == 1, (comp, cfg, metric); return r.iloc[0]
def rng(ps):
    ps = list(ps)
    return "–".join(str(p) for p in (ps[0], ps[-1])) if len(ps) > 1 else str(ps[0])
def rpct(a, b):
    return vn(a) if round(a) == round(b) else f"{vn(min(a, b))}–{vn(max(a, b))}"
cells = lambda r: [ptext(c) for c in re.findall(r'<w:tc>.*?</w:tc>', r, re.S)]
PL = [int(p) for p in C.P_MAX_LIST]
def has(s): return any(s in ptext(e) for e in els if 'w:val="TOC' not in e)
def find_any(keys, start=0, kind="p"):
    for k in keys:
        try:
            return find(els, k, start, kind)
        except KeyError:
            pass
    raise KeyError(keys)
def set_par(keys, s, start=0):
    i = find_any([keys] if isinstance(keys, str) else keys, start); els[i] = para(els[i], s); return i
def drop(keys):
    for k in keys:
        if has(k):
            del els[find(els, k)]
def drop_rows(i, labels):
    """Xóa các dòng có ô đầu thuộc labels khỏi bảng els[i], tô lại màu xen kẽ."""
    rs = rows_of(els[i])
    keep = [rs[0]] + [shade(r, j % 2 == 1) for j, r in enumerate(r for r in rs[1:] if cells(r)[0] not in labels)]
    els[i] = els[i][:els[i].index(rs[0])] + "".join(keep) + els[i][els[i].rindex(rs[-1]) + len(rs[-1]):]
def refill(i, data):
    """Dựng lại bảng els[i] với dòng tiêu đề cũ và dữ liệu mới (số dòng tùy ý)."""
    els[i] = table(els[i], cells(rows_of(els[i])[0]), data)
def retable(cap_key, header, rows):
    """Dựng lại bảng ngay sau chú thích cap_key (giữ định dạng của bảng cũ)."""
    i = find(els, cap_key) + 1
    assert els[i].startswith("<w:tbl"), cap_key
    els[i] = table(els[i], header, rows)

# ------------------------------------------------------------------ số liệu
sav = g("oracle", 40, "LP-rolling", "cost_saving_vs_uncontrolled_%")
bs = B("LP-rolling so với FCFS-Uncontrolled", f"{C.TARIFF}, oracle, 40 kW")
peakU = g("oracle", 40, "FCFS-Uncontrolled", "peak_load_kW")
eq = [p for p in PL if abs(g("oracle", p, "LP-rolling", "unmet_energy_kWh") - g("oracle", p, "Offline-optimal", "unmet_energy_kWh")) < 0.05
      and abs(g("oracle", p, "LP-rolling", "cost_per_kWh_USD") - g("oracle", p, "Offline-optimal", "cost_per_kWh_USD")) < 5e-5]
maxgap = max(g("oracle", p, "LP-rolling", "unmet_energy_kWh") - g("oracle", p, "Offline-optimal", "unmet_energy_kWh") for p in PL)
dl_served, llf_served = g("declared", 40, "LP-rolling", "pct_energy_served"), g("declared", 40, "LLF", "pct_energy_served")
dl_cheapest = g("declared", 40, "LP-rolling", "cost_per_kWh_USD") <= min(
    g("declared", 40, p, "cost_per_kWh_USD") for p in ("FCFS-Uncontrolled", "FCFS-Capped", "EDF", "LLF"))
u_dl, u_pr = g("declared", 40, "LP-rolling", "unmet_energy_kWh"), g("predicted", 40, "LP-rolling", "unmet_energy_kWh")
c_dl, c_pr = g("declared", 40, "LP-rolling", "cost_per_kWh_USD"), g("predicted", 40, "LP-rolling", "cost_per_kWh_USD")
s_dl, s_pr = g("declared", 40, "LP-rolling", "cost_saving_vs_uncontrolled_%"), g("predicted", 40, "LP-rolling", "cost_saving_vs_uncontrolled_%")
llf_pr = g("predicted", 40, "LLF", "unmet_energy_kWh")
red = B("predicted so với declared (LP-rolling)", f"{C.TARIFF}, 40 kW")
pred_better_all = all(g("predicted", p, "LP-rolling", "unmet_energy_kWh") < g("declared", p, "LP-rolling", "unmet_energy_kWh") for p in PL)
pred_cheaper_all = all(g("predicted", p, "LP-rolling", "cost_per_kWh_USD") < g("declared", p, "LP-rolling", "cost_per_kWh_USD") for p in PL)
pred_sig_all = all(B("predicted so với declared (LP-rolling)", f"{C.TARIFF}, {p} kW").significant_95 == "có" for p in PL)
# giá trị của dự báo trong LP: LP-rolling so với cùng LP không dùng dự báo (40 kW)
fval = {i_: (B("LP-rolling so với LP-rolling-nofc", f"{C.TARIFF}, {i_}, 40 kW", "kWh thiếu giảm được"),
           B("LP-rolling so với LP-rolling-nofc", f"{C.TARIFF}, {i_}, 40 kW", "% tiết kiệm chi phí")) for i_ in C.INFO_SCENARIOS}
def fv_one(i_):
    u, c = fval[i_]
    return (f"{i_}: " + ("kWh thiếu không đổi" if abs(u.estimate) < 0.05 else
                         f"kWh thiếu {'giảm' if u.estimate >= 0 else 'tăng'} {vn(abs(u.estimate), 1)} kWh"
                         f"{'' if u.significant_95 == 'có' else ' (không có ý nghĩa)'}") + f", chi phí {'giảm' if c.estimate >= 0 else 'tăng'} "
            f"{vn(abs(c.estimate), 2)}%{'' if c.significant_95 == 'có' else ' (không có ý nghĩa)'}")
fv_txt = "; ".join(fv_one(i_) for i_ in C.INFO_SCENARIOS)
low = [g(i_, p, pol, "unmet_energy_kWh") for i_ in ("oracle", "declared", "predicted") for p in (20, 25)
       for pol in ("FCFS-Capped", "EDF", "LLF", "LP-rolling")]
m_decl, m_med, m_q = sm.iloc[1], sm.iloc[2], sm.iloc[3]
qk, qd = vn(ch["q_kwh"], 2), vn(ch["q_dur"], 2)
# phí công suất đỉnh ở 40 kW, kịch bản oracle
dem = {pol: (g("oracle", 40, pol, "energy_cost_USD"), g("oracle", 40, pol, "demand_cost_USD"), g("oracle", 40, pol, "total_cost_USD"))
       for pol in ("FCFS-Uncontrolled", "FCFS-Capped", "LLF", "LP-basic", "LP-rolling", "Offline-optimal")}
eU, dU, tU = dem["FCFS-Uncontrolled"]
eL, dL, tL = dem["LP-rolling"]
dshare = 100 * dU / tU
dcut = 100 * (dU - dL) / dU
ecut = 100 * (eU - eL) / eU
dem_txt = (f"ở 40 kW, phí đỉnh trong hàm mục tiêu không cắt thêm được gì (LP-rolling cũng cắt {vn(dcut)}%) vì giới hạn đã chặn "
           "đỉnh; tác dụng của nó chỉ thấy khi giới hạn lỏng (mục 5.12)" if abs(dcut - 100 * (dU - dem["FCFS-Capped"][1]) / dU) < 0.5
           else f"LP-rolling, có phí đỉnh trong hàm mục tiêu, cắt {vn(dcut)}%")
win = next(s for s in TF["seasons"] if pd.Timestamp(C.SIM_START).month in s["months"])
wpr = dict(zip(win["weekday_start_h"], win["weekday_price"]))
past = ses[ses.disconnect < T.utc(C.SIM_START)]
hi = [35, 40]
gap_hi = {p: g("oracle", p, "LP-rolling", "unmet_energy_kWh") - g("oracle", p, "Offline-optimal", "unmet_energy_kWh") for p in hi}
llf_hi = {p: g("oracle", p, "LLF", "unmet_energy_kWh") for p in hi}
opt_hi = all(v < 0.05 for v in gap_hi.values())
hi_txt = ("LP-rolling đã trùng tối ưu nên dự báo không còn gì để cải thiện" if opt_hi else
          "LP-rolling vẫn thiếu " + " và ".join(f"{vn(gap_hi[p], 1)} kWh ({p} kW)" for p in hi) + " so với tối ưu biết trước")
fallbacks = int(pd.read_csv(R / "schedule_summary.csv")["solver_fallbacks"].sum())
K = len(C.BACKTEST_WINDOWS)
sb = pd.read_csv(R / "stats_backtest.csv")
def SB(comp, cfg_part, metric=None):
    r = sb[(sb.comparison == comp) & sb.config.str.contains(cfg_part, regex=False)]
    if metric:
        r = r[r.metric == metric]
    assert len(r) == 1, (comp, cfg_part, metric); return r.iloc[0]
eC, dC, tC = dem["FCFS-Capped"]
ccut = 100 * (dU - dC) / dU                                   # phần phí đỉnh cắt được chỉ nhờ giới hạn P_max
de = 100 * (eL - eU) / eU                                     # thay đổi tiền điện năng của LP so với không điều khiển (+ = đắt hơn)
e_txt = (f"đổi lại tiền điện năng tăng {vn(de, 1)}%" if de > 0.05 else
         f"đồng thời giảm {vn(-de, 1)}% tiền điện năng" if de < -0.05 else "tiền điện năng gần như không đổi")
e2_txt = ("So với sạc không điều khiển, tiền điện năng của LP-rolling " +
          (f"tăng {vn(de, 1)}%" if de > 0.05 else f"giảm {vn(-de, 1)}%" if de < -0.05 else "gần như không đổi"))
# phần tiết kiệm ở 40 kW chủ yếu do giới hạn công suất: so với FCFS-Capped; phần của riêng LP: khi giới hạn lỏng (run_06)
sav_cap, un_cap = g("oracle", 40, "FCFS-Capped", "cost_saving_vs_uncontrolled_%"), g("oracle", 40, "FCFS-Capped", "unmet_energy_kWh")
un_lp = g("oracle", 40, "LP-rolling", "unmet_energy_kWh")
sw = pd.read_csv(R / "pmax_sweep.csv")
sw_hi = sw[(sw["info"] == "oracle") & (sw.p_max_kW == sw.p_max_kW.max())].set_index("policy")
sav_lp_hi = float(sw_hi.loc["LP-rolling", "cost_saving_vs_uncontrolled_%"])
full_lp_hi = float(sw_hi.loc["LP-rolling", "pct_sessions_fully_charged"])
wd = pd.read_csv(R / "pmax_sweep_windows.csv")
SUMMER = next(s["months"] for s in TF["seasons"] if 7 in s["months"])
wd["summer"] = wd.window.map({a: any(m in SUMMER for m in pd.date_range(a, pd.Timestamp(b) - pd.Timedelta(days=1)).month)
                              for a, b in C.BACKTEST_WINDOWS})
wsv = wd[(wd["info"] == "oracle") & (wd.policy == "LP-rolling") & (wd.p_max_kW == wd.p_max_kW.max())]
wrng = lambda s: f"{vn(s.min(), 1)}–{vn(s.max(), 1)}"
cap_txt = (f" Ở 40 kW, chỉ riêng việc giới hạn công suất (FCFS-Capped) đã tiết kiệm {vn(sav_cap, 1)}% nhưng sạc thiếu "
           f"{vn(un_cap)} kWh; đóng góp riêng của LP là "
           + ("không sạc thiếu kWh nào" if un_lp < 0.05 else f"chỉ sạc thiếu {vn(un_lp, 1)} kWh") + ", và khi giới hạn lỏng "
           f"({vn(sw.p_max_kW.max())} kW) LP vẫn tiết kiệm {vn(sav_lp_hi, 1)}% với {vn(full_lp_hi)}% xe sạc đủ; trên "
           f"{wd.window.nunique()} cửa sổ, mức này là {wrng(wsv[~wsv.summer]['cost_saving_vs_uncontrolled_%'])}% ngoài mùa hè nhưng "
           f"chỉ {wrng(wsv[wsv.summer]['cost_saving_vs_uncontrolled_%'])}% ở mùa hè, vì tham số mùa hè tắt phí đỉnh trong hàm mục "
           "tiêu (mục 5.12).")
sav_off, peakO = g("oracle", 40, "Offline-optimal", "cost_saving_vs_uncontrolled_%"), g("oracle", 40, "Offline-optimal", "peak_load_kW")
off_txt = (f" Tối ưu biết trước tiết kiệm {vn(sav_off, 1)}% vì biết trước cả tháng nên giữ đỉnh tháng ở {vn(peakO, 1)} kW thay vì "
           "chạm 40 kW." if sav_off - sav > 1 and peakO < 39.5 else "")
red_pool = SB("predicted so với declared (LP-rolling)", "predicted/declared, 40")
red_txt = (f". KTC 95% của mức giảm: {vn(red.CI95_low)} – {vn(red.CI95_high)}%." if red.significant_95 == "có" else
           f"; ở khoảng kiểm thử chính mức giảm này chưa có ý nghĩa thống kê (KTC {vn(red.CI95_low)} – {vn(red.CI95_high)}%), "
           + (f"nhưng có ý nghĩa khi gộp {K} cửa sổ: {vn(red_pool.estimate, 1)}% (KTC {vn(red_pool.CI95_low, 1)} – "
              f"{vn(red_pool.CI95_high, 1)}%, {red_pool.windows_positive} cửa sổ cùng chiều, mục 5.11)." if red_pool.significant_95 == "có"
              else f"kể cả khi gộp {K} cửa sổ (mục 5.11)."))
pred_sig = [p for p in PL if B("predicted so với declared (LP-rolling)", f"{C.TARIFF}, {p} kW").significant_95 == "có"]
pred_sig_txt = ("ở mọi mức P_max" if len(pred_sig) == len(PL) else f"có ý nghĩa ở {rng(pred_sig)} kW" if pred_sig else
                "không có ý nghĩa ở mức P_max nào")
lb = {i_: (B("LP-rolling so với LP-basic", f"{C.TARIFF}, {i_}, 40 kW", "% tiết kiệm chi phí"),
           B("LP-rolling so với LP-basic", f"{C.TARIFF}, {i_}, 40 kW", "kWh thiếu giảm được")) for i_ in C.INFO_SCENARIOS}
nsig_ = lambda r: "" if r.significant_95 == "có" else ", không có ý nghĩa"
lb_txt = ("So với LP-basic, LP cải tiến giảm kWh thiếu ở 40 kW (" +
          "; ".join(f"{i_}: {vn(u.estimate, 1)} kWh{nsig_(u)}" for i_, (c, u) in lb.items()) + "); về chi phí, LP cải tiến " +
          "; ".join(f"{'rẻ hơn' if c.estimate > 0 else 'đắt hơn'} {vn(abs(c.estimate), 2)}% ở {i_}{nsig_(c)}" for i_, (c, u) in lb.items()) + ".")
gap40_basic = g("oracle", 40, "LP-basic", "unmet_energy_kWh") - g("oracle", 40, "Offline-optimal", "unmet_energy_kWh")
print(f"eq={eq} sav={sav:.2f} red={red.estimate:.1f} demand share={dshare:.1f}% "
      f"demand cut={dcut:.1f}% energy cut={ecut:.1f}% fallbacks={fallbacks}")

# ------------------------------------------------------------------ tóm tắt và mục tiêu
set_par("Lập lịch: khi biết đúng nhu cầu",
        "Lập lịch: khi biết đúng nhu cầu, LP-rolling "
        + (f"**đạt đúng nghiệm tối ưu biết trước** ở P_max = {rng(eq)} kW" if eq else
           f"**gần nghiệm tối ưu biết trước về năng lượng** (thiếu thêm tối đa {vn(maxgap, 1)} kWh trong 40 ngày)") +
        f" và tiết kiệm {vn(sav, 1)}% chi phí điện (gồm phí công suất đỉnh) so với sạc không điều khiển, đồng thời giữ đỉnh tải "
        f"≤ 40 kW (so với {vn(peakU, 1)} kW). KTC 95% của mức tiết kiệm: {vn(bs.CI95_low, 1)} – {vn(bs.CI95_high, 1)}%." + cap_txt
        + off_txt)
drop(["Khi chỉ có thông tin khai báo (sai lệch lớn)"])     # tóm tắt gọn: ý này nằm trong ý Hybrid và mục 5.12
set_par(["Dự báo nhu cầu từng xe (mới)", "Dự báo nhu cầu từng xe: sai số"],
        f"Dự báo nhu cầu từng xe: sai số kWh giảm từ {vn(m_decl.MAE_kWh, 2)} (khai báo) xuống {vn(m_med.MAE_kWh, 2)} kWh; "
        f"nhờ đó LP-rolling ở 40 kW sạc thiếu {vn(u_pr, 1)} kWh thay vì {vn(u_dl, 1)} kWh (giảm {vn(red.estimate)}%)"
        + (f" và rẻ hơn ({usd(c_pr)} so với {usd(c_dl)}/kWh)" if c_pr < c_dl else "")
        + red_txt)
drop(["Chỉ riêng giới hạn trạm ở 40 kW đã cắt"])            # tóm tắt gọn: ý này nằm trong ý “Lập lịch” (mục 5.7 giữ chi tiết)
set_par(["Dự báo số xe đến chỉ có ích", "Dự báo số xe đến và tải trạm giúp LP"],
        f"Dự báo số xe đến và tải trạm giúp LP ít: so với cùng LP không dùng dự báo, ở 40 kW {fv_txt} (mục 5.9).")
set_par("Mô phỏng và so sánh các chiến lược lập lịch sạc dưới giới hạn",
        "Mô phỏng và so sánh các chiến lược lập lịch sạc dưới giới hạn công suất trạm và biểu giá điện của nơi lấy dữ liệu "
        "(SCE TOU-EV-4: giá theo giờ và phí công suất đỉnh).")
set_par("Đánh giá ảnh hưởng của chất lượng thông tin",
        "Đánh giá ảnh hưởng của chất lượng thông tin (khai báo của người dùng) và của phí công suất đỉnh lên lợi ích lập lịch.")

# ------------------------------------------------------------------ 5.3 biểu giá
set_par("Bảng 8.", f"Bảng 8. Biểu giá {TF['name']} (Southern California Edison) cho hệ thống sạc xe điện đo đếm riêng, "
                   "theo giờ địa phương California")
seas = {s["months"][0]: s for s in TF["seasons"]}
su, wi = seas[6], seas[10]
pz = lambda s, h: dict(zip(s["weekday_start_h"], s["weekday_price"]))[h]
retable("Bảng 8.", ["Khung giờ", "Giờ áp dụng", "Mùa hè (01/06–30/09)", "Mùa đông (01/10–31/05)"], [
    ["Cao điểm", "12:00–18:00, thứ 2–6", usd(pz(su, 12), 5) + "/kWh", usd(pz(wi, 12), 4) + "/kWh"],
    ["Bình thường", "8:00–12:00 và 18:00–23:00, thứ 2–6", usd(pz(su, 8), 4) + "/kWh", usd(pz(wi, 8), 5) + "/kWh"],
    ["Thấp điểm", "0:00–8:00 và 23:00–24:00, thứ 2–6", usd(pz(su, 0), 5) + "/kWh", usd(pz(wi, 0), 5) + "/kWh"],
    ["Cuối tuần", "cả ngày, thứ 7 và Chủ nhật", usd(su["weekend_price"], 5) + "/kWh", usd(wi["weekend_price"], 5) + "/kWh"],
    ["Phí công suất đỉnh", "đỉnh 15 phút trong tháng", f"${vn(TF['demand_charge'], 2)}/kW/tháng", f"${vn(TF['demand_charge'], 2)}/kW/tháng"]])
set_par("Nguồn và cách áp dụng",
        "**Nguồn và cách áp dụng.** Đây là biểu giá nhóm tác giả ACN dùng với chính dữ liệu Caltech: Lee và cộng sự, “Adaptive "
        "Charging Networks: A Framework for Smart Electric Vehicle Charging”, IEEE Transactions on Smart Grid, 2021, mục VI-D, "
        "Bảng III (arxiv.org/abs/2012.02636); và file sce_tou_ev_4_march_2019.json trong thư viện mô phỏng acnportal của nhóm "
        "(github.com/zach401/acnportal), hiệu lực 01/03/2019, dẫn tới biểu giá gốc của SCE. Caltech nằm ở Pasadena và thực tế mua "
        "điện của Pasadena Water and Power, nhưng không tìm được biểu giá 2018–2019 của hãng này, nên đề tài dùng biểu giá của tác "
        f"giả bộ dữ liệu. Khoảng kiểm thử chính thuộc mùa đông, khi giá cao điểm chỉ "
        f"{usd(wpr[12])}/kWh so với {usd(wpr[0])}/kWh ban đêm. Phí công suất đỉnh tính trên công suất 15 phút lớn nhất của từng "
        "tháng, chia đều cho số ngày của tháng (tháng không trọn trong khoảng mô phỏng chỉ tính phần ngày có mặt) rồi cộng vào chi "
        "phí của mọi chiến lược. Đây là mô hình chi phí xấp xỉ: khi khoảng mô phỏng chỉ phủ một phần tháng, đỉnh ghi nhận trong phần "
        "đó có thể thấp hơn đỉnh thật của cả tháng, nên phí đỉnh không bằng hóa đơn thật; mọi chiến lược được tính cùng một cách nên "
        "so sánh giữa chúng vẫn công bằng. LP-rolling đưa phí này vào hàm mục tiêu (mục 5.4). Giá chưa gồm thuế và các "
        "khoản phí khác; biểu giá không có quy tắc riêng cho ngày lễ.")

# ------------------------------------------------------------------ 5.4
i = find(els, "mốc so sánh", kind="t")
drop_rows(i, {"LP+reserve(γ)", "LP+forecast(RF)", "LP+forecast(perfect)"})
for pol in (NF, "LP-hybrid"):
    if not any(cells(r)[0] == pol for r in rows_of(els[i])):
        els[i] = insert_rows(els[i], "Offline-optimal", [[pol, ""]])
for r in rows_of(els[i]):
    if cells(r)[0] == "LP-rolling":
        els[i] = els[i].replace(r, set_row(r, ["LP-rolling", "mỗi 15 phút giải lại LP với tầm nhìn tối đa 24 giờ, chỉ áp dụng nghiệm "
                                               "của bước hiện tại; hàm mục tiêu gồm cả phí công suất đỉnh và khoảng đệm trước giờ "
                                               "rời; dùng dự báo Random Forest để bật khoảng đệm và đặt mục tiêu đỉnh "
                                               "(dưới đây)"]), 1)
    if cells(r)[0] == "LP-basic":
        els[i] = els[i].replace(r, set_row(r, ["LP-basic", "LP chỉ tối thiểu tiền điện năng: không phí đỉnh, không khoảng đệm "
                                               "(mốc để đo tác dụng của hai thành phần này)"]), 1)
for r in rows_of(els[i]):
    if cells(r)[0] == NF:
        els[i] = els[i].replace(r, set_row(r, [NF, "đúng LP-rolling nhưng không dùng dự báo (khoảng đệm luôn bật, không mục tiêu "
                                               "đỉnh): chênh lệch với LP-rolling là giá trị của dự báo (mục 5.9)"]), 1)
    if cells(r)[0] == "LP-hybrid":
        els[i] = els[i].replace(r, set_row(r, ["LP-hybrid", "LP-rolling, rồi dùng công suất dư dưới đỉnh tháng đã đạt để sạc tiếp các "
                                               "xe còn nhận điện, ưu tiên như LLF (mục 5.13)"]), 1)
set_par("min   Σ_i Σ_t", "min   Σ_i Σ_t (giá_t + ε·(t − k) + π·1[t ≥ d̂_i − B_i]) · p(i,t) · Δt  +  Σ_m λ_m · z_m  +  M · Σ_i s(i)")
set_par("s.t.  Σ_i p(i,t)", "s.t.  Σ_i p(i,t) ≤ P_max,   Σ_i p(i,t) − z_m ≤ max(Z_m, α·L̂_max)   (mọi bước t thuộc tháng m)")
set_par("với Δt = 0,25 giờ",
        "với Δt = 0,25 giờ, M = 10 $/kWh (phạt năng lượng thiếu, gấp khoảng 37 lần giá cao nhất), ε = 0,00001 $/kWh mỗi bước chỉ "
        "để phá hòa (ưu tiên sạc sớm khi cùng giá). Giải bằng HiGHS (scipy.optimize.linprog)"
        + ("; nếu solver lỗi thì dùng EDF cho bước đó (không xảy ra lần nào)." if fallbacks == 0 else
           f"; nếu solver lỗi thì dùng EDF cho bước đó ({fallbacks} lần).") +
        " Phí công suất đỉnh: Z_m là đỉnh 15 phút đã xảy ra trong tháng m, z_m ≥ 0 là phần vượt lên trên đỉnh đó, "
        f"λ_m = ${vn(TF['demand_charge'], 2)}/kW chia cho số ngày còn lại của tháng (cách của Lee và cộng sự 2021): đầu tháng "
        "LP coi việc nâng đỉnh là rẻ vì chi phí được chia cho nhiều ngày còn lại, cuối tháng thì rất đắt. Khoảng đệm: với xe thật "
        f"có giờ rời dự kiến d̂_i trong tầm nhìn, mỗi kWh sạc trong B = {vn(C.LP_SAFETY_H, 1)} giờ cuối bị phạt thêm "
        f"π $/kWh, nên LP chỉ dồn việc sạc vào sát giờ rời khi thật sự rẻ hơn nhiều. B = {vn(C.LP_SAFETY_H, 1)} giờ và π = "
        f"{vn(C.LP_LATE_PENALTY['Mùa đông'], 1)} $/kWh được chọn trên khoảng kiểm định 22/02–21/03/2019 (trước khoảng kiểm thử). "
        "Hai tham số theo mùa giá điện (π và việc có đưa phí đỉnh vào hàm mục tiêu hay không) được chọn lại cho mùa hè trên "
        f"06–09/2018: π = {vn(C.LP_LATE_PENALTY['Mùa hè'], 1)} $/kWh, phí đỉnh trong hàm mục tiêu "
        f"{'bật' if C.LP_DEMAND_BY_SEASON['Mùa hè'] else 'tắt'} (mục 5.11). LP-basic bỏ cả hai thành phần. "
        "**Dùng dự báo (Random Forest, ngoài mẫu).** Khoảng đệm của xe i là B_i = B·g_i + B_kb: phần chống dồn tải B chỉ bật "
        f"(g_i = 1) khi dự báo còn ít nhất {vn(C.LP_GATE_ARRIVALS, 1)} xe đến từ giờ sau đến giờ rời dự kiến của xe i, vì không có xe "
        "đến thì không có gì để chừa chỗ; phần cho độ bất định của giờ rời B_kb luôn bật và tùy kịch bản thông tin ("
        + ", ".join(f"{k}: {vn(v, 1)} giờ" for k, v in C.LP_SAFETY_UNC_H.items()) + "). Mục tiêu đỉnh: LP coi công suất dưới "
        f"max(Z_m, α·L̂_max) là đã trả, với L̂_max là tải dự báo lớn nhất trong tầm nhìn và α = {vn(C.LP_PEAK_ALPHA or 0, 1)}. Ba "
        "tham số được chọn trên 25/01–21/03/2019 với dự báo ngoài mẫu của kiểm thử nhiều giai đoạn (tools/tune_lp_forecast.py).")

i = find(els, "Đề tài xây dựng một quy trình hoàn chỉnh")
if "LP có chừa công suất dự phòng theo dự báo" in markup(els[i]):
    els[i] = rewrite(els[i], [("LP có chừa công suất dự phòng theo dự báo", "LP-rolling có và không dùng dự báo")])
if "Hybrid LP + LLF" not in markup(els[i]):
    els[i] = rewrite(els[i], [("LP-rolling có và không dùng dự báo", "LP-rolling có và không dùng dự báo, Hybrid LP + LLF")])
i = find(els, "Mục 5.5 cho thấy thông tin sai")
if "Vì vậy bản cập nhật bổ sung mô hình dự báo" in markup(els[i]):
    els[i] = rewrite(els[i], [("Vì vậy bản cập nhật bổ sung mô hình dự báo", "Vì vậy đề tài xây dựng mô hình dự báo")])
i = find(els, "Dự báo: thêm HistGradientBoosting")
if " để làm dự phòng" in markup(els[i]):
    els[i] = rewrite(els[i], [(" để làm dự phòng", "")])
set_par(["Kỹ thuật: cố định phiên bản thư viện", "Kỹ thuật: một script", "Đánh giá theo thời gian:"],
        "**Đánh giá theo thời gian:** chọn lại tham số LP cho từng cửa sổ trên khoảng kiểm định ngay trước nó (như đã làm với phân vị "
        "của mô hình từng xe), để cả 18 cửa sổ đều ngoài mẫu; mô phỏng theo tháng lịch đầy đủ để phí công suất đỉnh đúng như hóa đơn.")
i = find(els, "Khoảng mô phỏng: đúng khoảng kiểm thử")
if "Nhờ vậy dự báo LP-rolling dùng luôn là ngoài mẫu" in markup(els[i]):
    els[i] = rewrite(els[i], [("Nhờ vậy dự báo LP-rolling dùng luôn là ngoài mẫu", "Nhờ vậy, dự báo mà LP-rolling dùng luôn là ngoài mẫu")])
m = re.search(r" \(bản trước mô phỏng tháng 3/2019[^)]*\)", markup(els[i]))
if m:
    els[i] = rewrite(els[i], [(m.group(), "")])
drop(["Kết quả version 1 không so sánh trực tiếp được với bản trước"])
i = find(els, "kWh cần và thời gian đỗ do mô hình học máy dự báo ngay lúc xe cắm")
if "**predicted** (mới):" in markup(els[i]):
    els[i] = rewrite(els[i], [("**predicted** (mới):", "**predicted**:")])
i = find(els, "bước 15 phút đầu và cuối của mỗi phiên thường chỉ có xe một phần thời gian")
m = re.search(r" Bản trước làm tròn ra cả bước[^;]*; mọi kết quả trong báo cáo đã được tính lại sau khi sửa\.", markup(els[i]))
if m:
    els[i] = rewrite(els[i], [(m.group(), "")])

# ------------------------------------------------------------------ 5.5, 5.6
set_par("Bảng 10.", f"Bảng 10. So sánh chiến lược ở P_max = 40 kW ({TF['name']}; chi phí gồm phí công suất đỉnh)")
i = find(els, "oracle: % năng lượng", kind="t")
hdr = rows_of(els[i])[0]
els[i] = els[i].replace(hdr, set_row(hdr, ["Chiến lược", "oracle: $/kWh", "oracle: % năng lượng", "declared: $/kWh",
                                           "declared: % năng lượng", "Tiết kiệm (oracle)"]), 1)
drop_rows(i, {"LP+reserve(g=0.1)", "LP+reserve(g=0.2)", "LP+forecast(RF)", "LP+forecast(perfect)"})
for pol in (NF, "LP-hybrid"):
    if not any(cells(r)[0] == pol for r in rows_of(els[i])):
        els[i] = insert_rows(els[i], "Offline-optimal", [[pol] + [""] * 5])
rows = []
for r in rows_of(els[i])[1:]:
    lab = cells(r)[0]; pol = lab
    dec = ("declared", 40.0, pol) in new.index
    rows.append([lab, usd(g("oracle", 40, pol, "cost_per_kWh_USD")), vn(g("oracle", 40, pol, "pct_energy_served"), 2),
                 usd(g("declared", 40, pol, "cost_per_kWh_USD")) if dec else "–",
                 vn(g("declared", 40, pol, "pct_energy_served"), 2) if dec else "–",
                 vn(g("oracle", 40, pol, "cost_saving_vs_uncontrolled_%"), 2) + "%"])
els[i] = fill_rows(els[i], rows)
i = find(els, "Tối ưu: thiếu", kind="t")
hdr = rows_of(els[i])[0]
els[i] = els[i].replace(hdr, set_row(hdr, ["P_max (kW)", "LLF: $/kWh", "LLF: thiếu (kWh)", "LP: $/kWh", "LP: thiếu (kWh)",
                                           "Tối ưu: $/kWh", "Tối ưu: thiếu (kWh)"]), 1)
els[i] = fill_rows(els[i], [[vn(p)] + sum([[usd(g("oracle", p, pol, "cost_per_kWh_USD")), vn(g("oracle", p, pol, "unmet_energy_kWh"), 1)]
                                         for pol in ("LLF", "LP-rolling", "Offline-optimal")], []) for p in PL])

# ------------------------------------------------------------------ 5.7: phí công suất đỉnh (thay phần so sánh khung giờ)
set_par("Bảng 12.", "Bảng 12. Tiền điện năng và phí công suất đỉnh ở P_max = 40 kW (kịch bản biết đúng, 40 ngày)")
retable("Bảng 12.", ["Chiến lược", "Tiền điện năng", "Phí công suất đỉnh", "Tổng", "Tiết kiệm so với không điều khiển"],
        [[pol, money(e), money(d), money(t), vn(100 * (1 - t / tU), 2) + "%"] for pol, (e, d, t) in dem.items()])
txt57 = (f"Phí công suất đỉnh chiếm {vn(dshare)}% hóa đơn khi sạc không điều khiển, vì đỉnh tải lên tới {vn(peakU, 1)} kW. Mọi "
         f"chiến lược có giới hạn 40 kW cắt phí này ít nhất {vn(ccut)}%; đây là phần tiết kiệm lớn nhất và không cần biết giá theo "
         f"giờ. {dem_txt[0].upper() + dem_txt[1:]}"
         + ("" if "không cắt thêm" in dem_txt else f" (LP-basic: {vn(100 * (dU - dem['LP-basic'][1]) / dU)}%)") + ". "
         f"{e2_txt}. Mùa đông chênh lệch giá theo giờ thấp ({usd(wpr[12])} so với {usd(wpr[8])}/kWh) "
         f"nên dời tải khỏi 12–18 giờ gần như không có lợi; mùa hè, khi giá cao điểm {usd(pz(su, 12))}/kWh gấp gần 3 lần giờ "
         "bình thường, được xét ở mục 5.11. Vì phí đỉnh tỷ lệ với P_max, giới hạn thấp hơn "
         f"làm chi phí mỗi kWh giảm (LP: {usd(g('oracle', 20, 'LP-rolling', 'cost_per_kWh_USD'))} ở 20 kW so với "
         f"{usd(g('oracle', 40, 'LP-rolling', 'cost_per_kWh_USD'))} ở 40 kW, Bảng 11) nhưng xe bị sạc thiếu nhiều hơn "
         f"({vn(g('oracle', 20, 'LP-rolling', 'unmet_energy_kWh'))} so với {vn(g('oracle', 40, 'LP-rolling', 'unmet_energy_kWh'), 1)} kWh): "
         "chọn P_max là đánh đổi giữa hóa đơn và việc sạc đủ cho xe.")
if has("Phí công suất đỉnh chiếm") and has("vì đỉnh tải lên tới"):
    set_par("vì đỉnh tải lên tới", txt57)
else:
    i = find(els, "Bảng 12.") + 1
    j = i + 1 if not ptext(els[i + 1]).strip() else i
    els[j + 1:j + 1] = [para(els[find(els, "Mục 5.5 cho thấy")], txt57)]

# ------------------------------------------------------------------ 5.8
labels_sm = ["Trung vị quá khứ", "Khai báo (thiếu thì dùng trung vị)", "Mô hình học máy (trung vị)",
             f"Mô hình học máy (q = {qk} / {qd}), dùng cho lập lịch"]
i = find(els, "Sai số kWh (MAE)", kind="t")
els[i] = fill_rows(els[i], [[lab, vn(r.MAE_kWh, 2), vn(r.MAE_duration_h, 2), vn(r.pct_leave_before_estimate, 1) + "%",
                             vn(r.pct_need_more_than_estimate, 1) + "%"] for lab, (_, r) in zip(labels_sm, sm.iterrows())])
set_par("Chọn phân vị:",
        "**Chọn phân vị:** xe rời sớm mà chưa đủ điện bị phạt rất nặng, nên dự báo kWh hơi cao và giờ rời hơi sớm giúp LP thận "
        "trọng. Phân vị được chọn bằng chính mô phỏng LP (P_max 30 và 40 kW) trên "
        f"{(pd.Timestamp(C.SIM_START) - pd.Timestamp(C.SESSION_VAL_START)).days // 7} tuần cuối của giai đoạn huấn luyện "
        f"({pd.Timestamp(C.SESSION_VAL_START):%d/%m} – {pd.Timestamp(C.SIM_START) - pd.Timedelta(days=1):%d/%m/%Y}), không nhìn tập "
        f"kiểm thử: q = {qk} cho kWh và q = {qd} cho thời gian đỗ"
        + (", đều nằm bên trong lưới thử." if ch["q_kwh"] not in (min(C.SESSION_Q_KWH), max(C.SESSION_Q_KWH))
           and ch["q_dur"] not in (min(C.SESSION_Q_DUR), max(C.SESSION_Q_DUR)) else " (nằm ở biên lưới thử)."))
set_par("So với dùng khai báo, mô hình (trung vị)",
        f"So với dùng khai báo, mô hình (trung vị) giảm sai số kWh từ {vn(m_decl.MAE_kWh, 2)} xuống {vn(m_med.MAE_kWh, 2)} kWh và "
        f"sai số thời gian đỗ từ {vn(m_decl.MAE_duration_h, 2)} xuống {vn(m_med.MAE_duration_h, 2)} giờ. Bản dùng cho lập lịch có "
        f"sai số lớn hơn bản trung vị vì cố ý lệch về phía an toàn, nhưng chỉ {vn(m_q.pct_leave_before_estimate, 1)}% xe rời sớm hơn "
        f"ước lượng, so với {vn(m_decl.pct_leave_before_estimate, 1)}% khi dùng khai báo.")
set_par("Bảng 14.", f"Bảng 14. Kịch bản declared và predicted theo P_max ({TF['name']}; “thiếu” = kWh không đáp ứng)")
i = find(els, "LP declared:", kind="t")
hdr = rows_of(els[i])[0]
els[i] = els[i].replace(hdr, set_row(hdr, ["P_max (kW)", "LP declared: $/kWh", "LP declared: thiếu", "LP predicted: $/kWh",
                                           "LP predicted: thiếu", "LLF declared: thiếu", "LLF predicted: thiếu"]), 1)
els[i] = fill_rows(els[i], [[vn(p), usd(g("declared", p, "LP-rolling", "cost_per_kWh_USD")), vn(g("declared", p, "LP-rolling", "unmet_energy_kWh"), 1),
                             usd(g("predicted", p, "LP-rolling", "cost_per_kWh_USD")), vn(g("predicted", p, "LP-rolling", "unmet_energy_kWh"), 1),
                             vn(g("declared", p, "LLF", "unmet_energy_kWh"), 1), vn(g("predicted", p, "LLF", "unmet_energy_kWh"), 1)]
                            for p in PL])
both = ("vừa sạc thiếu ít hơn vừa rẻ hơn" if pred_better_all and pred_cheaper_all else
        "sạc thiếu ít hơn" if pred_better_all else "thường sạc thiếu ít hơn")
set_par("Ở mọi mức P_max, kịch bản predicted",
        f"Ở mọi mức P_max, kịch bản predicted {both} kịch bản declared. Ở 40 kW, năng lượng thiếu của LP giảm "
        f"{vn(red.estimate)}% ({vn(u_dl, 1)} → {vn(u_pr, 1)} kWh) và mức tiết kiệm so với sạc không điều khiển "
        + (f"tăng từ {vn(s_dl, 2)}% lên {vn(s_pr, 2)}%" if s_pr > s_dl else
           f"giảm nhẹ từ {vn(s_dl, 2)}% xuống {vn(s_pr, 2)}% vì cấp được nhiều điện hơn") + ". Tuy vậy LLF vẫn sạc thiếu ít hơn LP "
        f"({vn(llf_pr, 1)} so với {vn(u_pr, 1)} kWh ở 40 kW), và vẫn còn cách xa kịch bản oracle (0 kWh): thông tin tốt hơn mới "
        f"thu hẹp được khoảng {vn(red.estimate)}% thiệt hại do thông tin sai.")

# ------------------------------------------------------------------ 5.9
set_par(["5.9. Đưa dự báo số xe đến vào LP", "5.9. Giá trị của dự báo"], "5.9. Giá trị của dự báo trong LP-rolling")
set_par(["LP+reserve (mục 5.4) dùng dự báo", "Để đo giá trị của dự báo"],
        "Để đo giá trị của dự báo, cùng một LP được chạy hai lần: LP-rolling dùng dự báo Random Forest ngoài mẫu để bật khoảng "
        "đệm chống dồn tải và đặt mục tiêu đỉnh tháng (mục 5.4), còn LP-rolling-nofc không dùng dự báo (khoảng đệm luôn bật, không "
        "mục tiêu đỉnh). Đề tài cũng đã thử hai cách khác: chừa công suất dự phòng ở các giờ dự báo đông xe (LP+reserve) "
        "và thêm “xe ảo” từ dự báo số xe đến vào LP (LP+forecast). Cả hai chỉ có tác dụng nhỏ, không ổn định, và xe ảo còn làm tăng "
        "đỉnh khi giới hạn công suất lỏng, nên đã được bỏ khỏi mô hình chính.")
drop(["Có hai phiên bản: dùng dự báo Random Forest ngoài mẫu", "Ở kịch bản declared và predicted, LP+forecast"])
set_par(["Bảng 15. Năng lượng thiếu", "Bảng 15. LP-rolling có và không"],
        "Bảng 15. LP-rolling có và không dùng dự báo theo P_max (không dự báo → có dự báo)")
retable("Bảng 15.", ["P_max (kW)"] + [f"{i_}: thiếu (kWh)" for i_ in C.INFO_SCENARIOS] + [f"{i_}: $/kWh" for i_ in C.INFO_SCENARIOS],
        [[vn(p)] + [f"{vn(g(i_, p, NF, 'unmet_energy_kWh'), 1)} → {vn(g(i_, p, 'LP-rolling', 'unmet_energy_kWh'), 1)}"
                    for i_ in C.INFO_SCENARIOS]
         + [f"{usd(g(i_, p, NF, 'cost_per_kWh_USD'))} → {usd(g(i_, p, 'LP-rolling', 'cost_per_kWh_USD'))}" for i_ in C.INFO_SCENARIOS]
         for p in PL])
set_par(["Với dự báo Random Forest, LP+forecast bù được", "Ở 40 kW, so với cùng LP không dùng dự báo"],
        f"Ở 40 kW, so với cùng LP không dùng dự báo: {fv_txt} (bootstrap khối, mục 5.10). Dự báo giúp LP sạc thiếu ít hơn khi thông "
        "tin về từng xe không chắc chắn, chủ yếu nhờ mục tiêu đỉnh cho LP một khoảng công suất được coi là đã trả nên sạc sớm hơn; "
        "cái giá là phí đỉnh, rõ nhất khi biết đúng nhu cầu và khi giới hạn công suất lỏng (mục 5.11–5.12). Mục 5.12 cho thấy điểm nghẽn "
        "nằm ở ước lượng nhu cầu của từng xe (LP tin xe cần nhiều điện hơn và rời sớm hơn thực tế), không phải ở số xe đến của cả trạm.")

# ------------------------------------------------------------------ 5.10
set_par("Bảng 17.", f"Bảng 17. Bootstrap khối {C.BOOT_BLOCK_DAYS} ngày cho các kết luận lập lịch (40 ngày, 10.000 lần)")
label = {"LP-rolling so với FCFS-Uncontrolled": "LP so với không điều khiển: tiết kiệm",
         "predicted so với declared (LP-rolling)": "Dự báo từng xe so với khai báo: giảm thiếu",
         "LLF so với LP-rolling": "LLF so với LP: giảm thiếu",
         "LP-rolling so với LP-rolling-nofc": "LP dùng dự báo so với không dự báo",
         "LP-hybrid so với LP-rolling": "Hybrid so với LP-rolling",
         "LLF so với LP-hybrid": "LLF so với Hybrid: giảm thiếu",
         "LP-rolling so với LP-basic": "LP cải tiến so với LP cơ bản"}
order = list(label)
sch = bt[bt.comparison.isin(order)].copy(); sch["_o"] = sch.comparison.map(order.index)
rows17 = []
for _, r in sch.sort_values("_o", kind="stable").iterrows():
    unit, d = ("%", 2) if r.metric.startswith("%") else (" kWh", 1)
    v = lambda x: vn(x, 2) if 0 < abs(x) < 0.05 else vn(x, d)
    lab = label[r.comparison] + ((": tiết kiệm" if "chi phí" in r.metric else ": giảm thiếu") if "nofc" in r.comparison or "LP-basic" in r.comparison or "hybrid so" in r.comparison else "")
    rows17.append([lab, r.config.replace(f"{C.TARIFF}, ", ""), f"{v(r.estimate)}{unit}", f"{v(r.CI95_low)} – {v(r.CI95_high)}{unit}",
                   str(int(r.days_differ)), r.significant_95.capitalize()])
retable("Bảng 17.", ["Kết luận được kiểm định (“giảm thiếu” = kWh thiếu giảm được)", "Cấu hình", "Ước lượng", "KTC 95%",
                     "Số ngày khác nhau", "Có ý nghĩa?"], rows17)
set_par("Kết luận vững nhất ở khoảng kiểm thử chính",
        f"Kết luận vững nhất ở khoảng kiểm thử chính là LP tiết kiệm chi phí so với sạc không điều khiển ({vn(sav, 1)}%, KTC "
        f"{vn(bs.CI95_low, 1)} – {vn(bs.CI95_high, 1)}%) và LLF sạc thiếu ít hơn LP khi chỉ có thông tin dự báo. Phần lớn mức "
        f"tiết kiệm ở 40 kW đến từ giới hạn công suất (FCFS-Capped: {vn(sav_cap, 1)}%, nhưng thiếu {vn(un_cap)} kWh); LP thêm "
        "vào việc sạc đủ cho xe khi biết đúng nhu cầu. Dự báo nhu cầu "
        f"từng xe giảm kWh thiếu của LP {pred_sig_txt} (ở 40 kW: {vn(red.estimate)}%, KTC {vn(red.CI95_low)} – {vn(red.CI95_high)}%). "
        f"{lb_txt} Dùng dự báo số xe đến và tải trong LP (so với không dùng, 40 kW): {fv_txt}.")
set_par("Giới hạn: bootstrap",
        f"Giới hạn: bootstrap khối giữ được phụ thuộc giữa các ngày liền nhau (xe đỗ qua đêm, chu kỳ tuần), nhưng 40 ngày chỉ "
        f"tương đương khoảng {int(np.ceil(40 / C.BOOT_BLOCK_DAYS))} khối nên KTC còn rộng; mục 5.11 lặp lại toàn bộ trên nhiều cửa sổ.")

# ------------------------------------------------------------------ chương 4: dự báo (không phụ thuộc giá điện)
fmx = pd.read_csv(R / "forecast_metrics.csv").set_index(["target", "model"])
bpar = json.loads((R / "forecast_best_params.json").read_text(encoding="utf-8"))
dmx = pd.read_csv(R / "stats_forecast_dm.csv")
learned = ["Ridge", "RandomForest", "MLP"]
fv = lambda y, m, c: float(fmx.loc[(y, m), c])
set_par(["Baseline (không huấn luyện): Seasonal Naive 24h, Seasonal Naive 168h", "Baseline (không huấn luyện): Seasonal Naive 24h"],
        "Baseline (không huấn luyện): Seasonal Naive 24h, lặp lại giá trị cùng giờ của hôm trước.")
set_par(["Học máy: Ridge, Decision Tree, Random Forest", "Học máy: Ridge, Random Forest"],
        "Học máy: Ridge, Random Forest (300 cây). Siêu tham số chọn bằng GridSearchCV + TimeSeriesSplit(4) trên tập huấn luyện theo "
        "MAE, sau đó huấn luyện lại trên toàn bộ tập huấn luyện.")
drop(["Trung bình lịch sử theo (giờ, thứ) kém hơn cả baseline"])
i = find(els, "N: MAE", kind="t")
refill(i, [[m] + sum([[vn(fv(y, m, "MAE"), 3), vn(fv(y, m, "RMSE"), 3), vn(fv(y, m, "improve_vs_SN24_%"), 1) + "%"]
                      for y in ("N", "L")], []) for m in ["SeasonalNaive_24h"] + learned])
def ptxt(y, m):
    p_ = bpar[f"{y}/{m}"]
    if m == "MLP":
        return "best_epochs=" + ",".join(str(e) for e in p_["best_epochs"])
    return "; ".join(f"{k.replace('m__', '')}={'None' if v is None else v}" for k, v in p_.items())
i = find(els, "Siêu tham số tốt nhất cho N", kind="t")
refill(i, [[m, ptxt("N", m), ptxt("L", m)] for m in learned])
short = {"MLP": "MLP", "RandomForest": "RF", "Ridge": "Ridge", "SeasonalNaive_24h": "SN24"}
full = {"MLP": "MLP", "RandomForest": "Random Forest"}
rows16 = []
for _, r in dmx.iterrows():
    b_ = B(f"{r.model_A} so với {r.model_B}", f"{r.target}, tập kiểm thử")
    rows16.append([r.target, f"{short[r.model_A]} so với {short[r.model_B]}", vn(r.MAE_A, 3), vn(r.MAE_B, 3), vn(r.DM_HLN_stat, 2),
                   "< 0,001" if r.p_holm < 0.001 else vn(r.p_holm, 3), f"{vn(b_.estimate, 1)}% ({vn(b_.CI95_low, 1)} – {vn(b_.CI95_high, 1)}%)"])
i = find(els, "% giảm MAE của A", kind="t")
refill(i, rows16)
set_par("Bảng 16.", f"Bảng 16. Kiểm định cho dự báo (960 giờ kiểm thử; SN24 = Seasonal Naive 24h; DM âm: A tốt hơn; p hiệu chỉnh "
                    f"Holm cho cả {len(dmx)} phép so sánh)")
set_par("Dự báo: kiểm định Diebold–Mariano",
        "**Dự báo:** kiểm định Diebold–Mariano trên sai số tuyệt đối, với giả thuyết H0 là hai mô hình có sai số kỳ vọng bằng nhau. "
        "Vì dự báo trước 24 giờ, sai số của các giờ liền nhau tương quan; phương sai được ước lượng bằng Newey–West với 24 độ trễ, "
        "kèm hiệu chỉnh mẫu nhỏ Harvey–Leybourne–Newbold và phân phối t. Các phép so sánh được định sẵn chứ không chọn mô hình tốt "
        "nhất trên tập kiểm thử rồi mới kiểm định: mọi mô hình học máy so với SN24, và MLP so với Random Forest; giá trị p được hiệu "
        f"chỉnh Holm cho cả {len(dmx)} phép so sánh (N và L).")
best = {y: min(learned, key=lambda m: fv(y, m, "MAE")) for y in ("N", "L")}
pb = dmx[dmx.model_B.str.startswith("SeasonalNaive")].p_holm.max()
ple = "< 0,001" if pb < 0.001 else "≤ " + vn(pb, 3)
def pair_txt(y):
    r = dmx[(dmx.target == y) & ~dmx.model_B.str.startswith("SeasonalNaive")].iloc[0]
    b_ = B(f"{r.model_A} so với {r.model_B}", f"{y}, tập kiểm thử")
    if b_.significant_95 == "có" and r.p_holm < 0.05:
        return f"với {y}, {full[r.model_A]} tốt hơn {full[r.model_B]} {vn(b_.estimate, 1)}% và khác biệt có ý nghĩa", r, b_
    return f"với {y}, {full[r.model_A]} và {full[r.model_B]} không phân biệt được", r, b_
(tN, rN, bN_), (tL, rL, bL_) = pair_txt("N"), pair_txt("L")
set_par("tốt nhất cho N (MAE",
        f"Dự báo: {best['N']} tốt nhất cho N (MAE {vn(fv('N', best['N'], 'MAE'), 3)} xe/giờ, tốt hơn Seasonal Naive 24h "
        f"{vn(fv('N', best['N'], 'improve_vs_SN24_%'), 1)}%), {full.get(best['L'], best['L'])} tốt nhất cho L (MAE "
        f"{vn(fv('L', best['L'], 'MAE'), 2)} kW, tốt hơn {vn(fv('L', best['L'], 'improve_vs_SN24_%'), 1)}%). Kiểm định Diebold–Mariano "
        f"(so sánh định sẵn, hiệu chỉnh Holm) xác nhận cả ba mô hình học máy tốt hơn baseline (p {ple}); {tN}, {tL}.")
imp = [fv(y, m, "improve_vs_SN24_%") for y in ("N", "L") for m in learned]
gapNL = abs(fv("N", "MLP", "MAE") - fv("N", "RandomForest", "MAE"))
set_par("Các mô hình học được (Ridge",
        f"Các mô hình học được (Ridge, Random Forest, MLP) đều tốt hơn baseline Seasonal Naive 24h từ {vn(min(imp))}% đến "
        f"{vn(max(imp))}%. MLP và Random Forest chênh nhau rất ít (MAE ≈ {vn(gapNL, 2)}). Kiểm định ở mục 5.10 cho thấy {tN}; {tL}.")
set_par(["Mô hình tốt nhất của mỗi đại lượng", "Cả ba mô hình học máy tốt hơn"],
        f"Cả ba mô hình học máy tốt hơn baseline Seasonal Naive 24h ở cả N và L (p sau hiệu chỉnh Holm {ple}), nên kết luận này "
        "không phụ thuộc việc chọn mô hình nào trên tập kiểm thử. "
        + (f"Với N, {full[rN.model_A]} tốt hơn {full[rN.model_B]} {vn(bN_.estimate, 1)}% và khác biệt có ý nghĩa (p Holm = {vn(rN.p_holm, 3)}; KTC "
           f"{vn(bN_.CI95_low, 1)} – {vn(bN_.CI95_high, 1)}%), dù rất nhỏ. " if "có ý nghĩa" in tN else
           f"Với N, {full[rN.model_A]} và {full[rN.model_B]} không phân biệt được (p Holm = {vn(rN.p_holm, 3)}). ")
        + (f"Với L, {full[rL.model_A]} tốt hơn {full[rL.model_B]} {vn(bL_.estimate, 1)}% (p Holm = {vn(rL.p_holm, 3)})." if "có ý nghĩa" in tL else
           f"Với L, {full[rL.model_A]} và {full[rL.model_B]} không phân biệt được (p Holm = {vn(rL.p_holm, 3)})."))

# ------------------------------------------------------------------ 5.12 nhận xét
s0 = find(els, "Nhận xét", find(els, "5.10. Kiểm định thống kê"))
set_par(["LP-rolling gần như tối ưu khi có thông tin đúng", "LP-rolling gần tối ưu về năng lượng"],
        (f"**LP-rolling gần như tối ưu khi có thông tin đúng.** Ở P_max {rng(eq)} kW, LP-rolling trùng nghiệm tối ưu biết trước; ở "
         f"P_max thấp hơn, chênh lệch năng lượng thiếu tối đa {vn(maxgap, 1)} kWh. Việc không biết trước xe sẽ đến gần như không "
         "gây thiệt hại vì xe đỗ lâu hơn nhiều so với thời gian cần sạc.") if eq else
        (f"**LP-rolling gần tối ưu về năng lượng nhưng không biết trước đỉnh của cả tháng.** Khi biết đúng nhu cầu, LP-rolling "
         f"thiếu thêm tối đa {vn(maxgap, 1)} kWh so với tối ưu biết trước (ở 40 kW: {vn(gap_hi[40], 1)} kWh, LLF "
         f"{vn(llf_hi[40], 1)} kWh"
         + (f"; LP-basic không có khoảng đệm nên thiếu {vn(gap40_basic, 1)} kWh vì dồn việc sạc vào sát giờ rời)." if gap40_basic > gap_hi[40] + 0.05 else ").")
         + (f" Về chi phí, tối ưu biết trước tiết kiệm {vn(sav_off, 1)}% so với {vn(sav, 1)}% của LP-rolling vì nó giữ đỉnh tháng ở "
            f"{vn(peakO, 1)} kW; LP cuốn chiếu chỉ nhìn 24 giờ nên không biết các ngày sau trong tháng còn cần bao nhiêu công suất "
            "và vẫn để đỉnh chạm P_max." if off_txt else "")), s0)
set_par("Phí công suất đỉnh là phần tiết kiệm lớn nhất",
        f"**Phí công suất đỉnh là phần tiết kiệm lớn nhất.** Giới hạn trạm ở 40 kW cắt {vn(ccut)}% phí công suất đỉnh, vốn chiếm "
        f"{vn(dshare)}% hóa đơn khi sạc không điều khiển; mọi chiến lược có giới hạn đều đạt được phần này. "
        f"{dem_txt[0].upper() + dem_txt[1:]}. {e2_txt}; mùa đông chênh lệch giá theo giờ thấp nên dời tải gần như không đem "
        "lại gì, còn mùa hè xem mục 5.11.", s0)
set_par(["Dự báo số xe đến chỉ có giá trị trong một số điều kiện", "Dự báo số xe đến và tải trạm có giá trị nhỏ"],
        f"**Dự báo số xe đến và tải trạm có giá trị nhỏ với LP.** So với cùng LP không dùng dự báo, ở 40 kW {fv_txt}. Phần lợi "
        "chủ yếu là ít kWh thiếu hơn khi thông tin về từng xe sai, đổi bằng phí đỉnh; chừa công suất dự phòng và “xe ảo” (cũng đã "
        "thử) không hơn; thay Random Forest bằng MLP (MAE thấp hơn) cũng không đổi kết quả lập lịch (mục 5.11). Vì vậy dự báo N, L "
        "nên xem là nhánh bổ trợ; điểm nghẽn là ước lượng nhu cầu của từng xe (mục 5.8, 5.12).", s0)
set_par("P_max dưới 30 kW là không đủ",
        f"**P_max dưới 30 kW là không đủ** cho lượng xe của giai đoạn kiểm thử: ở 20–25 kW, mọi chiến lược có giới hạn đều thiếu từ "
        f"{vn(min(low))} đến {vn(max(low))} kWh. Chỉ số % tiết kiệm của FCFS-Capped ở P_max thấp trông cao chỉ vì nó cấp ít năng "
        "lượng hơn — cần đọc kèm % năng lượng đáp ứng và chi phí trung bình mỗi kWh.", s0)

# ------------------------------------------------------------------ chương 6–8, phụ lục
set_par("Biểu giá SCE TOU-EV-4 là biểu giá",
        "Biểu giá SCE TOU-EV-4 là biểu giá nhóm ACN dùng với dữ liệu; Caltech thực tế mua điện của Pasadena Water and Power nhưng "
        "chưa tìm được biểu giá 2018–2019 của hãng này. Phí công suất đỉnh phân bổ theo ngày (tháng không trọn chỉ tính phần có "
        "mặt); trong LP, phí này được xấp xỉ bằng đơn giá chia cho số ngày còn lại của tháng nên LP không biết trước đỉnh của cả "
        "tháng; giá chưa gồm thuế và các khoản phí khác; khoảng kiểm thử chính thuộc mùa đông, mùa hè chỉ có ở kiểm thử nhiều giai "
        "đoạn (mục 5.11).")
i = find(els, "DATA_START / DATA_END", kind="t")
drop_rows(i, {"RESERVE_GAMMAS, RESERVE_QUANTILE", "BIG_M_FORECAST"})
newv = {"BIG_M, EPS_EARLY": ["10 $/kWh; 0,00001 $/kWh mỗi bước", None],
        "TARIFF": [C.TARIFF, f"{TF['name']}: giá theo giờ và mùa, phí công suất đỉnh ${vn(TF['demand_charge'], 2)}/kW/tháng"],
        "DATA_START / DATA_END": [f"{pd.Timestamp(C.DATA_START):%d/%m/%Y} / {pd.Timestamp(C.DATA_END):%d/%m/%Y}", None],
        "SESSION_VAL_START": [f"{pd.Timestamp(C.SESSION_VAL_START):%d/%m/%Y}", None],
        "SESSION_Q_KWH / SESSION_Q_DUR": [None, f"lưới phân vị thử; đã chọn {qk} / {qd}"]}
rows = []
for r in [cells(x) for x in rows_of(els[i])[1:]]:
    if r[0] in newv:
        a, b_ = newv[r[0]]
        r = [r[0], a or r[1], b_ or r[2]]
    rows.append(r)
els[i] = fill_rows(els[i], rows)

# ------------------------------------------------------------------ nhu cầu = kWhDelivered chỉ là đại lượng đại diện
set_par("Sự thật” của mỗi phiên",
        "“Sự thật” của mỗi phiên trong mô phỏng: xe rời lúc disconnectTime và cần đúng lượng kWhDelivered. kWhDelivered là lượng "
        "điện xe đã thực nhận trong lịch sử vận hành của trạm, nên chỉ là **đại lượng đại diện cho nhu cầu**: nhu cầu thật có thể cao "
        "hơn nếu xe rời đi trước khi đầy hoặc bị giới hạn công suất, và dữ liệu không có trạng thái pin (SOC) hay lượng điện người "
        "dùng thật sự muốn. Vì vậy kWh thiếu và % năng lượng đáp ứng trong báo cáo được đo so với đại lượng này, và mô hình nhu cầu "
        "từng xe (mục 5.8) cũng học để dự báo nó. Bộ lập lịch chỉ thấy xe sau khi xe cắm sạc, không biết trước xe nào sẽ đến.")
set_par("oracle: bộ lập lịch biết đúng",
        "**oracle:** bộ lập lịch biết đúng kWhDelivered và giờ rời thực tế của mỗi xe — cận trên của những gì lập lịch online đạt được.")
proxy_lim = ("Nhu cầu của mỗi xe lấy bằng kWhDelivered (lượng điện đã nhận trong lịch sử), không phải nhu cầu thật của người dùng; "
             "dữ liệu không có SOC. Nếu nhu cầu thật cao hơn, mọi chiến lược đều thiếu nhiều hơn số trong báo cáo, nên % năng lượng "
             "đáp ứng có thể lạc quan; so sánh giữa các chiến lược vẫn dùng cùng một đại lượng nên công bằng.")
if has("Nhu cầu của mỗi xe lấy bằng kWhDelivered"):
    set_par("Nhu cầu của mỗi xe lấy bằng kWhDelivered", proxy_lim)
else:
    j = find(els, "Tải L được suy ra từ giả định sạc đều")
    els[j + 1:j + 1] = [para(els[j], proxy_lim)]

# ------------------------------------------------------------------ hình
xml = head + "".join(els) + tail
rels = (U / "word" / "_rels" / "document.xml.rels").read_text(encoding="utf-8")
for fig in ("forecast_N.png", "forecast_L.png", "schedule_load_profile_day.png", "schedule_comparison.png", "schedule_tradeoff.png"):
    d = re.search(rf'<w:drawing>(?:(?!</w:drawing>).)*?name="{re.escape(fig)}".*?</w:drawing>', xml, re.S).group()
    rid = re.search(r'r:embed="([^"]+)"', d).group(1)
    t = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"|Target="([^"]+)"[^>]*Id="{rid}"', rels)
    shutil.copy(ROOT / "figures" / fig, U / "word" / (t.group(1) or t.group(2)))
    w, h = struct.unpack(">II", (ROOT / "figures" / fig).read_bytes()[16:24])
    cx = int(re.search(r'<wp:extent cx="(\d+)"', d).group(1)); cy = round(cx * h / w)
    d2 = re.sub(r'(<a:ext cx="\d+" cy=")\d+(")', rf'\g<1>{cy}\2', re.sub(r'(<wp:extent cx="\d+" cy=")\d+(")', rf'\g<1>{cy}\2', d))
    xml = xml.replace(d, d2)
DOC.write_text(xml, encoding="utf-8")
print("ok")
