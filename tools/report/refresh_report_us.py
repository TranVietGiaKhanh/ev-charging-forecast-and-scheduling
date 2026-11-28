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
RF, PF = "LP+forecast(RandomForest)", "LP+forecast(perfect)"
g = lambda i, p, pol, c: float(new.loc[(i, float(p), pol), c])
def B(comp, cfg, metric=None):
    r = bt[(bt.comparison == comp) & (bt.config == cfg)]
    if metric:
        r = r[r.metric == metric]
    assert len(r) == 1, (comp, cfg, metric); return r.iloc[0]
def gap(p):
    lp, rf, off = (g("oracle", p, x, "unmet_energy_kWh") for x in ("LP-rolling", RF, "Offline-optimal"))
    return 100 * (lp - rf) / (lp - off) if lp - off > 1e-6 else float("nan")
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
fc = {p: B(f"{RF} so với LP-rolling", f"{C.TARIFF}, oracle, {p} kW") for p in (20, 25, 30)}
pf = {p: B(f"{PF} so với {RF}", f"{C.TARIFF}, oracle, {p} kW") for p in (20, 25, 30)}
sig = [p for p in (20, 25, 30) if fc[p].significant_95 == "có"]
nsig = [p for p in (20, 25, 30) if p not in sig]
gp = {p: gap(p) for p in (20, 25, 30)}
fc_sig = bt[(bt.comparison == f"{RF} so với LP-rolling") & (bt.significant_95 == "có")]
pf_sig = [p for p, r in pf.items() if r.significant_95 == "có"]
low = [g(i_, p, pol, "unmet_energy_kWh") for i_ in ("oracle", "declared", "predicted") for p in (20, 25)
       for pol in ("FCFS-Capped", "EDF", "LLF", "LP-rolling")]
m_decl, m_med, m_q = sm.iloc[1], sm.iloc[2], sm.iloc[3]
qk, qd = vn(ch["q_kwh"], 2), vn(ch["q_dur"], 2)
res = {gm: (B(f"LP+reserve(g={gm}) so với LP-rolling", f"{C.TARIFF}, declared, 40 kW", "kWh thiếu giảm được"),
            B(f"LP+reserve(g={gm}) so với LP-rolling", f"{C.TARIFF}, declared, 40 kW", "% tiết kiệm chi phí")) for gm in C.RESERVE_GAMMAS}
res_any = any(u.significant_95 == "có" or c.significant_95 == "có" for u, c in res.values())
res_short = "LP+reserve chỉ có tác dụng nhỏ, không ổn định" if res_any else "LP+reserve không tạo khác biệt"
def res_one(gm):
    u, c = res[gm]
    if u.significant_95 == "không" and c.significant_95 == "không":
        return f"mức {vn(100 * gm)}% không có ý nghĩa thống kê"
    return (f"mức {vn(100 * gm)}% giảm {vn(u.estimate, 1)} kWh thiếu (KTC {vn(u.CI95_low, 1)} – {vn(u.CI95_high, 1)}) "
            f"và thay đổi chi phí {vn(-c.estimate, 2)}%")
res_long = (f"{res_short}: ở kịch bản declared 40 kW, " + "; ".join(res_one(gm) for gm in C.RESERVE_GAMMAS) + "."
            if res_any else "LP+reserve không có tác dụng (KTC chứa 0).")
sig_txt = lambda ps: f"ở {rng(ps)} kW" if ps else "ở không mức P_max nào"
gtxt = lambda ps: "–" if not ps else rpct(min(gp[p] for p in ps), max(gp[p] for p in ps))
pf_txt = ("Dự báo RF và dự báo hoàn hảo không phân biệt được ở mọi mức P_max." if not pf_sig else
          f"Dự báo hoàn hảo tốt hơn RF có ý nghĩa {sig_txt(pf_sig)} (" +
          ", ".join(f"{p} kW: {vn(pf[p].estimate, 1)} kWh, KTC {vn(pf[p].CI95_low, 2)} – {vn(pf[p].CI95_high, 1)}" for p in pf_sig) +
          "), còn ở các mức khác hai dự báo không phân biệt được.")
# phí công suất đỉnh ở 40 kW, kịch bản oracle
dem = {pol: (g("oracle", 40, pol, "energy_cost_USD"), g("oracle", 40, pol, "demand_cost_USD"), g("oracle", 40, pol, "total_cost_USD"))
       for pol in ("FCFS-Uncontrolled", "FCFS-Capped", "LLF", "LP-basic", "LP-rolling", "Offline-optimal")}
eU, dU, tU = dem["FCFS-Uncontrolled"]
eL, dL, tL = dem["LP-rolling"]
dshare = 100 * dU / tU
dcut = 100 * (dU - dL) / dU
ecut = 100 * (eU - eL) / eU
win = next(s for s in TF["seasons"] if pd.Timestamp(C.SIM_START).month in s["months"])
wpr = dict(zip(win["weekday_start_h"], win["weekday_price"]))
past = ses[ses.disconnect < T.utc(C.SIM_START)]
kdef, ddef = past.kwh_delivered.median(), (past.disconnect - past.connect).dt.total_seconds().median() / 3600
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
print(f"eq={eq} sav={sav:.2f} red={red.estimate:.1f} sig={sig} pf_sig={pf_sig} res_any={res_any} demand share={dshare:.1f}% "
      f"demand cut={dcut:.1f}% energy cut={ecut:.1f}% fallbacks={fallbacks}")

# ------------------------------------------------------------------ tóm tắt và mục tiêu
i = find(els, "Đề tài xây dựng một quy trình hoàn chỉnh")
if "biểu giá điện 3 bậc" in markup(els[i]):
    els[i] = rewrite(els[i], [("biểu giá điện 3 bậc", "biểu giá điện theo giờ có phí công suất đỉnh của nơi lấy dữ liệu (SCE TOU-EV-4, California)")])
i = find(els, "Version 1 mở rộng dữ liệu")
m = re.search(r"áp dụng biểu giá bán lẻ điện riêng cho sạc xe điện \([^)]*\)", markup(els[i]))
if m:
    els[i] = rewrite(els[i], [(m.group(), "áp dụng biểu giá điện khớp với nơi lấy dữ liệu (SCE TOU-EV-4, biểu giá nhóm tác giả "
                                         "ACN dùng cho trạm Caltech)")])
set_par("Lập lịch: khi biết đúng nhu cầu",
        "Lập lịch: khi biết đúng nhu cầu, LP-rolling "
        + (f"**đạt đúng nghiệm tối ưu biết trước** ở P_max = {rng(eq)} kW" if eq else
           f"**gần nghiệm tối ưu biết trước về năng lượng** (thiếu thêm tối đa {vn(maxgap, 1)} kWh trong 40 ngày)") +
        f" và tiết kiệm {vn(sav, 1)}% chi phí điện (gồm phí công suất đỉnh) so với sạc không điều khiển, đồng thời giữ đỉnh tải "
        f"≤ 40 kW (so với {vn(peakU, 1)} kW). KTC 95% của mức tiết kiệm: {vn(bs.CI95_low, 1)} – {vn(bs.CI95_high, 1)}%." + off_txt)
set_par("Khi chỉ có thông tin khai báo (sai lệch lớn)",
        f"Khi chỉ có thông tin khai báo (sai lệch lớn), LP-rolling {'vẫn rẻ nhất nhưng ' if dl_cheapest else ''}đáp ứng "
        f"{vn(dl_served, 2)}% năng lượng, thấp hơn LLF ({vn(llf_served, 2)}%) — chất lượng thông tin đầu vào quyết định lợi ích "
        "của tối ưu hóa.")
set_par("Dự báo nhu cầu từng xe (mới)",
        f"Dự báo nhu cầu từng xe (mới): sai số kWh giảm từ {vn(m_decl.MAE_kWh, 2)} (khai báo) xuống {vn(m_med.MAE_kWh, 2)} kWh; "
        f"nhờ đó LP-rolling ở 40 kW sạc thiếu {vn(u_pr, 1)} kWh thay vì {vn(u_dl, 1)} kWh (giảm {vn(red.estimate)}%)"
        + (f" và rẻ hơn ({usd(c_pr)} so với {usd(c_dl)}/kWh)" if c_pr < c_dl else "")
        + red_txt)
set_par(["Khung giờ mới (cao điểm buổi tối) làm mức tiết kiệm", "Phí công suất đỉnh chiếm"],
        f"Phí công suất đỉnh chiếm {vn(dshare)}% hóa đơn khi sạc không điều khiển. Chỉ riêng giới hạn trạm ở 40 kW đã cắt "
        f"{vn(ccut)}% phí này; LP-rolling, có phí đỉnh trong hàm mục tiêu, cắt {vn(dcut)}%, {e_txt} so với sạc không điều khiển.")
set_par("Dự báo số xe đến chỉ có ích",
        f"Dự báo số xe đến chỉ có ích trong một số điều kiện: {res_short}; LP+forecast (mới) bù được {gtxt(sig)}% khoảng cách "
        f"giữa LP-rolling và tối ưu biết trước {sig_txt(sig)} (có ý nghĩa thống kê)"
        + (", còn ở 35–40 kW LP vốn đã tối ưu." if opt_hi else "."))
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
set_par(["Cấp điện áp và mức giá", "Nguồn và cách áp dụng"],
        "**Nguồn và cách áp dụng.** Đây là biểu giá nhóm tác giả ACN dùng với chính dữ liệu Caltech: Lee và cộng sự, “Adaptive "
        "Charging Networks: A Framework for Smart Electric Vehicle Charging”, IEEE Transactions on Smart Grid, 2021, mục VI-D, "
        "Bảng III (arxiv.org/abs/2012.02636); và file sce_tou_ev_4_march_2019.json trong thư viện mô phỏng acnportal của nhóm "
        "(github.com/zach401/acnportal), hiệu lực 01/03/2019, dẫn tới biểu giá gốc của SCE. Caltech nằm ở Pasadena và thực tế mua "
        "điện của Pasadena Water and Power, nhưng không tìm được biểu giá 2018–2019 của hãng này, nên đề tài dùng biểu giá của tác "
        f"giả bộ dữ liệu. Khoảng kiểm thử chính thuộc mùa đông, khi giá cao điểm chỉ "
        f"{usd(wpr[12])}/kWh so với {usd(wpr[0])}/kWh ban đêm. Phí công suất đỉnh tính trên công suất 15 phút lớn nhất của từng "
        "tháng, chia đều cho số ngày của tháng (tháng không trọn trong khoảng mô phỏng chỉ tính phần ngày có mặt) rồi cộng vào chi "
        "phí của mọi chiến lược. LP-rolling đưa phí này vào hàm mục tiêu (mục 5.4). Giá chưa gồm thuế và các "
        "khoản phí khác; biểu giá không có quy tắc riêng cho ngày lễ.")

# ------------------------------------------------------------------ 5.4
i = find(els, "mốc so sánh", kind="t")
if not any(cells(r)[0] == "LP-basic" for r in rows_of(els[i])):
    els[i] = insert_rows(els[i], "LP+reserve", [["LP-basic", ""]])
for r in rows_of(els[i]):
    if cells(r)[0] == "LP-rolling":
        els[i] = els[i].replace(r, set_row(r, ["LP-rolling", "mỗi 15 phút giải lại LP với tầm nhìn tối đa 24 giờ, chỉ áp dụng nghiệm "
                                               "của bước hiện tại; hàm mục tiêu gồm cả phí công suất đỉnh và khoảng đệm trước giờ "
                                               "rời; dùng dự báo Random Forest để bật khoảng đệm và đặt mục tiêu đỉnh "
                                               "(dưới đây)"]), 1)
    if cells(r)[0] == "LP-basic":
        els[i] = els[i].replace(r, set_row(r, ["LP-basic", "LP-rolling bản đầu: chỉ tiền điện năng, không phí đỉnh, không khoảng "
                                               "đệm (để đo tác dụng của hai cải tiến)"]), 1)
for r in rows_of(els[i]):
    if cells(r)[0] == "LP+forecast(RF)":
        els[i] = els[i].replace(r, set_row(r, ["LP+forecast(RF)", "như LP-rolling, thêm mỗi giờ tương lai một “xe ảo” gộp N̂ xe điển "
                                               "hình từ dự báo Random Forest; thiếu hụt của xe ảo bị phạt 1 $/kWh < M nên xe thật "
                                               "luôn được ưu tiên (mục 5.9)"]), 1)
set_par("min   Σ_i Σ_t", "min   Σ_i Σ_t (giá_t + ε·(t − k) + π·1[t ≥ d̂_i − B_i]) · p(i,t) · Δt  +  Σ_m λ_m · z_m  +  M · Σ_i s(i)")
set_par("s.t.  Σ_i p(i,t)", "s.t.  Σ_i p(i,t) ≤ P_max − R_t,   Σ_i p(i,t) − z_m ≤ max(Z_m, α·L̂_max)   (mọi bước t thuộc "
        "tháng m; R_t = 0 ở bước hiện tại)")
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

# ------------------------------------------------------------------ 5.5, 5.6
set_par("Bảng 10.", f"Bảng 10. So sánh chiến lược ở P_max = 40 kW ({TF['name']}; chi phí gồm phí công suất đỉnh)")
i = find(els, "oracle: % năng lượng", kind="t")
hdr = rows_of(els[i])[0]
els[i] = els[i].replace(hdr, set_row(hdr, ["Chiến lược", "oracle: $/kWh", "oracle: % năng lượng", "declared: $/kWh",
                                           "declared: % năng lượng", "Tiết kiệm (oracle)"]), 1)
if not any(cells(r)[0] == "LP-basic" for r in rows_of(els[i])):
    els[i] = insert_rows(els[i], "LP+reserve", [["LP-basic"] + [""] * 5])
rows = []
for r in rows_of(els[i])[1:]:
    lab = cells(r)[0]; pol = {"LP+forecast(RF)": RF}.get(lab, lab)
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
set_par(["5.7. Ảnh hưởng của khung giờ giá điện", "5.7. Phí công suất đỉnh"], "5.7. Phí công suất đỉnh")
set_par("Bảng 12.", "Bảng 12. Tiền điện năng và phí công suất đỉnh ở P_max = 40 kW (kịch bản biết đúng, 40 ngày)")
retable("Bảng 12.", ["Chiến lược", "Tiền điện năng", "Phí công suất đỉnh", "Tổng", "Tiết kiệm so với không điều khiển"],
        [[pol, money(e), money(d), money(t), vn(100 * (1 - t / tU), 2) + "%"] for pol, (e, d, t) in dem.items()])
txt57 = (f"Phí công suất đỉnh chiếm {vn(dshare)}% hóa đơn khi sạc không điều khiển, vì đỉnh tải lên tới {vn(peakU, 1)} kW. Mọi "
         f"chiến lược có giới hạn 40 kW cắt phí này ít nhất {vn(ccut)}%; đây là phần tiết kiệm lớn nhất và không cần biết giá theo "
         f"giờ. LP-rolling đưa phí đỉnh vào hàm mục tiêu nên cắt được {vn(dcut)}% (LP-basic: {vn(100 * (dU - dem['LP-basic'][1]) / dU)}%), "
         f"{e_txt} so với sạc không điều khiển. Mùa đông chênh lệch giá theo giờ thấp ({usd(wpr[12])} so với {usd(wpr[8])}/kWh) "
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
set_par("LP+reserve (mục 5.4) dùng dự báo",
        f"LP+reserve (mục 5.4) dùng dự báo theo kiểu bật/tắt và {res_short.replace('LP+reserve ', '', 1)} (mục 5.10). LP+forecast đưa "
        "dự báo vào chính bài toán LP: tại mỗi bước, với mỗi giờ tương lai trong tầm nhìn, LP có thêm một “xe ảo” gộp N̂ xe điển "
        f"hình (mỗi xe {vn(kdef, 2)} kWh và đỗ {vn(ddef, 2)} giờ, là trung vị trước khoảng mô phỏng; công suất tối đa N̂ × 7 kW). "
        "Năng lượng thiếu của xe ảo bị phạt 1 $/kWh: lớn hơn mọi chênh lệch giá điện nên LP sẵn sàng trả thêm tiền để chừa chỗ, "
        "nhưng nhỏ hơn M = 10 $/kWh nên xe thật luôn được ưu tiên. Xe ảo chỉ ảnh hưởng đến kế hoạch; công suất thực tế chỉ cấp "
        "cho xe thật.")
rows15 = []
for p in (20, 25, 30):
    lp, rf, pf_, off = (g("oracle", p, x, "unmet_energy_kWh") for x in ("LP-rolling", RF, PF, "Offline-optimal"))
    rows15.append([f"{p} kW", vn(lp, 1), vn(rf, 1), vn(pf_, 1), vn(off, 1), "–" if gp[p] != gp[p] else vn(gp[p]) + "%",
                   f"{usd(g('oracle', p, 'LP-rolling', 'cost_per_kWh_USD'))} → {usd(g('oracle', p, RF, 'cost_per_kWh_USD'))}"])
retable("Bảng 15.", ["P_max", "LP-rolling", "LP + dự báo RF", "LP + dự báo hoàn hảo", "Tối ưu biết trước",
                     "Phần khoảng cách được bù (RF)", "Chi phí LP → LP + RF ($/kWh)"], rows15)
lp20, rf20 = g("oracle", 20, "LP-rolling", "unmet_energy_kWh"), g("oracle", 20, RF, "unmet_energy_kWh")
set_par(["Với khung giờ cũ, LP+forecast bù được", "Với dự báo Random Forest, LP+forecast bù được"],
        f"Với dự báo Random Forest, LP+forecast bù được {gtxt(sig)}% khoảng cách tới tối ưu biết trước {sig_txt(sig)}, có ý nghĩa "
        "thống kê"
        + "".join(f"; ở {p} kW mức bù là {vn(gp[p])}% nhưng chỉ dựa trên {int(fc[p].days_differ)} ngày khác nhau nên không có ý "
                  "nghĩa thống kê" for p in nsig if gp[p] == gp[p]) +
        f" (mục 5.10). Phần bù nhỏ về số tuyệt đối ({vn(lp20 - rf20)} kWh ở 20 kW): khi công suất trạm chặt, LP không biết trước xe "
        "sắp đến có thể dùng hết công suất cho xe đang đỗ; biết trước có xe đến, LP chừa chỗ. "
        f"Ở 35–40 kW, {hi_txt}. {pf_txt}")
d40 = [g(i_, 40, pol, "unmet_energy_kWh") for i_ in ("declared", "predicted") for pol in ("LP-rolling", RF)]
set_par(["Ở kịch bản declared và predicted với khung giờ cũ", "Ở kịch bản declared và predicted, LP+forecast"],
        f"Ở kịch bản declared và predicted, LP+forecast {'giảm' if d40[1] < d40[0] and d40[3] < d40[2] else 'thay đổi'} năng lượng "
        f"thiếu ở 40 kW: {vn(d40[0], 1)} → {vn(d40[1], 1)} và {vn(d40[2], 1)} → {vn(d40[3], 1)} kWh.")

# ------------------------------------------------------------------ 5.10
set_par("Bảng 17.", f"Bảng 17. Bootstrap khối {C.BOOT_BLOCK_DAYS} ngày cho các kết luận lập lịch (40 ngày, 10.000 lần)")
label = {"LP-rolling so với FCFS-Uncontrolled": "LP so với không điều khiển: tiết kiệm",
         "predicted so với declared (LP-rolling)": "Dự báo từng xe so với khai báo: giảm thiếu",
         "LLF so với LP-rolling": "LLF so với LP: giảm thiếu",
         f"{RF} so với LP-rolling": "LP + dự báo xe đến (RF): giảm thiếu",
         f"{PF} so với {RF}": "Dự báo hoàn hảo so với RF: giảm thiếu",
         "LP+reserve(g=0.1) so với LP-rolling": "LP+reserve 10% so với LP",
         "LP-rolling so với LP-basic": "LP cải tiến so với LP cơ bản"}
order = list(label)
sch = bt[bt.comparison.isin(order)].copy(); sch["_o"] = sch.comparison.map(order.index)
rows17 = []
for _, r in sch.sort_values("_o", kind="stable").iterrows():
    unit, d = ("%", 2) if r.metric.startswith("%") else (" kWh", 1)
    v = lambda x: vn(x, 2) if 0 < abs(x) < 0.05 else vn(x, d)
    lab = label[r.comparison] + ((": tiết kiệm" if "chi phí" in r.metric else ": giảm thiếu") if "reserve" in r.comparison or "LP-basic" in r.comparison else "")
    rows17.append([lab, r.config.replace(f"{C.TARIFF}, ", ""), f"{v(r.estimate)}{unit}", f"{v(r.CI95_low)} – {v(r.CI95_high)}{unit}",
                   str(int(r.days_differ)), r.significant_95.capitalize()])
retable("Bảng 17.", ["Kết luận được kiểm định (“giảm thiếu” = kWh thiếu giảm được)", "Cấu hình", "Ước lượng", "KTC 95%",
                     "Số ngày khác nhau", "Có ý nghĩa?"], rows17)
set_par(["Các kết luận chính đều có ý nghĩa thống kê", "Kết luận vững nhất ở khoảng kiểm thử chính"],
        f"Kết luận vững nhất ở khoảng kiểm thử chính là LP tiết kiệm chi phí so với sạc không điều khiển ({vn(sav, 1)}%, KTC "
        f"{vn(bs.CI95_low, 1)} – {vn(bs.CI95_high, 1)}%) và LLF sạc thiếu ít hơn LP khi chỉ có thông tin dự báo. Dự báo nhu cầu "
        f"từng xe giảm kWh thiếu của LP {pred_sig_txt} (ở 40 kW: {vn(red.estimate)}%, KTC {vn(red.CI95_low)} – {vn(red.CI95_high)}%). "
        f"{lb_txt} Dự báo số xe đến có tác dụng có ý nghĩa {sig_txt(sig)}; ở các mức còn lại kết quả chỉ khác nhau trong vài ngày "
        f"nên không đủ bằng chứng. {pf_txt} {res_long}")
set_par("Giới hạn: bootstrap",
        f"Giới hạn: bootstrap khối giữ được phụ thuộc giữa các ngày liền nhau (xe đỗ qua đêm, chu kỳ tuần), nhưng 40 ngày chỉ "
        f"tương đương khoảng {int(np.ceil(40 / C.BOOT_BLOCK_DAYS))} khối nên KTC còn rộng; mục 5.11 lặp lại toàn bộ trên nhiều cửa sổ."
        + (f" Với LP+forecast, chỉ {int(fc_sig.days_differ.min())}–{int(fc_sig.days_differ.max())} ngày có kết quả khác LP-rolling nên "
           "KTC kém chắc chắn hơn; cột “Số ngày khác nhau” giúp nhận ra các trường hợp này." if len(fc_sig) else ""))

# ------------------------------------------------------------------ chương 4: dự báo (không phụ thuộc giá điện)
fmx = pd.read_csv(R / "forecast_metrics.csv").set_index(["target", "model"])
bpar = json.loads((R / "forecast_best_params.json").read_text(encoding="utf-8"))
dmx = pd.read_csv(R / "stats_forecast_dm.csv")
learned = ["Ridge", "DecisionTree", "RandomForest", "MLP"]
fv = lambda y, m, c: float(fmx.loc[(y, m), c])
i = find(els, "N: MAE", kind="t")
els[i] = fill_rows(els[i], [[m] + sum([[vn(fv(y, m, "MAE"), 3), vn(fv(y, m, "RMSE"), 3), vn(fv(y, m, "improve_vs_SN24_%"), 1) + "%"]
                                     for y in ("N", "L")], []) for m in [cells(r)[0] for r in rows_of(els[i])[1:]]])
def ptxt(y, m):
    p_ = bpar[f"{y}/{m}"]
    if m == "MLP":
        return "best_epochs=" + ",".join(str(e) for e in p_["best_epochs"])
    return "; ".join(f"{k.replace('m__', '')}={'None' if v is None else v}" for k, v in p_.items())
i = find(els, "Siêu tham số tốt nhất cho N", kind="t")
els[i] = fill_rows(els[i], [[m, ptxt("N", m), ptxt("L", m)] for m in [cells(r)[0] for r in rows_of(els[i])[1:]]])
short = {"MLP": "MLP", "RandomForest": "RF", "SeasonalNaive_24h": "SN24", "SeasonalNaive_168h": "SN168"}
full = {"MLP": "MLP", "RandomForest": "Random Forest"}
rows16 = []
for _, r in dmx.iterrows():
    b_ = B(f"{r.model_A} so với {r.model_B}", f"{r.target}, tập kiểm thử")
    rows16.append([r.target, f"{short[r.model_A]} so với {short[r.model_B]}", vn(r.MAE_A, 3), vn(r.MAE_B, 3), vn(r.DM_HLN_stat, 2),
                   "< 0,001" if r.p_value < 0.001 else vn(r.p_value, 3), f"{vn(b_.estimate, 1)}% ({vn(b_.CI95_low, 1)} – {vn(b_.CI95_high, 1)}%)"])
i = find(els, "% giảm MAE của A", kind="t")
els[i] = fill_rows(els[i], rows16)
best = {y: min(learned, key=lambda m: fv(y, m, "MAE")) for y in ("N", "L")}
pb = dmx[dmx.model_B.str.startswith("SeasonalNaive")].p_value.max()
ple = "< 0,001" if pb < 0.001 else "≤ " + vn(pb, 3)
def pair_txt(y):
    r = dmx[(dmx.target == y) & ~dmx.model_B.str.startswith("SeasonalNaive")].iloc[0]
    b_ = B(f"{r.model_A} so với {r.model_B}", f"{y}, tập kiểm thử")
    if b_.significant_95 == "có" and r.p_value < 0.05:
        return f"với {y}, {full[r.model_A]} tốt hơn {full[r.model_B]} {vn(b_.estimate, 1)}% và khác biệt có ý nghĩa", r, b_
    return f"với {y}, {full[r.model_A]} và {full[r.model_B]} không phân biệt được", r, b_
(tN, rN, bN_), (tL, rL, bL_) = pair_txt("N"), pair_txt("L")
set_par("tốt nhất cho N (MAE",
        f"Dự báo: {best['N']} tốt nhất cho N (MAE {vn(fv('N', best['N'], 'MAE'), 3)} xe/giờ, tốt hơn Seasonal Naive 24h "
        f"{vn(fv('N', best['N'], 'improve_vs_SN24_%'), 1)}%), {full.get(best['L'], best['L'])} tốt nhất cho L (MAE "
        f"{vn(fv('L', best['L'], 'MAE'), 2)} kW, tốt hơn {vn(fv('L', best['L'], 'improve_vs_SN24_%'), 1)}%). Kiểm định Diebold–Mariano "
        f"xác nhận cả hai tốt hơn baseline (p {ple}); {tN}, {tL}.")
imp = [fv(y, m, "improve_vs_SN24_%") for y in ("N", "L") for m in learned]
gapNL = abs(fv("N", "MLP", "MAE") - fv("N", "RandomForest", "MAE"))
set_par("Các mô hình học được (Ridge",
        f"Các mô hình học được (Ridge, cây, Random Forest, MLP) đều tốt hơn baseline Seasonal Naive 24h từ {vn(min(imp))}% đến "
        f"{vn(max(imp))}%. MLP và Random Forest chênh nhau rất ít (MAE ≈ {vn(gapNL, 2)}). Kiểm định ở mục 5.10 cho thấy {tN}; {tL}.")
set_par("Mô hình tốt nhất của mỗi đại lượng",
        f"Mô hình tốt nhất của mỗi đại lượng tốt hơn cả hai baseline Seasonal Naive với p {ple}. "
        + (f"Với N, {full[rN.model_A]} tốt hơn {full[rN.model_B]} {vn(bN_.estimate, 1)}% và khác biệt có ý nghĩa (p = {vn(rN.p_value, 3)}; KTC "
           f"{vn(bN_.CI95_low, 1)} – {vn(bN_.CI95_high, 1)}%), dù rất nhỏ. " if "có ý nghĩa" in tN else
           f"Với N, {full[rN.model_A]} và {full[rN.model_B]} không phân biệt được (p = {vn(rN.p_value, 3)}). ")
        + (f"Với L, {full[rL.model_A]} tốt hơn {full[rL.model_B]} {vn(bL_.estimate, 1)}% (p = {vn(rL.p_value, 3)})." if "có ý nghĩa" in tL else
           f"Với L, {full[rL.model_A]} và {full[rL.model_B]} không phân biệt được (p = {vn(rL.p_value, 3)})."))

# ------------------------------------------------------------------ 5.12 nhận xét
s0 = find(els, "Nhận xét", find(els, "5.10. Kiểm định thống kê"))
set_par(["LP-rolling gần như tối ưu khi có thông tin đúng", "LP-rolling gần tối ưu nhưng", "LP-rolling gần tối ưu về năng lượng"],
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
set_par(["Khung giờ mới làm giảm tiềm năng tiết kiệm", "Phí công suất đỉnh là phần tiết kiệm lớn nhất"],
        f"**Phí công suất đỉnh là phần tiết kiệm lớn nhất.** Giới hạn trạm ở 40 kW cắt {vn(ccut)}% phí công suất đỉnh, vốn chiếm "
        f"{vn(dshare)}% hóa đơn khi sạc không điều khiển; mọi chiến lược có giới hạn đều đạt được phần này. Đưa phí đỉnh vào hàm "
        f"mục tiêu giúp LP-rolling cắt {vn(dcut)}%, {e_txt}; mùa đông chênh lệch giá theo giờ thấp nên dời tải gần như không đem "
        "lại gì, còn mùa hè xem mục 5.11.", s0)
set_par("Dự báo số xe đến chỉ có giá trị trong một số điều kiện",
        f"**Dự báo số xe đến chỉ có giá trị trong một số điều kiện.** {res_short} (dự phòng bật/tắt theo ngưỡng 3 xe/giờ). "
        f"LP+forecast bù được một phần khoảng cách tới tối ưu biết trước khi P_max chặt ({sig_txt(sig)}), nhưng "
        + ("không cần khi P_max ≥ 35 kW vì LP đã tối ưu." if opt_hi else "không bù được phần LP còn thiếu ở 35–40 kW."), s0)
set_par("P_max dưới 30 kW là không đủ",
        f"**P_max dưới 30 kW là không đủ** cho lượng xe của giai đoạn kiểm thử: ở 20–25 kW, mọi chiến lược có giới hạn đều thiếu từ "
        f"{vn(min(low))} đến {vn(max(low))} kWh. Chỉ số % tiết kiệm của FCFS-Capped ở P_max thấp trông cao chỉ vì nó cấp ít năng "
        "lượng hơn — cần đọc kèm % năng lượng đáp ứng và chi phí trung bình mỗi kWh.", s0)

# ------------------------------------------------------------------ chương 6–8, phụ lục
i = find(els, "Mở rộng dữ liệu 12 tháng", kind="t")
if "Biểu giá khớp dữ liệu" not in ptext(els[i]):
    rs = rows_of(els[i]); last = rs[-1]
    n0 = int(ptext(re.findall(r'<w:tc>.*?</w:tc>', last, re.S)[0]))
    els[i] = els[i].replace(last, last + shade(set_row(last, [str(n0 + 1), "Biểu giá khớp dữ liệu",
        "Thay biểu giá Việt Nam bằng SCE TOU-EV-4 (biểu giá nhóm ACN dùng với dữ liệu Caltech), đơn vị USD; cộng phí công suất "
        "đỉnh vào chi phí; bỏ phần so sánh khung giờ Việt Nam; đổi hệ số phạt LP sang USD; chạy lại toàn bộ",
        "config.py, scheduling.py, stats_tests.py, backtest.py, make_demo_page.py"]), (len(rs) - 1) % 2 == 1))
i = find(els, "Mở rộng dữ liệu 12 tháng", kind="t")
note = " (đã thay bằng biểu giá SCE TOU-EV-4, xem dòng “Biểu giá khớp dữ liệu”)"
for r in rows_of(els[i])[1:]:
    c = cells(r)
    if ("QĐ" in c[2] or "hạ áp" in c[2]) and note not in c[2]:
        els[i] = els[i].replace(r, set_row(r, [c[0], c[1], c[2] + note, c[3]]), 1)
set_par(["Áp dụng biểu giá Việt Nam", "Biểu giá SCE TOU-EV-4 là biểu giá"],
        "Biểu giá SCE TOU-EV-4 là biểu giá nhóm ACN dùng với dữ liệu; Caltech thực tế mua điện của Pasadena Water and Power nhưng "
        "chưa tìm được biểu giá 2018–2019 của hãng này. Phí công suất đỉnh phân bổ theo ngày (tháng không trọn chỉ tính phần có "
        "mặt); trong LP, phí này được xấp xỉ bằng đơn giá chia cho số ngày còn lại của tháng nên LP không biết trước đỉnh của cả "
        "tháng; giá chưa gồm thuế và các khoản phí khác; khoảng kiểm thử chính thuộc mùa đông, mùa hè chỉ có ở kiểm thử nhiều giai "
        "đoạn (mục 5.11).")
drop(["python run_03_schedule.py --tariff TT16_cu", "python run_03_schedule.py --tariff QD2892_trung_ap"])
i = find(els, "DATA_START / DATA_END", kind="t")
newv = {"BIG_M, EPS_EARLY": ["10 $/kWh; 0,00001 $/kWh mỗi bước", None],
        "TARIFF": [C.TARIFF, f"{TF['name']}: giá theo giờ và mùa, phí công suất đỉnh ${vn(TF['demand_charge'], 2)}/kW/tháng"],
        "BIG_M_FORECAST": ["1 $/kWh", None],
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
