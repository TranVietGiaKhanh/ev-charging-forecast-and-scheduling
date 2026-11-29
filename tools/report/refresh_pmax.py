"""Mục 5.12: độ nhạy theo công suất trạm P_max (chi phí và chất lượng phục vụ), từ results/pmax_sweep.csv (run_06_pmax_sweep.py).
Chạy SAU refresh_backtest.py (script đó xóa và dựng lại mục 5.11 tới tiêu đề "Nhận xét", kéo theo cả mục này).
Chạy được nhiều lần:  python refresh_pmax.py <thư mục dự án> <thư mục unpacked>"""
import re
import shutil
import struct
import sys
from pathlib import Path
import pandas as pd
from docx_tools import *

ROOT, U = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(ROOT))
from src import config as C

DOC, RELS = U / "word" / "document.xml", U / "word" / "_rels" / "document.xml.rels"
head, els, tail = split_body(DOC.read_text(encoding="utf-8"))
vn = lambda x, d=0: f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
HEAD = "5.12. Độ nhạy theo công suất trạm"
def set_if(key, s):
    try:
        i = find(els, key)
    except KeyError:
        print(f"  set_if: không thấy đoạn \"{key[:50]}\"")
        return None
    els[i] = para(els[i], s); return i

# ------------------------------------------------------------------ dựng lại mục (xóa bản cũ nếu chạy lại riêng script này)
if any(HEAD in ptext(e) for e in els if 'w:val="TOC' not in e):
    a = find(els, HEAD)
    del els[a:find(els, "Nhận xét", a)]
i_nx = find(els, "Nhận xét", find(els, "5.11. Kiểm thử nhiều giai đoạn"))
els[i_nx] = para(els[i_nx], "5.14. Nhận xét")
for key, cap in [("Danh sách công việc đã thực hiện", "Bảng 24. Danh sách công việc đã thực hiện"),
                 ("Tham số trong src/config.py", "Bảng 25. Tham số trong src/config.py")]:
    i = next(j for j, e in enumerate(els) if 'w:val="TOC' not in e and ptext(e).startswith("Bảng") and key in ptext(e))
    els[i] = para(els[i], cap)

T_body, T_cap = els[find(els, "Mục 5.5 cho thấy")], els[find(els, "Bảng 15. LP-rolling có và không")]
T_h2, T_fig = els[find(els, "5.9. Giá trị của dự báo")], next(e for e in els if 'name="schedule_tradeoff.png"' in e)
T_tbl = els[find(els, "Tối ưu: thiếu", kind="t")]
T_spacer = els[find(els, "Bảng 15. LP-rolling có và không") + 2]
P, CAP = (lambda s: para(T_body, s)), (lambda s: para(T_cap, s))

# ------------------------------------------------------------------ hình mới: thêm quan hệ ảnh và chép file vào word/media
rels = RELS.read_text(encoding="utf-8")
def figure(name, title, k):
    global rels
    rid = f"rIdPmax{k}"
    if f'Id="{rid}"' not in rels:
        rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/'
                            f'officeDocument/2006/relationships/image" Target="media/{name}"/></Relationships>')
    src = ROOT / "figures" / name
    shutil.copy(src, U / "word" / "media" / name)
    w, h = struct.unpack(">II", src.read_bytes()[16:24])
    cx = int(re.search(r'<wp:extent cx="(\d+)"', T_fig).group(1)); cy = round(cx * h / w)
    d = re.sub(r' wp14:(anchorId|editId)="[^"]*"', "", strip_ids(T_fig))
    d = re.sub(r'(<wp:extent cx="\d+" cy=")\d+(")', rf'\g<1>{cy}\2', re.sub(r'(<a:ext cx="\d+" cy=")\d+(")', rf'\g<1>{cy}\2', d))
    d = re.sub(r'<wp:docPr id="\d+" name="[^"]*" descr="[^"]*" title="[^"]*"/>',
               f'<wp:docPr id="{900000 + k}" name="{name}" descr="{esc(title)}" title="{esc(title)}"/>', d)
    return re.sub(r'r:embed="[^"]+"', f'r:embed="{rid}"', d)


# ------------------------------------------------------------------ số liệu
d = pd.read_csv(ROOT / "results" / "pmax_sweep.csv")
bm = pd.read_csv(ROOT / "results" / "pmax_bigm_check.csv")
v = lambda info, pol, p, c: float(d[(d["info"] == info) & (d.policy == pol) & (d.p_max_kW == p)][c].iloc[0])
col = lambda info, pol, c: d[(d["info"] == info) & (d.policy == pol)].set_index("p_max_kW")[c]
ps = sorted(d.p_max_kW.unique()); p0, p1 = ps[0], ps[-1]
p40 = C.P_MAX_KW
unc, unc_pk = v("oracle", "FCFS-Uncontrolled", p0, "total_cost_USD"), v("oracle", "FCFS-Uncontrolled", p0, "peak_load_kW")
rr = lambda s, d_=0: vn(min(s), d_) if round(min(s), d_) == round(max(s), d_) else f"{vn(min(s), d_)}–{vn(max(s), d_)}"
usd = lambda x: "$" + vn(x)
# oracle: từ mức nào LP-rolling không còn chạm giới hạn (tự chọn đỉnh)
lpk = col("oracle", "LP-rolling", "peak_load_kW")
free = [p for p in ps if lpk[p] < p - 0.5]
pf = free[0]
lp_hi = col("oracle", "LP-rolling", "total_cost_USD")[free]
cap_hi = col("oracle", "FCFS-Capped", "total_cost_USD")
p_unc = min(p for p in ps if cap_hi[p] >= unc - 0.5)
ctrl = ["FCFS-Capped", "EDF", "LLF", "LP-basic", "LP-rolling"]
spread = max(100 * (max(v("oracle", q, p, "total_cost_USD") for q in ctrl) / min(v("oracle", q, p, "total_cost_USD") for q in ctrl) - 1)
             for p in ps if p <= p40)
off_c, off_pk = v("oracle", "Offline-optimal", p40, "total_cost_USD"), v("oracle", "Offline-optimal", p40, "peak_load_kW")
# kịch bản predicted / declared ở các mức LP-rolling không chạm giới hạn
pu = col("predicted", "LP-rolling", "unmet_energy_kWh")[free]
pfull = col("predicted", "LP-rolling", "pct_sessions_fully_charged")[free]
du = col("declared", "LP-rolling", "unmet_energy_kWh")[free]
p_llf0 = min(p for p in ps if all(col(i, q, "unmet_energy_kWh")[p:].max() < 5 for i in ("declared", "predicted") for q in ("LLF", "EDF")))
e_gap = v("predicted", "LLF", p1, "energy_cost_USD") - v("predicted", "LP-rolling", p1, "energy_cost_USD")
sav_hi = 100 * (1 - v("predicted", "LP-rolling", p1, "total_cost_USD") / v("predicted", "LLF", p1, "total_cost_USD"))
bmw = bm.pivot_table(index=["info", "p_max_kW"], columns="BIG_M", values="unmet_energy_kWh")
M0, M1 = sorted(bm.BIG_M.unique())
dM = (bmw[M1] - bmw[M0]).abs().max()
# đỉnh LP tự chọn: bật/tắt mục tiêu đỉnh (run_06), mục tiêu = alpha x L dự báo lớn nhất, và điều LP "tin" ở từng kịch bản
pk = pd.read_csv(ROOT / "results" / "pmax_peak_check.csv")
pk_p = float(pk.p_max_kW.iloc[0])
pkv = lambda info, a, c: float(pk[(pk["info"] == info) & ((pk.peak_alpha > 0) == bool(a))][c].iloc[0])
from src import scheduling as S
from src import timeaxis as T
from run_06_pmax_sweep import load_inputs
sim, dflt, fcN = load_inputs()
Lw = fcN["L"][(fcN.index >= T.utc(C.SIM_START)) & (fcN.index < T.utc(C.SIM_END))]
target = (C.LP_PEAK_ALPHA or 0) * float(Lw.max())
belief = {}
for info in ("declared", "predicted"):
    Pb = S.Problem(sim, info, dflt)
    belief[info] = (Pb.E_hat.sum() / Pb.E.sum(), 100 * (Pb.end_hat < Pb.end).mean())   # gấp mấy lần kWh thật, % rời sớm hơn

# ------------------------------------------------------------------ mục 5.12
T_figcap = els[els.index(T_fig) + 1]
FC = lambda s: para(T_figcap, s)
rows = [[vn(p)] + [f"{usd(v('oracle', q, p, 'total_cost_USD'))} / {vn(v('oracle', q, p, 'pct_sessions_fully_charged'), 1)}%"
                   for q in ["FCFS-Capped", "LLF", "LP-basic", "LP-rolling"]]
        + [f"{usd(v('predicted', q, p, 'total_cost_USD'))} / {vn(v('predicted', q, p, 'pct_sessions_fully_charged'), 1)}%"
           for q in ["LLF", "LP-rolling"]] for p in ps]
tbl = table(T_tbl, ["P_max (kW)", "FCFS-Capped", "LLF", "LP-basic", "LP-rolling", "LLF (predicted)", "LP-rolling (predicted)"], rows)
sav_txt = rr(100 * (1 - lp_hi / unc), 1)


# ------------------------------------------------------------------ các thí nghiệm với hàm mục tiêu LP (run_07_lp_ablation.py)
ab = pd.read_csv(ROOT / "results" / "lp_ablation.csv")
ah = float(ab.p_max_kW.max())
abv = lambda e, var, info, p, c: float(ab[(ab.experiment == e) & (ab.variant == var) & (ab["info"] == info) & (ab.p_max_kW == p)][c].iloc[0])
OBJV = list(ab[ab.experiment == "objective"].variant.drop_duplicates())
o_ = lambda var, info, c: abv("objective", var, info, ah, c)
t21 = table(T_tbl, ["Hàm mục tiêu LP", "oracle: chi phí", "oracle: đỉnh (kW)", "oracle: tiền điện năng", "predicted: chi phí",
                    "predicted: thiếu (kWh)", "predicted: % xe sạc đủ"],
            [[var, usd(o_(var, "oracle", "total_cost_USD")), vn(o_(var, "oracle", "peak_load_kW"), 1),
              usd(o_(var, "oracle", "energy_cost_USD")), usd(o_(var, "predicted", "total_cost_USD")),
              vn(o_(var, "predicted", "unmet_energy_kWh")), vn(o_(var, "predicted", "pct_sessions_fully_charged"), 1) + "%"] for var in OBJV])
e_rng = [o_(var, "oracle", "energy_cost_USD") for var in OBJV]
bmg = ab[ab.experiment == "big_m"].groupby(["info", "p_max_kW"]).agg(c=("total_cost_USD", lambda s: s.max() - s.min()),
                                                                       u=("unmet_energy_kWh", lambda s: s.max() - s.min()))
bm_lo, bm_hi = ab[ab.experiment == "big_m"].BIG_M.min(), ab[ab.experiment == "big_m"].BIG_M.max()
bu_k = bmg.u.idxmax()                                       # cấu hình có kWh thiếu lệch nhiều nhất theo BIG_M
bu_s = ab[(ab.experiment == "big_m") & (ab["info"] == bu_k[0]) & (ab.p_max_kW == bu_k[1])].sort_values("BIG_M").unmet_energy_kWh
bu_mono = bu_s.is_monotonic_decreasing
hz = ab[ab.experiment == "horizon"]
hz_long = hz[hz.horizon_h >= 12].groupby(["info", "p_max_kW"]).agg(c=("total_cost_USD", lambda s: s.max() - s.min()),
                                                                     u=("unmet_energy_kWh", lambda s: s.max() - s.min()))
h_ = lambda h, info, c: float(hz[(hz.horizon_h == h) & (hz["info"] == info) & (hz.p_max_kW == ah)][c].iloc[0])
ptg = ab[ab.experiment == "peak_target"]
pt_obj = ptg.groupby("variant", sort=False).objective_USD.sum()
pt_ = lambda var, c: abv("peak_target", var, "oracle", ah, c)
cur, best_pt = "0,8 × tải dự báo (hiện tại)", pt_obj.idxmin()
# ------------------------------------------------------------------ lặp phép quét trên 18 cửa sổ (run_06_pmax_sweep.py --windows)
wd = pd.read_csv(ROOT / "results" / "pmax_sweep_windows.csv")
SUMMER = next(s["months"] for s in C.TARIFFS[C.TARIFF]["seasons"] if 7 in s["months"])
WEND = dict(C.BACKTEST_WINDOWS)
is_sum = {a: any(m in SUMMER for m in pd.date_range(a, pd.Timestamp(b) - pd.Timedelta(days=1)).month) for a, b in WEND.items()}
wlo, whi = float(wd.p_max_kW.min()), float(wd.p_max_kW.max())
wv = lambda w, info, pol, p, c: float(wd[(wd.window == w) & (wd["info"] == info) & (wd.policy == pol) & (wd.p_max_kW == p)][c].iloc[0])
WS = [w for w in WEND if is_sum[w]]; WN = [w for w in WEND if not is_sum[w]]
sav_w = lambda ws, pol="LP-rolling", p=whi: [wv(w, "oracle", pol, p, "cost_saving_vs_uncontrolled_%") for w in ws]
full_w = lambda ws, pol: [wv(w, "predicted", pol, whi, "pct_sessions_fully_charged") for w in ws]
lp_worse = sum(wv(w, "predicted", "LP-rolling", whi, "pct_sessions_fully_charged") < wv(w, "predicted", "LLF", whi, "pct_sessions_fully_charged")
               for w in WEND)
dfm = lambda a: pd.Timestamp(a).strftime("%d/%m/%y")
t_w = table(T_tbl, ["Cửa sổ", f"LP-rolling, {vn(wlo)} kW", f"LP-rolling, {vn(whi)} kW", f"LP-basic, {vn(whi)} kW",
                    f"LLF, {vn(whi)} kW", f"LP-rolling: % xe sạc đủ ({vn(whi)} kW)", f"LLF: % xe sạc đủ ({vn(whi)} kW)"],
            [[f"{dfm(w)} – {dfm(pd.Timestamp(WEND[w]) - pd.Timedelta(days=1))}" + ("*" if is_sum[w] else "")]
             + [vn(wv(w, "oracle", pol, p, "cost_saving_vs_uncontrolled_%"), 1) + "%"
                for pol, p in (("LP-rolling", wlo), ("LP-rolling", whi), ("LP-basic", whi), ("LLF", whi))]
             + [vn(wv(w, "predicted", pol, whi, "pct_sessions_fully_charged"), 1) + "%" for pol in ("LP-rolling", "LLF")]
             for w in WEND])
win_sec = [
    P(f"**Lặp trên {len(WEND)} cửa sổ** (run_06_pmax_sweep.py --windows; P_max {', '.join(vn(p) for p in sorted(wd.p_max_kW.unique()))} "
      "kW; kịch bản oracle và predicted; dùng lại dự báo và phân vị mà mục 5.11 đã chọn cho từng cửa sổ, các mức trùng cho đúng "
      f"số của mục 5.11). Kết luận “LP rẻ hơn khi giới hạn lỏng” chỉ đúng ngoài mùa hè: ở {vn(whi)} kW, LP-rolling tiết kiệm "
      f"{rr(sav_w(WN), 1)}% so với sạc không điều khiển ở {len(WN)} cửa sổ ngoài mùa hè, nhưng chỉ {rr(sav_w(WS), 1)}% ở {len(WS)} "
      "cửa sổ có ngày mùa hè. Mùa hè LP tắt phí đỉnh trong hàm mục tiêu (tham số chọn trên hè 2018, mục 5.11), "
      f"nên khi không bị giới hạn nó dùng hết công suất như LP-basic ({rr(sav_w(WS, 'LP-basic'), 1)}%); khi đó chính giới hạn công "
      f"suất mới giữ phí đỉnh (ở {vn(wlo)} kW mùa hè LP tiết kiệm {rr(sav_w(WS, 'LP-rolling', wlo), 1)}%). Về chất lượng phục vụ, "
      f"kết quả của khoảng kiểm thử chính lặp lại ở mọi giai đoạn: với thông tin dự báo, ở {vn(whi)} kW LP-rolling chỉ sạc đủ "
      f"{rr(full_w(WEND, 'LP-rolling'), 1)}% số xe, thấp hơn LLF ({rr(full_w(WEND, 'LLF'), 1)}%) ở {lp_worse}/{len(WEND)} cửa sổ."),
    CAP(f"Bảng 21. Lặp phép quét trên {len(WEND)} cửa sổ: % tiết kiệm so với sạc không điều khiển (kịch bản oracle) và % xe sạc đủ "
        "trước giờ rời (kịch bản predicted); * = có ngày mùa hè"), t_w, T_spacer,
]
ab_sec = [
    P(f"**Thành phần nào của hàm mục tiêu tạo ra kết quả** (run_07_lp_ablation.py, khoảng kiểm thử chính, {vn(ah)} kW để giới "
      "hạn không che mất tác dụng). Bảng 22 bật lần lượt từng thành phần. Chỉ tối thiểu tiền điện năng (= LP-basic) gần như không "
      f"tiết kiệm gì so với sạc không điều khiển ({usd(o_(OBJV[0], 'oracle', 'total_cost_USD'))} so với {usd(unc)}); chỉ tối thiểu "
      f"công suất đỉnh đã cho {usd(o_(OBJV[1], 'oracle', 'total_cost_USD'))}, gần bằng cả hai cộng lại "
      f"({usd(o_(OBJV[2], 'oracle', 'total_cost_USD'))}). Tiền điện năng chỉ dao động {usd(min(e_rng))}–{usd(max(e_rng))} giữa các "
      "phương án: ở khoảng kiểm thử (mùa đông) gần như toàn bộ phần tiết kiệm đến từ phí công suất đỉnh. Khi chỉ có ước lượng, "
      f"ghép điện năng với đỉnh làm kWh thiếu tăng lên {vn(o_(OBJV[2], 'predicted', 'unmet_energy_kWh'))} kWh; khoảng đệm là phần sửa "
      f"chính ({vn(o_(OBJV[3], 'predicted', 'unmet_energy_kWh'))} kWh), dự báo giảm thêm một ít "
      f"({vn(o_(OBJV[4], 'predicted', 'unmet_energy_kWh'))} kWh) nhưng làm chi phí oracle tăng."),
    CAP(f"Bảng 22. Tác dụng của từng thành phần trong hàm mục tiêu LP-rolling (khoảng kiểm thử chính, P_max = {vn(ah)} kW)"), t21, T_spacer,
    P(f"**Mức phạt kWh thiếu và tầm nhìn.** Đổi BIG_M từ {vn(bm_lo)} đến {vn(bm_hi)} $/kWh (P_max 30, 40, {vn(ah)} kW; oracle và "
      f"predicted) chỉ làm chi phí lệch tối đa {usd(bmg.c.max())}; kWh thiếu lệch nhiều nhất {vn(bmg.u.max(), 1)} kWh ở {bu_k[0]} "
      f"{vn(bu_k[1])} kW, trên tổng khoảng {vn(bu_s.mean())} kWh thiếu"
      + ("" if bu_mono else " và không giảm đều khi tăng mức phạt") + ": ngay cả "
      f"{vn(bm_lo)} $/kWh vẫn lớn hơn mọi giá điện, nên mức phạt không phải là thứ quyết định việc sạc đủ. LP-rolling đã là điều "
      "khiển dự báo (MPC): mỗi 15 phút lập lại kế hoạch với trạng thái mới; đổi tầm nhìn chỉ là đổi tham số. Tầm nhìn 12, 24 hay "
      f"48 giờ cho kết quả " + ("giống hệt" if hz_long.c.max() < 0.5 and hz_long.u.max() < 0.05 else
                              f"gần như giống hệt (chênh tối đa {usd(hz_long.c.max())} và {vn(hz_long.u.max(), 1)} kWh)") + " vì hầu hết xe đỗ "
      f"dưới 12 giờ. Tầm nhìn 4 giờ làm LP sạc sớm hơn: ở predicted {vn(ah)} kW kWh thiếu giảm từ "
      f"{vn(h_(24, 'predicted', 'unmet_energy_kWh'))} xuống {vn(h_(4, 'predicted', 'unmet_energy_kWh'))} nhưng chi phí tăng từ "
      f"{usd(h_(24, 'predicted', 'total_cost_USD'))} lên {usd(h_(4, 'predicted', 'total_cost_USD'))}."),
    P(f"**Mục tiêu đỉnh lấy từ đâu.** Thay tải dự báo (tải khi sạc không điều khiển) bằng tải nếu mỗi xe sạc đều trong thời gian "
      "đỗ, tính từ kWh xe đến thực tế (tức là cận trên của mọi dự báo năng lượng), cũng không tốt hơn: tổng mục tiêu (hóa đơn + "
      f"{vn(C.BIG_M)} $/kWh thiếu, cộng 3 kịch bản × {vn(p40)} và {vn(ah)} kW) là " +
      "; ".join(f"{var}: {usd(val)}" for var, val in pt_obj.items()) +
      f". Ở oracle {vn(ah)} kW, mục tiêu theo năng lượng đẩy đỉnh lên {vn(pt_('năng lượng thực tế, d trung vị', 'peak_load_kW'), 1)} "
      f"kW. Mục tiêu đỉnh dù lấy từ đâu cũng chỉ là một khoảng công suất miễn phí: càng cao thì xe càng ít thiếu nhưng phí đỉnh càng "
      "cao; thông tin dự báo trong nó gần như không đóng góp gì. Các thí nghiệm này đều chỉ ra cùng một đánh đổi: mục tiêu đỉnh, "
      "khoảng đệm và tầm nhìn ngắn giảm kWh thiếu bằng cách bắt LP sạc sớm hơn, trả bằng đỉnh cao hơn."),
]
# ------------------------------------------------------------------ mục 5.13: Hybrid LP + LLF
th = pd.read_csv(ROOT / "results" / "tune_hybrid.csv").groupby("policy")[["cost", "unmet", "objective"]].sum()
tfp = sorted(pd.read_csv(ROOT / "results" / "tune_lp_forecast.csv").p_max.unique())
tsu = pd.read_csv(ROOT / "results" / "tune_lp_summer.csv")
tsh = pd.read_csv(ROOT / "results" / "tune_lp_summer_hybrid.csv")
s_pm = [vn(p) for p in sorted(tsu.p_max.unique())]
s_pm = ", ".join(s_pm[:-1]) + " và " + s_pm[-1]
def s_trade(tt):
    """(hóa đơn giảm, kWh thiếu tăng) khi bật phí đỉnh mùa hè, với mức phạt đã chọn, cộng mọi cấu hình kiểm định."""
    g_ = tt[tt.penalty == C.LP_LATE_PENALTY["Mùa hè"]].groupby("demand")[["cost", "unmet"]].sum()
    return g_.loc[False, "cost"] - g_.loc[True, "cost"], g_.loc[True, "unmet"] - g_.loc[False, "unmet"]
bsx, btx = pd.read_csv(ROOT / "results" / "stats_bootstrap.csv"), pd.read_csv(ROOT / "results" / "stats_backtest.csv")
pick = lambda dd, comp, cfg, met: dd[(dd.comparison == comp) & dd.config.str.contains(cfg, regex=False) & dd.metric.str.contains(met)].iloc[0]
hb_u, hb_c = pick(bsx, "LP-hybrid so với LP-rolling", "predicted, 40", "thiếu"), pick(bsx, "LP-hybrid so với LP-rolling", "predicted, 40", "chi phí")
hb_l = pick(bsx, "LLF so với LP-hybrid", "predicted, 40", "thiếu")
pb_u, pb_c = pick(btx, "LP-hybrid so với LP-rolling", "predicted, 40", "thiếu"), pick(btx, "LP-hybrid so với LP-rolling", "predicted, 40", "chi phí")
pb_l = pick(btx, "LLF so với LP-hybrid", "predicted, 40", "thiếu")
sig = lambda r: "có ý nghĩa thống kê" if r.significant_95 == "có" else "không có ý nghĩa thống kê"
kt = lambda r, u, s=1: f"KTC {vn(min(s * r.CI95_low, s * r.CI95_high), 1)} – {vn(max(s * r.CI95_low, s * r.CI95_high), 1)}{u}"
HP = [p for p in (30.0, 40.0, 60.0, 80.0, 120.0) if p in ps]
t23 = table(T_tbl, ["P_max (kW)", "predicted: thiếu, LP → Hybrid (kWh)", "LLF: thiếu (kWh)", "predicted: % xe sạc đủ, LP → Hybrid",
                    "LLF: % xe sạc đủ", "predicted: chi phí, LP → Hybrid", "LLF: chi phí"],
            [[vn(p), f"{vn(v('predicted', 'LP-rolling', p, 'unmet_energy_kWh'))} → {vn(v('predicted', 'LP-hybrid', p, 'unmet_energy_kWh'))}",
              vn(v("predicted", "LLF", p, "unmet_energy_kWh")),
              f"{vn(v('predicted', 'LP-rolling', p, 'pct_sessions_fully_charged'), 1)}% → {vn(v('predicted', 'LP-hybrid', p, 'pct_sessions_fully_charged'), 1)}%",
              vn(v("predicted", "LLF", p, "pct_sessions_fully_charged"), 1) + "%",
              f"{usd(v('predicted', 'LP-rolling', p, 'total_cost_USD'))} → {usd(v('predicted', 'LP-hybrid', p, 'total_cost_USD'))}",
              usd(v("predicted", "LLF", p, "total_cost_USD"))] for p in HP])
hy_hi = lambda info, c: v(info, "LP-hybrid", p1, c)
wh = wd[(wd.p_max_kW == wd.p_max_kW.max()) & (wd["info"] == "predicted")].pivot(index="window", columns="policy",
                                                                                values="pct_sessions_fully_charged")
who = wd[(wd.p_max_kW == wd.p_max_kW.max()) & (wd["info"] == "oracle") & (wd.policy == "LP-hybrid")].set_index("window")["cost_saving_vs_uncontrolled_%"]
hy_sec = [
    para(T_h2, "5.13. Hybrid LP + LLF: sạc tiếp bằng công suất đã trả"),
    P("Mục 5.12 cho thấy LP thiếu vì nó dùng ước lượng để lập kế hoạch: dừng ở lượng kWh ước lượng và dời việc sạc về gần giờ "
      "rời dự kiến, trong khi LLF cứ cấp điện cho tới khi xe thật sự đầy. Hybrid giữ nguyên kế hoạch của LP-rolling, rồi ở mỗi "
      "bước dùng phần công suất còn dư dưới đỉnh tháng đã đạt (phần phí đỉnh đã phải trả) để sạc tiếp mọi xe còn nhận điện, xe có "
      "độ trễ cho phép nhỏ trước như LLF (run_lp_policy(topup=True) trong src/scheduling.py). Bộ lập lịch chỉ đưa công suất; xe "
      "tự ngừng nhận khi đầy, giống bộ sạc thật. Cách này không có tham số mới và không làm đỉnh tháng vượt mức đã đạt, nên chỉ "
      f"tốn thêm tiền điện năng. Trên khoảng kiểm định {dfm(C.SESSION_VAL_START)}–{dfm(pd.Timestamp(C.SIM_START) - pd.Timedelta(days=1))} "
      "(tools/tune_hybrid.py; ba kịch bản × 30, 40 và 120 kW), Hybrid giảm tổng kWh thiếu từ "
      f"{vn(th.loc['LP-rolling', 'unmet'])} xuống {vn(th.loc['LP-hybrid', 'unmet'])} kWh "
      f"({vn(100 * (1 - th.loc['LP-hybrid', 'unmet'] / th.loc['LP-rolling', 'unmet']))}%), chi phí tăng "
      f"{vn(100 * (th.loc['LP-hybrid', 'cost'] / th.loc['LP-rolling', 'cost'] - 1), 2)}%, và tổng mục tiêu giảm "
      f"{vn(100 * (1 - th.loc['LP-hybrid', 'objective'] / th.loc['LP-rolling', 'objective']))}%; vì vậy Hybrid được đưa vào đánh giá."),
    CAP("Bảng 23. LP-rolling, Hybrid và LLF theo P_max (khoảng kiểm thử chính, kịch bản predicted)"), t23, T_spacer,
    P(f"**Kết quả.** Ở khoảng kiểm thử chính (predicted, {vn(p40)} kW), Hybrid giảm {vn(hb_u.estimate)} kWh thiếu so với LP-rolling "
      f"({kt(hb_u, ' kWh')}, {sig(hb_u)}), chi phí tăng {vn(-hb_c.estimate, 2)}%; khoảng cách còn lại tới LLF là "
      f"{vn(hb_l.estimate)} kWh ({kt(hb_l, ' kWh')}, {sig(hb_l)}). Gộp {len(WEND)} cửa sổ, Hybrid giảm {vn(pb_u.estimate)} kWh thiếu "
      f"({kt(pb_u, ' kWh')}, {pb_u.windows_positive} cửa sổ cùng chiều), chi phí tăng {vn(-pb_c.estimate, 1)}%; LLF vẫn thiếu ít hơn "
      f"Hybrid {vn(pb_l.estimate)} kWh ({kt(pb_l, ' kWh')}, {pb_l.windows_positive} cửa sổ). Ở giới hạn chặt (≤ {vn(p40)} kW), mọi chiến "
      "lược trả cùng phí đỉnh nên Hybrid gần như trùng LLF cả về chi phí lẫn số xe sạc đủ. Lợi thế của Hybrid nằm ở giới hạn lỏng: "
      f"ở {vn(p1)} kW, nó tốn {usd(hy_hi('predicted', 'total_cost_USD'))} so với {usd(v('predicted', 'LLF', p1, 'total_cost_USD'))} của "
      f"LLF (gần bằng LP-rolling, {usd(v('predicted', 'LP-rolling', p1, 'total_cost_USD'))}) mà sạc đủ "
      f"{vn(hy_hi('predicted', 'pct_sessions_fully_charged'), 1)}% số xe (LP-rolling "
      f"{vn(v('predicted', 'LP-rolling', p1, 'pct_sessions_fully_charged'), 1)}%, LLF {vn(v('predicted', 'LLF', p1, 'pct_sessions_fully_charged'), 1)}%). "
      f"Trên {len(WEND)} cửa sổ ở {vn(wd.p_max_kW.max())} kW, Hybrid sạc đủ {rr(wh['LP-hybrid'], 1)}% số xe "
      f"(LP-rolling {rr(wh['LP-rolling'], 1)}%, LLF {rr(wh['LLF'], 1)}%) và tiết kiệm {rr(who[WN], 1)}% so với sạc không điều khiển "
      f"ngoài mùa hè, {rr(who[WS], 1)}% ở mùa hè."),
    P("Hybrid không phải không có giá: khi biết đúng nhu cầu, việc sạc sớm hơn làm hóa đơn tăng nhẹ mà không đổi kWh thiếu "
      f"(oracle {vn(p40)} kW: {usd(v('oracle', 'LP-rolling', p40, 'total_cost_USD'))} → {usd(v('oracle', 'LP-hybrid', p40, 'total_cost_USD'))}); "
      "nó vẫn thiếu hơn LLF một ít ở giới hạn chặt, và không đổi được việc mùa hè tắt phí đỉnh. Nói cách khác, Hybrid lấy được "
      "phần lớn chất lượng phục vụ của LLF mà vẫn giữ phần quản lý phí đỉnh của LP khi giới hạn lỏng."),
    P(f"**Có nên bật phí đỉnh vào mùa hè?** Chọn lại trên hè 2018 với cả giới hạn lỏng (P_max {s_pm} kW) vẫn ra tắt, cho cả LP-rolling "
      f"lẫn Hybrid: bật phí đỉnh làm hóa đơn giảm ${vn(s_trade(tsu)[0])} (LP-rolling) và ${vn(s_trade(tsh)[0])} (Hybrid) nhưng kWh "
      f"thiếu tăng {vn(s_trade(tsu)[1])} và {vn(s_trade(tsh)[1])} kWh, tức đắt hơn theo mức phạt {vn(C.BIG_M)} $/kWh. Hè 2018 trạm "
      "rất đông nên giữ đỉnh thấp thì không đủ chỗ sạc; hè 2019 vắng hơn nhiều nên đánh đổi có thể ngược lại, nhưng điều đó chỉ thấy "
      "được bằng dữ liệu kiểm thử nên không dùng để chọn. Việc mùa hè gần như không tiết kiệm khi giới hạn lỏng vì vậy là hệ quả "
      "của mức phạt kWh thiếu và của dữ liệu kiểm định, không phải lỗi chọn tham số."),
]

sec = [
    para(T_h2, HEAD + " và chất lượng phục vụ"),
    P(f"Các mục trước chỉ xét P_max 20–40 kW, khi giới hạn trạm luôn chặn đỉnh và mọi chiến lược trả cùng một phí đỉnh. Để biết "
      "LP rẻ hơn vì tối ưu thật hay vì cấp ít điện hơn, mô phỏng trên khoảng kiểm thử chính được lặp lại với P_max từ "
      f"{vn(p0)} đến {vn(p1)} kW (sạc không điều khiển có đỉnh {vn(unc_pk, 1)} kW), đánh giá cùng lúc chi phí và chất lượng phục "
      "vụ: % năng lượng đáp ứng, kWh thiếu và % xe sạc đủ trước giờ rời (run_06_pmax_sweep.py; các mức trùng với mục 5.5–5.6 cho "
      "đúng kết quả cũ)."),
    CAP(f"Bảng 20. Chi phí 40 ngày / % xe sạc đủ trước giờ rời theo P_max (bốn cột đầu: kịch bản oracle; sạc không điều khiển: "
        f"{usd(unc)})"), tbl, T_spacer,
    P(f"**Khi biết đúng nhu cầu (oracle), LP rẻ hơn nhờ tối ưu chứ không nhờ cấp thiếu.** Từ {vn(pf)} kW trở lên, LP-rolling không "
      f"còn chạm giới hạn mà tự giữ đỉnh ở {vn(lpk[pf], 1)} kW: chi phí ${rr(lp_hi)}, rẻ hơn sạc không điều khiển {sav_txt}%, "
      "với 100% năng lượng và 100% xe sạc đủ. FCFS-Capped, EDF, LLF và LP-basic không có phí đỉnh trong quyết định nên dùng hết "
      f"công suất được phép: chi phí của chúng tăng theo P_max và bằng sạc không điều khiển khi P_max ≥ {vn(p_unc)} kW. Ở P_max ≤ "
      f"{vn(p40)} kW thì ngược lại: mọi chiến lược đều chạm giới hạn, phí đỉnh như nhau, tổng chi phí chênh nhau tối đa "
      f"{vn(spread, 1)}%, nên khác biệt chính là chất lượng phục vụ (ở {vn(p40)} kW FCFS-Capped thiếu "
      f"{vn(v('oracle', 'FCFS-Capped', p40, 'unmet_energy_kWh'))} kWh, LP-rolling và LLF không thiếu)."),
    P(f"LP-rolling vẫn chưa tối ưu phí đỉnh: đỉnh tự chọn {vn(lpk[pf], 1)} kW cao hơn mức {vn(p40)} kW vốn đã đủ để sạc đủ mọi xe, "
      f"nên LP ở P_max = {vn(p40)} kW ({usd(v('oracle', 'LP-rolling', p40, 'total_cost_USD'))}) rẻ hơn khi được dùng nhiều công suất "
      f"hơn ({usd(lp_hi.iloc[0])}); tối ưu biết trước chỉ cần đỉnh {vn(off_pk, 1)} kW và tốn {usd(off_c)}. Nguyên nhân khác nhau theo "
      f"kịch bản (thử bật/tắt ở {vn(pk_p)} kW). Ở oracle, đỉnh này do mục tiêu đỉnh từ dự báo: LP coi công suất dưới "
      f"{vn(C.LP_PEAK_ALPHA or 0, 1)} × L̂ lớn nhất = {vn(target, 1)} kW là đã trả, mà L̂ là dự báo tải của trạm khi sạc không điều "
      f"khiển nên cao hơn nhiều mức một lịch có điều khiển cần; tắt mục tiêu đỉnh thì đỉnh còn {vn(pkv('oracle', 0, 'peak_load_kW'), 1)} "
      f"kW, chi phí {usd(pkv('oracle', 0, 'total_cost_USD'))}, vẫn sạc đủ mọi xe. Phần còn cách tối ưu biết trước là do LP không biết "
      "các xe sẽ đến sau và chỉ tính phí đỉnh theo số ngày còn lại (chưa tách riêng hai yếu tố này). Chọn lại α trên khoảng kiểm "
      f"định có cả giới hạn lỏng (P_max {', '.join(vn(p) for p in tfp)} kW) vẫn ra α = {vn(C.LP_PEAK_ALPHA or 0, 1)}: theo mục tiêu "
      f"hóa đơn + {vn(C.BIG_M)} $/kWh thiếu, phần kWh thiếu giảm được lớn hơn phần phí đỉnh tăng thêm, nên đỉnh cao hơn mức cần là "
      f"đánh đổi có chủ đích của mục tiêu này chứ không phải lỗi chọn tham số. Ở declared và predicted, tắt mục tiêu đỉnh thì đỉnh vẫn cao ({vn(pkv('declared', 0, 'peak_load_kW'), 1)} và "
      f"{vn(pkv('predicted', 0, 'peak_load_kW'), 1)} kW): LP tin xe cần nhiều điện hơn thực tế (tổng ước lượng gấp "
      f"{vn(belief['declared'][0], 2)} và {vn(belief['predicted'][0], 2)} lần) và rời sớm hơn thực tế ({vn(belief['declared'][1])}% "
      f"và {vn(belief['predicted'][1])}% số xe), nên nghĩ phải sạc nhanh; phần vượt đỉnh chỉ tốn phí tháng chia số ngày còn lại "
      f"(khoảng {vn(C.TARIFFS[C.TARIFF]['demand_charge'] / 30, 1)} $/kW đầu tháng), rẻ hơn nhiều so với mức phạt {vn(C.BIG_M)} $/kWh "
      "thiếu, nên LP chọn nâng đỉnh. Với LP cuốn chiếu hiện tại, chọn P_max vừa đủ là cách giữ đỉnh hiệu quả hơn để LP tự chọn."),
    figure("pmax_cost.png", "Tổng chi phí theo P_max", 1),
    FC("Hình 8. Tổng chi phí 40 ngày theo P_max cho ba kịch bản thông tin (đường đứt: sạc không điều khiển)"),
    figure("pmax_served.png", "Năng lượng đáp ứng và xe sạc đủ theo P_max", 2),
    FC("Hình 9. % năng lượng được đáp ứng (trên) và % xe sạc đủ trước giờ rời (dưới) theo P_max"),
    P(f"**Khi chỉ có ước lượng (declared, predicted), thiếu hụt của LP không do thiếu công suất hay mức phạt thấp.** Từ {vn(pf)} kW "
      f"trở lên, LP-rolling vẫn thiếu {rr(pu)} kWh ở kịch bản predicted ({rr(du)} kWh ở declared) và chỉ {rr(pfull, 1)}% xe sạc "
      f"đủ, trong khi LLF và EDF thiếu dưới 5 kWh từ {vn(p_llf0)} kW và sạc đủ mọi xe ở {vn(p1)} kW. Tăng mức phạt kWh thiếu từ "
      f"{vn(M0)} lên {vn(M1)} $/kWh (LP-rolling, declared và predicted, {' và '.join(vn(p) for p in sorted(bm.p_max_kW.unique()))} "
      f"kW) chỉ đổi kWh thiếu tối đa {vn(dM, 1)} kWh. Nguyên nhân nằm ở cách dùng thông tin: FCFS, EDF và LLF chỉ dùng ước lượng để "
      "xếp thứ tự rồi sạc hết công suất cho tới khi xe đầy, nên khi trạm dư công suất xe nào cũng đầy; LP dùng ước lượng để lập kế "
      "hoạch và dời việc sạc về gần giờ rời dự kiến cho rẻ, nên xe rời sớm hơn dự kiến hoặc cần nhiều hơn ước lượng thì bị thiếu. "
      f"Ở {vn(p1)} kW (predicted), LP-rolling rẻ hơn LLF {vn(sav_hi, 1)}% — gần như toàn bộ là phí đỉnh, tiền điện năng chỉ chênh "
      f"{usd(e_gap)} — nhưng {vn(100 - pfull[p1], 1)}% xe không được sạc đủ."),
    figure("pmax_tradeoff.png", "Đánh đổi chi phí và năng lượng đáp ứng", 3),
    FC("Hình 10. Đánh đổi giữa tổng chi phí và % năng lượng đáp ứng; mỗi đường nối các mức P_max của một chiến lược"),
    *win_sec,
    *ab_sec,
    P("Như vậy, với thông tin đúng và ngoài mùa hè, LP-rolling rẻ hơn thật mà vẫn sạc đủ mọi xe; mùa hè, phần tiết kiệm khi giới "
      "hạn lỏng gần như mất vì tham số mùa hè tắt phí đỉnh trong hàm mục tiêu. Với thông tin ước lượng, LP rẻ hơn nhưng đổi lại vài "
      "phần trăm xe không được sạc đủ ở mọi giai đoạn, và thêm công suất hay tăng mức phạt đều không chữa được. Điều này cho thấy "
      "hướng cải tiến tiếp theo nên là kết hợp LP với cơ chế an toàn kiểu LLF hơn là thêm dự báo; mục 5.13 thử đúng hướng này. "
      "Hạn chế: các thí nghiệm hàm mục tiêu (Bảng 22) chỉ chạy trên khoảng kiểm thử chính (mùa đông)."),
    *hy_sec,
]
i_nx = find(els, "5.14. Nhận xét")
els[i_nx:i_nx] = sec

# ------------------------------------------------------------------ nhận xét, tóm tắt, chương 7, nhật ký, lệnh chạy
nx = (f"**LP rẻ hơn nhờ tối ưu, nhưng phải đánh giá cùng chất lượng phục vụ.** Khi trạm không bị giới hạn chặt, LP-rolling rẻ "
      f"hơn sạc không điều khiển {sav_txt}% ở khoảng kiểm thử chính mà vẫn sạc đủ mọi xe nếu biết đúng nhu cầu ({rr(sav_w(WN), 1)}% ở "
      f"các cửa sổ ngoài mùa hè, chỉ {rr(sav_w(WS), 1)}% ở mùa hè vì tham số mùa hè tắt phí đỉnh trong hàm mục tiêu); khi chỉ có "
      f"ước lượng, {rr(100 - pfull, 1)}% xe không được sạc đủ dù công suất dư, trong khi LLF sạc đủ, và điều này lặp lại ở "
      f"{lp_worse}/{len(WEND)} cửa sổ (mục 5.12).")
if set_if("LP rẻ hơn nhờ tối ưu, nhưng", nx) is None:
    j = find(els, "5.14. Nhận xét")
    els[j + 1:j + 1] = [para(els[j + 1], nx)]
sm = (f"Quét P_max {vn(p0)}–{vn(p1)} kW: khi biết đúng nhu cầu, LP-rolling rẻ hơn sạc không điều khiển {sav_txt}% mà vẫn "
      f"sạc đủ mọi xe (trên {len(WEND)} cửa sổ: {rr(sav_w(WN), 1)}% ngoài mùa hè, chỉ {rr(sav_w(WS), 1)}% ở mùa hè); khi chỉ có ước lượng, LP vẫn để {rr(100 - pfull, 1)}% xe không sạc đủ dù công suất dư và tăng mức phạt kWh "
      "thiếu không đổi được điều đó, còn LLF sạc đủ mọi xe.")
if set_if("Quét P_max", sm) is None:
    j = find(els, "cửa sổ liên tiếp (")
    els[j + 1:j + 1] = [para(els[j], sm)]
hs = (f"Hybrid LP + LLF: giữ kế hoạch của LP và dùng công suất dư dưới đỉnh tháng đã trả để sạc tiếp các xe, ưu tiên như LLF. "
      f"Gộp {len(WEND)} cửa sổ (predicted, {vn(p40)} kW), kWh thiếu giảm {vn(pb_u.estimate)} kWh so với LP-rolling "
      f"({pb_u.windows_positive} cửa sổ cùng chiều), chi phí tăng {vn(-pb_c.estimate, 1)}%; ở {vn(p1)} kW Hybrid sạc đủ "
      f"{vn(hy_hi('predicted', 'pct_sessions_fully_charged'), 1)}% xe với chi phí gần bằng LP-rolling (mục 5.13).")
if set_if("Hybrid LP + LLF: giữ kế hoạch", hs) is None:
    j = find(els, "Quét P_max")
    els[j + 1:j + 1] = [para(els[j], hs)]
nh = (f"**Hybrid LP + LLF thu hẹp phần lớn khoảng cách về chất lượng phục vụ.** Gộp {len(WEND)} cửa sổ, Hybrid giảm "
      f"{vn(pb_u.estimate)} kWh thiếu so với LP-rolling, còn cách LLF {vn(pb_l.estimate)} kWh; khi giới hạn lỏng nó vẫn giữ phần "
      "quản lý phí đỉnh của LP. Cái giá là hóa đơn tăng nhẹ khi biết đúng nhu cầu (mục 5.13).")
if set_if("Hybrid LP + LLF thu hẹp", nh) is None:
    j = find(els, "LP rẻ hơn nhờ tối ưu, nhưng")
    els[j + 1:j + 1] = [para(els[j], nh)]
lim = (f"Phép quét P_max (mục 5.12) chạy đủ 30–120 kW trên khoảng kiểm thử chính nhưng chỉ {len(wd.p_max_kW.unique())} mức P_max "
       f"và hai kịch bản thông tin trên {len(WEND)} cửa sổ; các thí nghiệm hàm mục tiêu (Bảng 22) chỉ chạy trên khoảng kiểm thử chính "
       "(mùa đông).")
if set_if("Phép quét P_max (mục 5.12)", lim) is None:
    j = find(els, "7.2. Hướng phát triển", find(els, "7.1. Hạn chế", find(els, "5.14. Nhận xét")))
    els[j:j] = [para(els[j - 1], lim)]
for after, cmd in [("python download_caltech.py", "python run_all.py                       # mọi bước dưới đây + test bằng một lệnh (~2 giờ; --quick: ~10 phút)"),
                   ("python run_05_backtest.py","python run_06_pmax_sweep.py             # quét P_max 30–120 kW, chi phí và QoS (~5 phút)"),
                   ("python run_06_pmax_sweep.py", "python run_06_pmax_sweep.py --windows   # quét P_max trên 18 cửa sổ (~15 phút, sau run_05)"),
                   ("python run_06_pmax_sweep.py --windows", "python run_07_lp_ablation.py            # thí nghiệm hàm mục tiêu LP (~25 phút)")]:
    key = cmd.split("#")[0].strip()                        # cả dòng lệnh, không phải tên file trong lời văn
    if any(ptext(e).startswith(key) for e in els):
        set_if(key, cmd)
    else:
        j = find(els, after)
        els[j + 1:j + 1] = [para(els[j], cmd)]
repro = ("Đã kiểm tra tái lập trên môi trường sạch (clone mới của đúng commit đã đưa lên GitHub, môi trường Python mới chỉ cài requirements.txt, Python "
         "3.14.4): python run_all.py --quick cho lại đúng từng con số của dữ liệu đã xử lý, kết quả lập lịch, phép quét P_max và mọi "
         "hình, chỉ khác thời gian giải LP (phụ thuộc máy).")
if set_if("Đã kiểm tra tái lập trên môi trường sạch", repro) is None:
    j = find(els, "Kết quả: bảng trong results/")
    els[j + 1:j + 1] = [para(els[j], repro)]
i = find(els, "Mở rộng dữ liệu 12 tháng", kind="t")
for name, content, files in [
        ("Độ nhạy theo P_max", f"Quét P_max {vn(p0)}–{vn(p1)} kW cho các chiến lược chính, đánh giá cùng lúc chi phí và chất lượng "
         "phục vụ (% năng lượng, % xe sạc đủ); kiểm tra mức phạt kWh thiếu gấp 10", "run_06_pmax_sweep.py, tools/report/refresh_pmax.py"),
        ("Thí nghiệm hàm mục tiêu LP", "Tách từng thành phần của hàm mục tiêu; độ nhạy theo BIG_M và tầm nhìn; mục tiêu đỉnh từ tải dự "
         "báo so với từ năng lượng thực tế", "run_07_lp_ablation.py, tools/report/refresh_pmax.py"),
        ("Hybrid LP + LLF", "LP-rolling + sạc tiếp bằng công suất dư dưới đỉnh tháng đã trả, ưu tiên như LLF; kiểm tra trên khoảng "
         "kiểm định trước khi đánh giá; đưa vào run_03, kiểm thử nhiều giai đoạn, kiểm định thống kê, quét P_max và trang demo",
         "scheduling.py, tools/tune_hybrid.py, run_03_schedule.py, backtest.py, stats_tests.py, run_06_pmax_sweep.py"),
        ("Quét P_max trên 18 cửa sổ", f"Lặp phép quét ở P_max {', '.join(vn(p) for p in sorted(wd.p_max_kW.unique()))} kW trên "
         f"{len(WEND)} cửa sổ của mục 5.11 (dùng lại dự báo và phân vị đã chọn); phát hiện mùa hè LP gần như không tiết kiệm khi "
         "giới hạn lỏng", "run_06_pmax_sweep.py, tools/report/refresh_pmax.py"),
        ("Rà soát phương pháp", "Gọi kWhDelivered là đại lượng đại diện cho nhu cầu; kiểm định dự báo bằng các phép so sánh định sẵn, "
         "hiệu chỉnh Holm; kiểm định gộp riêng các cửa sổ hoàn toàn ngoài mẫu; thử MLP thay Random Forest làm đầu vào LP; lệnh "
         "run_all.py và kiểm tra tái lập trên môi trường sạch",
         "stats_tests.py, tools/tune_lp_forecast.py, tools/compare_forecast_model.py, run_all.py")]:
    if name not in ptext(els[i]):
        rs = rows_of(els[i]); last = rs[-1]
        n0 = int(ptext(re.findall(r'<w:tc>.*?</w:tc>', last, re.S)[0]))
        els[i] = els[i].replace(last, last + shade(set_row(last, [str(n0 + 1), name, content, files]), (len(rs) - 1) % 2 == 1))

# đoạn dẫn: chuỗi lập luận 4 bước và nơi trả lời từng bước
road = ("**Chuỗi lập luận của báo cáo.** (1) Dự báo cho biết trước nhu cầu: số xe đến và tải trạm (chương 4) và nhu cầu của "
        "từng xe (mục 5.8). (2) LP dùng thông tin đó để lập lịch: mô hình ở mục 5.4, giá trị của dự báo đo bằng cùng LP có và không "
        "dùng dự báo (mục 5.9). (3) Lịch sạc phải giảm chi phí mà vẫn đáp ứng nhu cầu: chi phí và năng lượng đáp ứng ở mục 5.5–5.7, "
        "độ nhạy theo công suất trạm và chất lượng phục vụ ở mục 5.12, và Hybrid LP + LLF ở mục 5.13. (4) Thực nghiệm kiểm chứng: "
        "kiểm định thống kê (mục 5.10), lặp trên nhiều giai đoạn (mục 5.11, 5.12). Câu trả lời ngắn: bước (1) và (4) đứng vững; bước "
        "(2) yếu, dự báo số xe đến giúp LP rất ít còn dự báo nhu cầu từng xe giúp rõ hơn; bước (3) đúng khi thông tin đúng và ngoài "
        "mùa hè, còn khi chỉ có ước lượng thì cần Hybrid để giữ chất lượng phục vụ.")
if set_if("Chuỗi lập luận của báo cáo.", road) is None:
    j = find(els, "Dữ liệu: trạm sạc Caltech")
    els[j + 1:j + 1] = [para(els[j], road)]

RELS.write_text(rels, encoding="utf-8")
DOC.write_text(head + "".join(els) + tail, encoding="utf-8")
print(f"ok; LP tự chọn đỉnh {lpk[pf]:.1f} kW từ {pf:g} kW; BIG_M x10 đổi kWh thiếu tối đa {dM:.1f}")
