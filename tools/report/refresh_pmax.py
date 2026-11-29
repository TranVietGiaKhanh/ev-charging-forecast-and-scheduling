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
        return None
    els[i] = para(els[i], s); return i

# ------------------------------------------------------------------ dựng lại mục (xóa bản cũ nếu chạy lại riêng script này)
if any(HEAD in ptext(e) for e in els if 'w:val="TOC' not in e):
    a = find(els, HEAD)
    del els[a:find(els, "Nhận xét", a)]
i_nx = find(els, "Nhận xét", find(els, "5.11. Kiểm thử nhiều giai đoạn"))
els[i_nx] = para(els[i_nx], "5.13. Nhận xét")
for key, cap in [("Danh sách công việc đã thực hiện", "Bảng 21. Danh sách công việc đã thực hiện"),
                 ("Tham số trong src/config.py", "Bảng 22. Tham số trong src/config.py")]:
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
      f"còn chạm giới hạn mà tự giữ đỉnh ở {vn(lpk[pf], 1)} kW: chi phí {rr(lp_hi)} USD, rẻ hơn sạc không điều khiển {sav_txt}%, "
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
      "các xe sẽ đến sau và chỉ tính phí đỉnh theo số ngày còn lại (chưa tách riêng hai yếu tố này). Tham số này được chọn ở P_max 30 và 40 kW, nơi mục tiêu bị cắt ở P_max, nên bước chọn không thấy được tác "
      f"hại này. Ở declared và predicted, tắt mục tiêu đỉnh thì đỉnh vẫn cao ({vn(pkv('declared', 0, 'peak_load_kW'), 1)} và "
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
    P("Như vậy, với thông tin đúng, LP-rolling rẻ hơn thật mà vẫn sạc đủ mọi xe; với thông tin ước lượng, LP rẻ hơn nhưng đổi lại "
      "vài phần trăm xe không được sạc đủ, và thêm công suất hay tăng mức phạt đều không chữa được. Điều này cho thấy hướng cải tiến "
      "tiếp theo nên là kết hợp LP với cơ chế an toàn kiểu LLF (dùng công suất dư để sạc tiếp, ưu tiên xe sắp rời) hơn là thêm dự "
      "báo. Hạn chế: phép quét chỉ chạy trên khoảng kiểm thử chính (40 ngày, chế độ ít xe)."),
]
i_nx = find(els, "5.13. Nhận xét")
els[i_nx:i_nx] = sec

# ------------------------------------------------------------------ nhận xét, tóm tắt, chương 7, nhật ký, lệnh chạy
nx = (f"**LP rẻ hơn nhờ tối ưu, nhưng phải đánh giá cùng chất lượng phục vụ.** Khi trạm không bị giới hạn chặt, LP-rolling rẻ "
      f"hơn sạc không điều khiển {sav_txt}% mà vẫn sạc đủ mọi xe nếu biết đúng nhu cầu; khi chỉ có ước lượng, "
      f"{rr(100 - pfull, 1)}% xe không được sạc đủ dù công suất dư, trong khi LLF sạc đủ (mục 5.12).")
if set_if("LP rẻ hơn nhờ tối ưu, nhưng", nx) is None:
    j = find(els, "5.13. Nhận xét")
    els[j + 1:j + 1] = [para(els[j + 1], nx)]
sm = (f"Quét P_max {vn(p0)}–{vn(p1)} kW (mới): khi biết đúng nhu cầu, LP-rolling rẻ hơn sạc không điều khiển {sav_txt}% mà vẫn "
      f"sạc đủ mọi xe; khi chỉ có ước lượng, LP vẫn để {rr(100 - pfull, 1)}% xe không sạc đủ dù công suất dư và tăng mức phạt kWh "
      "thiếu không đổi được điều đó, còn LLF sạc đủ mọi xe.")
if set_if("Quét P_max", sm) is None:
    j = find(els, "LP cải tiến (mới)")
    els[j + 1:j + 1] = [para(els[j], sm)]
lim = "Phép quét P_max (mục 5.12) chỉ chạy trên khoảng kiểm thử chính (40 ngày, chế độ ít xe), chưa lặp trên nhiều cửa sổ."
if set_if("Phép quét P_max (mục 5.12)", lim) is None:
    j = find(els, "7.2. Hướng phát triển", find(els, "7.1. Hạn chế", find(els, "5.13. Nhận xét")))
    els[j:j] = [para(els[j - 1], lim)]
if not any("python run_06_pmax_sweep.py" in ptext(e) for e in els):
    j = find(els, "python run_05_backtest.py")
    els[j + 1:j + 1] = [para(els[j], "python run_06_pmax_sweep.py             # quét P_max 30–120 kW, chi phí và QoS (~20 phút)")]
i = find(els, "Mở rộng dữ liệu 12 tháng", kind="t")
name = "Độ nhạy theo P_max"
if name not in ptext(els[i]):
    rs = rows_of(els[i]); last = rs[-1]
    n0 = int(ptext(re.findall(r'<w:tc>.*?</w:tc>', last, re.S)[0]))
    els[i] = els[i].replace(last, last + shade(set_row(last, [str(n0 + 1), name,
        f"Quét P_max {vn(p0)}–{vn(p1)} kW cho các chiến lược chính, đánh giá cùng lúc chi phí và chất lượng phục vụ (% năng lượng, "
        "% xe sạc đủ); kiểm tra mức phạt kWh thiếu gấp 10", "run_06_pmax_sweep.py, tools/report/refresh_pmax.py"]),
        (len(rs) - 1) % 2 == 1))

RELS.write_text(rels, encoding="utf-8")
DOC.write_text(head + "".join(els) + tail, encoding="utf-8")
print(f"ok; LP tự chọn đỉnh {lpk[pf]:.1f} kW từ {pf:g} kW; BIG_M x10 đổi kWh thiếu tối đa {dM:.1f}")
