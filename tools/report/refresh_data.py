"""Làm mới chương 1–3 của báo cáo từ dữ liệu: tóm tắt/phạm vi, Bảng 1–5, Hình 1–2 và các đoạn có số liệu.
Chạy được nhiều lần.  Chạy:  python refresh_data.py <thư mục dự án> <thư mục unpacked>   (update_report.py gọi tự động)"""
import glob
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx_tools import *

ROOT, U = Path(sys.argv[1]), Path(sys.argv[2])
DOC = U / "word" / "document.xml"
head, els, tail = split_body(DOC.read_text(encoding="utf-8"))
sys.path.insert(0, str(ROOT))
from src import config as C
from src import timeaxis as T

def vn(x, d=0):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
def has(s): return any(s in ptext(e) for e in els if 'w:val="TOC' not in e)
def set_par(keys, s):
    keys = [keys] if isinstance(keys, str) else keys
    for k in keys:
        if has(k):
            i = find(els, k); els[i] = para(els[i], s); return i
    raise KeyError(keys)
cells = lambda r: [ptext(c) for c in re.findall(r'<w:tc>.*?</w:tc>', r, re.S)]
dmy = lambda ts: pd.Timestamp(ts).strftime("%d/%m/%Y")

# ------------------------------------------------------------------ dữ liệu
s = pd.read_csv(C.DATA_PROC / "sessions.csv", parse_dates=["connect", "disconnect", "requested_departure"])
h = pd.read_csv(C.DATA_PROC / "hourly.csv", index_col=0, parse_dates=True)
log = pd.read_csv(C.DATA_PROC / "cleaning_log.csv")
d0, d1 = pd.Timestamp(C.DATA_START), pd.Timestamp(C.DATA_END) - pd.Timedelta(days=1)
n_months = (d1.year - d0.year) * 12 + d1.month - d0.month + 1
lc = T.local_naive(s["connect"])
monthly = s.groupby(lc.dt.to_period("M")).size()
# số xe đồng thời lớn nhất: quét các mốc cắm (+1) và rút (-1)
ev = pd.concat([pd.Series(1, index=s["connect"]), pd.Series(-1, index=s["disconnect"])]).sort_index(kind="stable")
max_conc = int(ev.groupby(level=0).sum().cumsum().max())
decl = s[s["kwh_requested"] > 0]
dep = decl.dropna(subset=["requested_departure"])
stats = {
    "n": len(s), "ports": s["space_id"].nunique(), "conc": max_conc,
    "weekday": 100 * (lc.dt.dayofweek < 5).mean(),
    "e_mean": s.kwh_delivered.mean(), "e_med": s.kwh_delivered.median(),
    "d_mean": s.duration_h.mean(), "d_med": s.duration_h.median(),
    "N_mean": h.N.mean(), "N_max": h.N.max(), "L_mean": h.L.mean(), "L_max": h.L.max(),
    "decl": 100 * len(decl) / len(s), "ratio": (decl.kwh_requested / decl.kwh_delivered).median(),
    "late": 100 * ((dep.requested_departure - dep.disconnect).abs() > pd.Timedelta(hours=1)).mean(),
}
# các đợt tải (manifest của download_caltech.py); bỏ đợt nằm trọn trong đợt khác (file tải lại từ trước)
mans = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(str(ROOT / "data" / "manifest_*.json")))]
mans = [m for m in mans if not any(o is not m and o["start_local_date"] <= m["start_local_date"] and
                                   m["end_local_date"] <= o["end_local_date"] for o in mans)]
chunks = [c for m in mans for c in m["chunks"]]
ok = sum(c["n"] == c["expected"] for c in chunks)
print(f"{len(s)} phiên, {len(h)} giờ, {n_months} tháng, {len(chunks)} đoạn tải ({ok} khớp)")

# ------------------------------------------------------------------ tóm tắt, phạm vi
set_par(["Version 1 mở rộng dữ liệu", "mô phỏng lập lịch chạy đúng trên khoảng kiểm thử"],
        f"Đề tài dùng **{n_months} tháng dữ liệu ({vn(len(s))} phiên sạc, {vn(len(h))} giờ)**; mô phỏng lập lịch chạy đúng trên "
        "khoảng kiểm thử nên mọi dự báo đều là ngoài mẫu; có ba kịch bản thông tin (biết đúng, theo khai báo của người dùng, theo dự "
        "báo nhu cầu từng xe), nghiệm tối ưu biết trước làm cận dưới, nhiều mức P_max, và biểu giá điện của nơi lấy dữ liệu (SCE "
        "TOU-EV-4, gồm phí công suất đỉnh). Mọi mốc thời gian lưu theo giờ thực (UTC). Các kết luận được kiểm định bằng "
        "Diebold–Mariano và bootstrap khối, rồi lặp lại trên nhiều cửa sổ kiểm thử (mục 5.10–5.11).")
set_par("Dữ liệu: trạm sạc Caltech",
        f"Dữ liệu: trạm sạc Caltech (Pasadena, Mỹ) trong ACN-Data, {dmy(d0)} – {dmy(d1)}, toàn bộ trước giai đoạn COVID-19 "
        "(từ 03/2020 trạm gần như ngừng hoạt động). Dự báo tổng hợp toàn trạm theo giờ và dự báo nhu cầu từng xe lúc xe cắm. Lập "
        "lịch ở bước 15 phút, mỗi xe có cổng riêng tối đa 7 kW. Khoảng kiểm thử chính là 22/03–30/04/2019; dữ liệu sau đó dùng cho "
        "kiểm thử nhiều giai đoạn (mục 5.11).")

# ------------------------------------------------------------------ 2.1 tải dữ liệu
set_par("Bảng 1.", f"Bảng 1. Kết quả tải dữ liệu (tổng {vn(sum(c['n'] for c in chunks))} phiên, {ok}/{len(chunks)} đoạn khớp với API)")
i = find(els, "Bảng 1.") + 1
els[i] = table(els[i], ["Đoạn", "Số phiên", "API báo", "Khớp"],
               [[c["chunk"].replace("caltech_", ""), vn(c["n"]), vn(c["expected"]), "✓" if c["n"] == c["expected"] else "✗"]
                for c in chunks])

# ------------------------------------------------------------------ 2.2 làm sạch
set_par("Hàm clean_sessions",
        "Hàm clean_sessions (src/preprocess.py) đọc mọi file .json/.jsonl/.csv trong data/raw/, bỏ qua file manifest, đổi thời gian "
        "về giờ thực UTC (mục 3.1) và áp dụng lần lượt các bộ lọc:")
i = find(els, "Bảng 2.") + 1
els[i] = table(els[i], ["Bước", "Số phiên còn lại"], [[r.step, vn(r.sessions)] for r in log.itertuples()])
dup = int(log.sessions.iloc[0] - log.sessions.iloc[1])
other = int(log.sessions.iloc[1] - log.sessions.iloc[-1])
set_par("phiên bị loại là bản trùng",
        f"{vn(dup)} phiên bị loại là bản trùng (các file tải chồng lên nhau, gồm dữ liệu tháng 3/2019 tải từ trước). "
        + ("Không có phiên nào bị loại vì lỗi dữ liệu. " if other == 0 else f"{vn(other)} phiên bị loại vì lỗi dữ liệu (Bảng 2). ")
        + "Lưu ý khi đọc dữ liệu: với pandas 3.x, nếu để pandas tự đoán định dạng ngày thì phần lớn chuỗi kiểu "
          "\"Fri, 01 Jun 2018 ...\" bị đọc thành thiếu giờ và bị loại âm thầm; mã hiện dùng format=\"mixed\" để đọc từng chuỗi riêng.")

# ------------------------------------------------------------------ 2.3 thống kê mô tả và hình
set_par("Bảng 3.", f"Bảng 3. Thống kê mô tả bộ dữ liệu {n_months} tháng")
i = find(els, "Bảng 3.") + 1
els[i] = table(els[i], ["Chỉ số", "Giá trị"], [
    ["Số phiên sạc sau làm sạch", vn(stats["n"])], ["Số cổng sạc (spaceID)", vn(stats["ports"])],
    ["Số xe đồng thời lớn nhất", vn(stats["conc"])], ["Tỷ lệ phiên vào ngày thường (T2–T6)", vn(stats["weekday"], 1) + "%"],
    ["Năng lượng mỗi phiên: trung bình / trung vị", f"{vn(stats['e_mean'], 2)} / {vn(stats['e_med'], 2)} kWh"],
    ["Thời gian đỗ: trung bình / trung vị", f"{vn(stats['d_mean'], 2)} / {vn(stats['d_med'], 2)} giờ"],
    ["Số xe đến mỗi giờ (N): trung bình / lớn nhất", f"{vn(stats['N_mean'], 2)} / {vn(stats['N_max'])}"],
    ["Tải trạm (L): trung bình / đỉnh", f"{vn(stats['L_mean'], 2)} / {vn(stats['L_max'], 1)} kW"],
    ["Phiên có khai báo kWh và giờ rời", vn(stats["decl"], 1) + "%"],
    ["kWh khai báo / kWh thực nhận (trung vị)", vn(stats["ratio"], 2)],
    ["Khai báo giờ rời lệch quá 1 giờ", vn(stats["late"], 1) + "%"]])

C.FIGURES.mkdir(exist_ok=True)
hl = T.local(h.index)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].bar([p.strftime("%m/%y") for p in monthly.index], monthly.values, color="#3a6ea5")
ax[0].set_title("Số phiên sạc theo tháng"); ax[0].tick_params(axis="x", rotation=60, labelsize=7)
wd = h[hl.dayofweek < 5].groupby(hl[hl.dayofweek < 5].hour)
we = h[hl.dayofweek >= 5].groupby(hl[hl.dayofweek >= 5].hour)
ax[1].plot(wd.N.mean().index, wd.N.mean().values, "o-", label="N ngày thường")
ax[1].plot(we.N.mean().index, we.N.mean().values, "o-", label="N cuối tuần")
ax[1].set_xlabel("Giờ trong ngày"); ax[1].set_ylabel("Số xe đến / giờ"); ax[1].legend(loc="upper left", fontsize=8)
ax2 = ax[1].twinx()
ax2.plot(wd.L.mean().index, wd.L.mean().values, "--", color="gray", label="L ngày thường (kW)")
ax2.set_ylabel("L (kW)"); ax2.legend(loc="upper right", fontsize=8); ax[1].set_title("Hồ sơ trung bình theo giờ")
fig.tight_layout(); fig.savefig(C.FIGURES / "eda_overview.png", dpi=150); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].hist(s.kwh_delivered.clip(upper=60), bins=60, color="#3a6ea5"); ax[0].set_title("Năng lượng mỗi phiên (kWh)")
ax[1].hist(s.duration_h.clip(upper=24), bins=48, color="#5a9e6f"); ax[1].set_title("Thời gian đỗ (giờ)")
fig.tight_layout(); fig.savefig(C.FIGURES / "eda_distributions.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ nhận xét chương 2
pre = monthly[monthly.index < pd.Period("2018-11", "M")]
post = monthly[monthly.index >= pd.Period("2018-11", "M")]
set_par(["trên dữ liệu ACN-Data (trạm Caltech,"], f"trên dữ liệu ACN-Data (trạm Caltech, {d0:%m/%Y} – {d1:%m/%Y})")
i = find(els, "Dữ liệu lấy từ ACN-Data API")
if "viết trong version này" in markup(els[i]):
    els[i] = rewrite(els[i], [("viết trong version này", "của đề tài")])
set_par(["Lượng xe thay đổi theo chế độ"],
        f"**Lượng xe thay đổi theo chế độ:** từ 11/2018 số phiên mỗi tháng giảm còn khoảng {vn(100 * post.mean() / pre.mean())}% "
        f"(từ {vn(pre.min())}–{vn(pre.max())} xuống {vn(post.min())}–{vn(post.max())} phiên/tháng) và giữ ở mức đó tới "
        f"{post.index[-1].strftime('%m/%Y')}. Đây là đặc điểm của dữ liệu thật, không phải lỗi tải (mọi đoạn tải đều khớp số phiên "
        "API báo). Dữ liệu không cho biết nguyên nhân; một khả năng là trạm thay đổi chính sách (ví dụ bắt đầu thu phí sạc), nhưng "
        "đề tài chưa tìm được nguồn xác nhận. Hệ quả là tập huấn luyện chứa cả hai chế độ còn tập kiểm thử chỉ nằm trong chế độ ít "
        "xe.")
set_par(["Số xe đồng thời lớn nhất là"],
        f"Số xe đồng thời lớn nhất là {stats['conc']} {'<' if stats['conc'] < stats['ports'] else '≥'} {stats['ports']} cổng, nên "
        + ("giả định \"mỗi xe có cổng riêng\" trong mô phỏng là hợp lệ." if stats["conc"] < stats["ports"] else
           "giả định \"mỗi xe có cổng riêng\" chỉ gần đúng."))
set_par(["Khai báo của người dùng kém tin cậy"],
        f"Khai báo của người dùng kém tin cậy: chỉ {vn(stats['decl'], 1)}% phiên có khai báo, kWh khai báo trung vị gấp "
        f"{vn(stats['ratio'], 2)} lần thực nhận và {vn(stats['late'], 1)}% khai báo giờ rời lệch quá 1 giờ.")

# ------------------------------------------------------------------ chương 3
i = find(els, "hour, dow", kind="t")
rows = [cells(r) for r in rows_of(els[i])[1:]]
rows = [[r[0], f"cuối tuần; ngày lễ liên bang Mỹ ({len(C.HOLIDAYS)} ngày trong khoảng dữ liệu)"] if r[0].startswith("is_weekend") else r
        for r in rows]
els[i] = fill_rows(els[i], rows)
i = find(els, "Lịch sử (chỉ để tính lag)", kind="t")
bt0, bt1 = pd.Timestamp(C.SIM_END), d1
n_after = int((T.utc(C.DATA_END) - T.utc(C.SIM_END)) / pd.Timedelta(hours=1))
extra = ["Sau khoảng kiểm thử (chỉ dùng cho mục 5.11)", f"{dmy(bt0)} – {dmy(bt1)}", vn(n_after)]
rs = rows_of(els[i])
if n_after > 0:
    if any(cells(r)[0].startswith("Sau khoảng kiểm thử") for r in rs):
        els[i] = fill_rows(els[i], [cells(r) if not cells(r)[0].startswith("Sau khoảng kiểm thử") else extra for r in rs[1:]])
    else:
        last = rs[-1]
        els[i] = els[i].replace(last, last + shade(set_row(last, extra), (len(rs) - 1) % 2 == 1))
i = find(els, "DATA_START / DATA_END", kind="t")
els[i] = fill_rows(els[i], [[r[0], f"{dmy(d0)} / {dmy(pd.Timestamp(C.DATA_END))}", r[2]] if r[0] == "DATA_START / DATA_END" else r
                            for r in [cells(x) for x in rows_of(els[i])[1:]]])

# ------------------------------------------------------------------ hình 1–2
xml = head + "".join(els) + tail
rels = (U / "word" / "_rels" / "document.xml.rels").read_text(encoding="utf-8")
for fig in ("eda_overview.png", "eda_distributions.png"):
    d = re.search(rf'<w:drawing>(?:(?!</w:drawing>).)*?name="{re.escape(fig)}".*?</w:drawing>', xml, re.S).group()
    rid = re.search(r'r:embed="([^"]+)"', d).group(1)
    t = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"|Target="([^"]+)"[^>]*Id="{rid}"', rels)
    shutil.copy(C.FIGURES / fig, U / "word" / (t.group(1) or t.group(2)))
    w, hh = struct.unpack(">II", (C.FIGURES / fig).read_bytes()[16:24])
    cx = int(re.search(r'<wp:extent cx="(\d+)"', d).group(1)); cy = round(cx * hh / w)
    d2 = re.sub(r'(<a:ext cx="\d+" cy=")\d+(")', rf'\g<1>{cy}\2', re.sub(r'(<wp:extent cx="\d+" cy=")\d+(")', rf'\g<1>{cy}\2', d))
    xml = xml.replace(d, d2)
DOC.write_text(xml, encoding="utf-8")
print("ok")
