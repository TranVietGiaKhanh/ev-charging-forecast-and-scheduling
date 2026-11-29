"""
Cập nhật mọi con số, bảng, hình và câu kết luận của docs/Bao_cao_Version1.docx từ results/ và figures/.
Chạy sau khi chạy lại run_01..run_05:
    python tools/report/update_report.py             # cập nhật báo cáo (bản cũ lưu thành .docx.bak), rồi nhờ Word cập nhật mục lục
    python tools/report/update_report.py --no-word   # bỏ bước Word (tự cập nhật mục lục: chuột phải mục lục -> Update Field)
Các bước: giải nén docx -> refresh_data.py (dữ liệu, chương 1–3) -> refresh_report_us.py (số liệu chương 1–8) -> refresh_backtest.py (thời gian UTC, bootstrap khối,
mục 5.11) -> refresh_pmax.py (mục 5.12, quét P_max) -> nén lại. Hai script làm mới chạy được nhiều lần; phần không phụ thuộc kết quả được giữ nguyên.
docx_el.py / docx_tools.py: tách và dựng lại các đoạn, bảng trong word/document.xml mà vẫn giữ định dạng (kể cả chữ đậm).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCX = ROOT / "docs" / "Bao_cao_Version1.docx"
STALE = ["đ/kWh", "QD2892", "TT16_cu", "lP+reserve"]          # dấu hiệu nội dung cũ không được còn sót


def word_update_toc(path: Path) -> bool:
    """Mở bằng Microsoft Word (COM qua PowerShell), cập nhật mục lục, lưu. False nếu máy không có Word."""
    ps = ("$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0; "
          f"try {{ $d = $w.Documents.Open('{path}'); $d.TablesOfContents | ForEach-Object {{ $_.Update() }}; "
          "$d.Save(); $d.Close(0) } finally { $w.Quit() }")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=300)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


def main(src: Path, use_word: bool):
    env = {**os.environ, "PYTHONUTF8": "1"}
    with tempfile.TemporaryDirectory() as tmp:
        u, out = Path(tmp) / "u", Path(tmp) / "out.docx"
        with zipfile.ZipFile(src) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]   # bỏ mục thư mục: Word có lúc từ chối file có chúng
            z.extractall(u)
        for script in ("refresh_data.py", "refresh_report_us.py", "refresh_backtest.py", "refresh_pmax.py"):
            subprocess.run([sys.executable, str(HERE / script), str(ROOT), str(u)], check=True, env=env)
        names += sorted(n for n in (p.relative_to(u).as_posix() for p in u.rglob("*") if p.is_file()) if n not in names)  # ảnh mới
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for n in names:
                z.write(u / n, n)
        with zipfile.ZipFile(out) as z:                                # tự kiểm tra trước khi ghi đè báo cáo
            xml = z.read("word/document.xml").decode("utf-8")
        left = [s for s in STALE if s in xml]
        assert not left, f"còn nội dung cũ: {left}"
        shutil.copy(src, src.with_name(src.name + ".bak"))            # lỗi ở trên -> báo cáo gốc không bị đụng tới
        shutil.copy(out, src)
    print(f"Đã cập nhật {src} (bản cũ: {src.name}.bak)")
    if use_word:
        print("Đã cập nhật mục lục bằng Word." if word_update_toc(src) else
              "Không gọi được Word: mở báo cáo, chuột phải vào mục lục -> Update Field -> Update entire table.")
    with zipfile.ZipFile(src) as z:                                    # mục lục trỏ tới bookmark đã mất -> "Error! Bookmark not defined."
        xml = z.read("word/document.xml").decode("utf-8")
    bms = set(re.findall(r'w:name="(_Toc\d+)"', xml))
    lost = [r for r in re.findall(r"PAGEREF (_Toc\d+)", xml) if r not in bms]
    if lost or "Error! Bookmark" in xml:
        print(f"CẢNH BÁO: mục lục có {len(lost)} mục trỏ tới bookmark không tồn tại: chạy lại bước cập nhật mục lục bằng Word.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")                          # in tiếng Việt kể cả khi PYTHONUTF8 chưa bật
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default=str(DOCX))
    ap.add_argument("--no-word", action="store_true")
    a = ap.parse_args()
    main(Path(a.docx).resolve(), not a.no_word)
