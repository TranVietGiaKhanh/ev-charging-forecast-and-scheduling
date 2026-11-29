"""Chạy toàn bộ pipeline bằng một lệnh (dữ liệu thô phải có sẵn trong data/raw; tải bằng download_caltech.py).

    python run_all.py           # đầy đủ (~2 giờ): mọi bước chính, kiểm thử nhiều giai đoạn, thí nghiệm, kiểm định, test
    python run_all.py --quick   # chỉ khoảng kiểm thử chính (~10 phút): bỏ run_05, quét 18 cửa sổ, run_07
    python run_all.py --report  # thêm bước cập nhật báo cáo docs/Bao_cao_Version1.docx

Dừng ngay khi một bước lỗi. Các bước chọn tham số (tools/tune_*.py) không nằm trong đây vì tham số đã ghi trong src/config.py."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FULL = [["run_01_preprocess.py"], ["run_02_forecast.py"], ["run_02b_session_model.py"], ["run_03_schedule.py"],
        ["run_05_backtest.py"], ["run_06_pmax_sweep.py"], ["run_06_pmax_sweep.py", "--windows"], ["run_07_lp_ablation.py"],
        ["run_04_stats.py"], ["tests/test_scheduling.py"], ["tests/test_stats.py"], ["tests/test_preprocess.py"]]
SLOW = {("run_05_backtest.py",), ("run_06_pmax_sweep.py", "--windows"), ("run_07_lp_ablation.py",)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")          # chữ tiếng Việt khi ghi log ra file (mặc định cp1252 trên Windows)
    if not any((ROOT / "data" / "raw").glob("*.json*")) and not any((ROOT / "data" / "raw").glob("*.csv")):
        sys.exit("Chưa có dữ liệu trong data/raw: chạy download_caltech.py trước (cần $env:ACN_API_TOKEN).")
    steps = [s for s in FULL if not (a.quick and tuple(s) in SLOW)]
    if a.report:
        steps.append(["tools/report/update_report.py"])
    env = {**os.environ, "PYTHONUTF8": "1"}
    t_all = time.time()
    for s in steps:
        t0 = time.time()
        print(f"\n=== {' '.join(s)} ===", flush=True)
        r = subprocess.run([sys.executable, *s], cwd=ROOT, env=env)
        if r.returncode:
            sys.exit(f"Lỗi ở bước {' '.join(s)} (mã {r.returncode})")
        print(f"--- xong sau {time.time() - t0:.0f} giây", flush=True)
    print(f"\nHoàn tất {len(steps)} bước sau {(time.time() - t_all) / 60:.1f} phút.")
