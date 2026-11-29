"""
Bốn thí nghiệm về cách LP-rolling đánh đổi tiền điện năng, công suất đỉnh và chất lượng phục vụ (khoảng kiểm thử chính):
  1. objective   : tách từng thành phần của hàm mục tiêu: chỉ tiền điện năng (= LP-basic), chỉ công suất đỉnh (giá điện = 0),
                   cả hai, + khoảng đệm trước giờ rời, + dự báo (= LP-rolling đầy đủ).
  2. big_m       : độ nhạy theo mức phạt kWh thiếu BIG_M, nhất là khi P_max thấp.
  3. horizon     : LP-rolling đã là MPC (lập lại kế hoạch mỗi 15 phút với trạng thái mới); đây chỉ đổi THAM SỐ tầm nhìn,
                   không phải thuật toán mới.
  4. peak_target : mục tiêu đỉnh tháng lấy từ đâu: không có, 0,8 x tải dự báo (hiện tại), hay tải nếu mỗi xe sạc đều trong
                   thời gian đỗ d tính từ kWh xe đến THỰC TẾ (cận trên của mọi dự báo năng lượng; d = trung vị hoặc theo kWh).
Chạy:  python run_07_lp_ablation.py          (sau run_02, run_02b, run_03)  -> results/lp_ablation.csv
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import copy
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import config as C
from src import scheduling as S
from src import timeaxis as T
from run_06_pmax_sweep import load_inputs

A0 = C.LP_PEAK_ALPHA                                       # giá trị trong config (đọc lúc nạp module, trước mọi việc)
OBJ = {  # tên: (đặt giá điện = 0, phí đỉnh, khoảng đệm, dùng dự báo)
    "chỉ điện năng": (False, False, False, False),
    "chỉ công suất đỉnh": (True, True, False, False),
    "điện năng + đỉnh": (False, True, False, False),
    "+ khoảng đệm": (False, True, True, False),
    "+ dự báo (LP-rolling)": (False, True, True, True),
}
PEAK = {"không mục tiêu": None, "0,8 × tải dự báo (hiện tại)": "L",
        "năng lượng thực tế, d trung vị": "median", "năng lượng thực tế, d theo kWh": "kwh"}


def energy_flat(index, d):
    """Tải (kW) nếu mỗi xe đến trong giờ t sạc đều kWh thực nhận trong d giờ kể từ giờ đến."""
    s = pd.read_csv(C.DATA_PROC / "sessions.csv", parse_dates=["connect"])
    E = s.groupby(s.connect.dt.floor("h")).kwh_delivered.sum().reindex(index, fill_value=0.0)
    return E.rolling(d, min_periods=1).sum() / d


def job(a):
    exp, var, info, p, M, H = a
    C.BIG_M, C.HORIZON_MAX_STEPS, C.LP_PEAK_ALPHA = M, H, A0  # mỗi việc tự đặt mọi tham số (tiến trình được dùng lại)
    zero, demand, safety, use_fc = OBJ.get(var, (False, True, True, True))
    sim, dflt, fcN = load_inputs()
    fc = fcN
    if exp == "peak_target":
        kind = PEAK[var]
        C.LP_PEAK_ALPHA = None if kind is None else A0 if kind == "L" else 1.0
        if kind in ("median", "kwh"):
            s = pd.read_csv(C.DATA_PROC / "sessions.csv", parse_dates=["disconnect"])
            past = s[s.disconnect < T.utc(C.SIM_START)]          # thời gian đỗ chỉ học từ trước khoảng kiểm thử
            d = dflt[1] if kind == "median" else (past.duration_h * past.kwh_delivered).sum() / past.kwh_delivered.sum()
            fc = fcN.assign(L=energy_flat(fcN.index, max(1, int(round(d)))))
    P = S.Problem(sim, info, dflt)
    Q = copy.copy(P)
    if zero:
        Q.price = np.zeros_like(P.price)                    # LP chỉ thấy phí đỉnh; hóa đơn vẫn tính bằng giá thật (P)
    r = S.run_lp_policy(Q, p, verbose=False, demand=demand, safety=safety, fc=fc if use_fc else None)
    m = S.summarize(P, r, p)
    return {"experiment": exp, "variant": var, "info": info, "p_max_kW": p, "BIG_M": M, "horizon_h": H * S.DT, **m}


if __name__ == "__main__":
    M0, H0 = C.BIG_M, C.HORIZON_MAX_STEPS
    infos = list(C.INFO_SCENARIOS)
    jobs = ([("objective", v, i, p, M0, H0) for v in OBJ for i in infos for p in (C.P_MAX_KW, 120.0)]
            + [("big_m", f"M={M:g}", i, p, M, H0) for M in (1.0, 2.0, 5.0, 10.0, 100.0) for i in ("oracle", "predicted")
               for p in (30.0, C.P_MAX_KW, 120.0)]
            + [("horizon", f"{h:g} giờ", i, p, M0, int(h / S.DT)) for h in (4, 12, 24, 48) for i in ("oracle", "predicted")
               for p in (C.P_MAX_KW, 120.0)]
            + [("peak_target", v, i, p, M0, H0) for v in PEAK for i in infos for p in (C.P_MAX_KW, 120.0)])
    print(f"{len(jobs)} lần chạy LP ...", flush=True)
    with ProcessPoolExecutor(6) as ex:
        out = pd.DataFrame(list(ex.map(job, jobs)))
    # mục tiêu so sánh chung: hóa đơn + BIG_M gốc x kWh thiếu
    out["objective_USD"] = (out.total_cost_USD + M0 * out.unmet_energy_kWh).round(2)
    out.to_csv(C.RESULTS / "lp_ablation.csv", index=False)
    # tự kiểm tra: biến thể đầy đủ ở P_max chung phải cho đúng kết quả LP-rolling của run_03
    ref = pd.read_csv(C.RESULTS / "schedule_summary.csv")
    full = out[(out.variant == "+ dự báo (LP-rolling)")].merge(ref[ref.policy == "LP-rolling"], on=["info", "p_max_kW"], suffixes=("", "_r03"))
    gap = (full.total_cost_USD - full.total_cost_USD_r03).abs().max()
    print(f"Kiểm tra với run_03 ({len(full)} dòng): chênh chi phí lớn nhất = {gap:.3f} -> {'KHỚP' if gap < 0.01 else 'KHÔNG KHỚP'}")
    pd.set_option("display.width", 250)
    cols = ["total_cost_USD", "energy_cost_USD", "demand_cost_USD", "peak_load_kW", "unmet_energy_kWh",
            "pct_sessions_fully_charged", "objective_USD"]
    for exp in ("objective", "big_m", "horizon", "peak_target"):
        print(f"\n=== {exp}")
        print(out[out.experiment == exp].set_index(["info", "p_max_kW", "variant"])[cols].to_string())
    print("\nĐã lưu results/lp_ablation.csv")
