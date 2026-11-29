"""
Ba thí nghiệm về cách LP-rolling đánh đổi tiền điện năng, công suất đỉnh và chất lượng phục vụ (khoảng kiểm thử chính):
  1. objective : tách từng thành phần của hàm mục tiêu: chỉ tiền điện năng (= LP-basic), chỉ công suất đỉnh (giá điện = 0),
                 cả hai, + khoảng đệm trước giờ rời, + dự báo (= LP-rolling đầy đủ).
  2. big_m     : độ nhạy theo mức phạt kWh thiếu BIG_M, nhất là khi P_max thấp.
  3. horizon   : LP-rolling đã là MPC (lập lại kế hoạch mỗi 15 phút với trạng thái mới); đây chỉ đổi THAM SỐ tầm nhìn,
                 không phải thuật toán mới.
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
from run_06_pmax_sweep import load_inputs

OBJ = {  # tên: (đặt giá điện = 0, phí đỉnh, khoảng đệm, dùng dự báo)
    "chỉ điện năng": (False, False, False, False),
    "chỉ công suất đỉnh": (True, True, False, False),
    "điện năng + đỉnh": (False, True, False, False),
    "+ khoảng đệm": (False, True, True, False),
    "+ dự báo (LP-rolling)": (False, True, True, True),
}


def job(a):
    exp, var, info, p, M, H = a
    C.BIG_M, C.HORIZON_MAX_STEPS = M, H                     # mỗi việc tự đặt mọi tham số (tiến trình được dùng lại)
    zero, demand, safety, use_fc = OBJ.get(var, (False, True, True, True))
    sim, dflt, fcN = load_inputs()
    P = S.Problem(sim, info, dflt)
    Q = copy.copy(P)
    if zero:
        Q.price = np.zeros_like(P.price)                    # LP chỉ thấy phí đỉnh; hóa đơn vẫn tính bằng giá thật (P)
    r = S.run_lp_policy(Q, p, verbose=False, demand=demand, safety=safety, fc=fcN if use_fc else None)
    m = S.summarize(P, r, p)
    return {"experiment": exp, "variant": var, "info": info, "p_max_kW": p, "BIG_M": M, "horizon_h": H * S.DT, **m,
            "objective_USD": round(m["total_cost_USD"] + C.BIG_M * m["unmet_energy_kWh"], 2) if M == C.BIG_M else np.nan}


if __name__ == "__main__":
    M0, H0 = C.BIG_M, C.HORIZON_MAX_STEPS
    infos = list(C.INFO_SCENARIOS)
    jobs = ([("objective", v, i, p, M0, H0) for v in OBJ for i in infos for p in (C.P_MAX_KW, 120.0)]
            + [("big_m", f"M={M:g}", i, p, M, H0) for M in (1.0, 2.0, 5.0, 10.0, 100.0) for i in ("oracle", "predicted")
               for p in (30.0, C.P_MAX_KW, 120.0)]
            + [("horizon", f"{h:g} giờ", i, p, M0, int(h / S.DT)) for h in (4, 12, 24, 48) for i in ("oracle", "predicted")
               for p in (C.P_MAX_KW, 120.0)])
    print(f"{len(jobs)} lần chạy LP ...", flush=True)
    with ProcessPoolExecutor(6) as ex:
        out = pd.DataFrame(list(ex.map(job, jobs)))
    # mục tiêu so sánh chung: hóa đơn + BIG_M gốc x kWh thiếu
    out["objective_USD"] = (out.total_cost_USD + M0 * out.unmet_energy_kWh).round(2)
    out.to_csv(C.RESULTS / "lp_ablation.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["total_cost_USD", "energy_cost_USD", "demand_cost_USD", "peak_load_kW", "unmet_energy_kWh",
            "pct_sessions_fully_charged", "objective_USD"]
    for exp in ("objective", "big_m", "horizon"):
        print(f"\n=== {exp}")
        print(out[out.experiment == exp].set_index(["info", "p_max_kW", "variant"])[cols].to_string())
    print("\nĐã lưu results/lp_ablation.csv")
