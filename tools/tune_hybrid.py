"""Kiểm tra Hybrid LP + LLF (run_lp_policy(topup=True)) trên khoảng kiểm định [SESSION_VAL_START, SIM_START), TRƯỚC khoảng
kiểm thử, so với LP-rolling: hóa đơn, kWh thiếu, % xe sạc đủ ở ba kịch bản thông tin, P_max 30, 40 và 120 kW.
Dùng đúng đầu vào của tools/tune_lp_forecast.py (dự báo ngoài mẫu của run_05, mô hình từng xe học trước khoảng kiểm định).
    python tools/tune_hybrid.py          # ghi results/tune_hybrid.csv"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from src import config as C
from src import scheduling as S
from tune_lp_forecast import setup

PMAX = [30.0, 40.0, 120.0]


def job(args):
    sim, defaults, fc, v0, info, p_max, topup = args
    P = S.Problem(sim, info, defaults, t0=v0)
    m = S.summarize(P, S.run_lp_policy(P, p_max, verbose=False, fc=fc, topup=topup), p_max)
    return {"info": info, "p_max": p_max, "policy": "LP-hybrid" if topup else "LP-rolling", "cost": m["total_cost_USD"],
            "demand_cost": m["demand_cost_USD"], "peak": m["peak_load_kW"], "unmet": m["unmet_energy_kWh"],
            "full": m["pct_sessions_fully_charged"], "objective": m["total_cost_USD"] + C.BIG_M * m["unmet_energy_kWh"]}


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    base = setup()
    jobs = [base + (i, p, t) for i in C.INFO_SCENARIOS for p in PMAX for t in (False, True)]
    with ProcessPoolExecutor(6) as ex:
        out = pd.DataFrame(list(ex.map(job, jobs)))
    out.to_csv(C.RESULTS / "tune_hybrid.csv", index=False)
    print(out.round(2).to_string(index=False))
    print(out.groupby("policy")[["cost", "unmet", "objective"]].sum().round(1))
