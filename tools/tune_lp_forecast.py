"""Chọn tham số các phần LP dùng dự báo, trên khoảng kiểm định [SESSION_VAL_START, SIM_START) (trước khoảng kiểm thử chính).
  Bước 1: LP_GATE_ARRIVALS (bật phần đệm chống dồn tải khi dự báo còn xe đến) và LP_SAFETY_UNC_H theo kịch bản thông tin.
  Bước 2: mục tiêu đỉnh tháng LP_PEAK_ALPHA, LP_PEAK_COEF (với tham số bước 1).
Mục tiêu = tổng (hóa đơn + BIG_M x kWh thiếu) trên ba kịch bản thông tin và P_max 30, 40 kW.
Dự báo: Random Forest ngoài mẫu của run_05 cho hai cửa sổ backtest phủ khoảng kiểm định (cần chạy run_05 trước).
    python tools/tune_lp_forecast.py          # ghi results/tune_lp_forecast.csv"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src import config as C
from src import scheduling as S
from src import session_model as SM
from src import timeaxis as T

PMAX = [30.0, 40.0, 120.0]          # 120 kW: giới hạn lỏng, để thấy tác dụng của mục tiêu đỉnh khi không bị P_max cắt
GATES = [0.0, 0.5, 1.0, 2.0]
UNC = [0.0, 1.0, 2.0, 3.0]
ALPHAS = [None, 0.4, 0.5, 0.6, 0.8]


def setup():
    v0, v1 = T.utc(C.SESSION_VAL_START), T.utc(C.SIM_START)
    s = pd.read_csv(C.DATA_PROC / "sessions.csv", parse_dates=["connect", "disconnect", "done_charging", "requested_departure"])
    s = s.sort_values("connect").reset_index(drop=True)
    f = SM.session_features(s)
    ch = json.loads((C.RESULTS / "session_model_choice.json").read_text(encoding="utf-8"))
    tr, va = s.disconnect < v0, (s.connect >= v0) & (s.connect < v1)
    kp, dp = SM.fit_predict(s, f, tr, va, ch["q_kwh"], ch["q_dur"])
    sim = s[va].assign(kwh_pred=kp.round(6), dur_pred=dp.round(6))
    past = s[tr]
    defaults = (float(past.kwh_delivered.median()), float(past.duration_h.median()))
    bp = pd.read_csv(C.RESULTS / "backtest_forecast_predictions.csv", index_col=0, parse_dates=True)
    bp = bp[(bp.index >= v0) & (bp.index < v1)]
    fc = pd.DataFrame({"N": bp[f"N_{C.FORECAST_MODEL}"], "L": bp[f"L_{C.FORECAST_MODEL}"]})
    assert len(fc) == int((v1 - v0) / pd.Timedelta(hours=1)), "thiếu dự báo cho khoảng kiểm định: chạy run_05 trước"
    return sim, defaults, fc, v0


def job(args):
    sim, defaults, fc, v0, info, p_max, gate, unc, alpha, coef = args
    C.LP_GATE_ARRIVALS, C.LP_PEAK_ALPHA, C.LP_PEAK_COEF = gate, alpha, coef
    C.LP_SAFETY_UNC_H = {**C.LP_SAFETY_UNC_H, info: unc}
    P = S.Problem(sim, info, defaults, t0=v0)
    m = S.summarize(P, S.run_lp_policy(P, p_max, verbose=False, fc=fc), p_max)
    return {"info": info, "p_max": p_max, "gate": gate, "unc_h": unc, "alpha": alpha, "coef": coef,
            "cost": m["total_cost_USD"], "demand_cost": m["demand_cost_USD"], "peak": m["peak_load_kW"],
            "unmet": m["unmet_energy_kWh"], "objective": m["total_cost_USD"] + C.BIG_M * m["unmet_energy_kWh"]}


def run(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame(list(ex.map(job, jobs)))


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    sim, defaults, fc, v0 = setup()
    base = (sim, defaults, fc, v0)
    # bước 1: cổng dự báo x phần đệm cho độ bất định (oracle không cần phần sau)
    j1 = [base + (i, p, g, u, None, "proxy") for i in C.INFO_SCENARIOS for p in PMAX for g in GATES
          for u in ([0.0] if i == "oracle" else UNC)]
    r1 = run(j1, 6).assign(stage=1)
    per = r1.groupby(["gate", "info", "unc_h"]).objective.sum()
    best_u = per.groupby(["gate", "info"]).min()                     # với mỗi cổng: phần đệm tốt nhất của từng kịch bản
    gate = float(best_u.groupby("gate").sum().idxmin())
    unc = {i: float(per.loc[gate].loc[i].idxmin()) for i in C.INFO_SCENARIOS}
    print(per.unstack("unc_h").round(0).to_string())
    print(f"\nBước 1 chọn: LP_GATE_ARRIVALS = {gate}, LP_SAFETY_UNC_H = {unc}\n", flush=True)
    # bước 2: mục tiêu đỉnh tháng
    C.LP_SAFETY_UNC_H = unc
    j2 = [base + (i, p, gate, unc[i], a, c) for i in C.INFO_SCENARIOS for p in PMAX for a in ALPHAS
          for c in ("proxy", "full")]
    r2 = run(j2, 6).assign(stage=2)
    r2["alpha"] = r2.alpha.fillna(0.0)
    tot = r2.groupby(["alpha", "coef"])[["cost", "demand_cost", "unmet", "objective"]].sum().round(1)
    print(tot.to_string())
    a, c = tot.objective.idxmin()
    print(f"\nBước 2 chọn: LP_PEAK_ALPHA = {a or None}, LP_PEAK_COEF = '{c}'")
    pd.concat([r1, r2]).to_csv(C.RESULTS / "tune_lp_forecast.csv", index=False)
