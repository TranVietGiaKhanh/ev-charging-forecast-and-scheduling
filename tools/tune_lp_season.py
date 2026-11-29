"""Chọn tham số LP cho một mùa giá điện bằng mô phỏng trên khoảng kiểm định (trước mọi khoảng kiểm thử).
Lưới: mức phạt khoảng đệm LP_LATE_PENALTY x bật/tắt phí đỉnh trong hàm mục tiêu; kịch bản oracle và declared.
Mục tiêu = tổng hóa đơn (tiền điện năng + phí đỉnh) + BIG_M x kWh thiếu, cộng trên mọi cấu hình.

    python tools/tune_lp_season.py --season "Mùa hè" --start 2018-06-01 --end 2018-10-01 --pmax 60 80

P_max của khoảng kiểm định được chọn để tải/công suất giống khoảng chọn mùa đông (22/02-21/03/2019, 30 và 40 kW):
tải trung bình 06-09/2018 là 26,3 kW, gấp khoảng 2 lần 13,0 kW của khoảng đó, nên dùng 60 và 80 kW.
Kết quả ghi ra results/tune_lp_<mùa>.csv."""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src import config as C
from src import scheduling as S
from src import timeaxis as T

PENALTIES = [0.0, 0.1, 0.2, 0.5]


def job(args):
    season, start, end, info, p_max, pen, demand, topup = args
    C.LP_LATE_PENALTY = {**C.LP_LATE_PENALTY, season: pen}
    C.LP_DEMAND_BY_SEASON = {**C.LP_DEMAND_BY_SEASON, season: True}       # bật/tắt bằng tham số demand bên dưới
    s = pd.read_csv(C.DATA_PROC / "sessions.csv", parse_dates=["connect", "disconnect", "done_charging", "requested_departure"])
    v0, v1 = T.utc(start), T.utc(end)
    past = s[s.disconnect < v0]
    P = S.Problem(s[(s.connect >= v0) & (s.connect < v1)], info, (past.kwh_delivered.median(), past.duration_h.median()), t0=v0)
    r = S.run_lp_policy(P, p_max, verbose=False, demand=demand, safety=pen > 0, topup=topup)
    m = S.summarize(P, r, p_max)
    return {"info": info, "p_max": p_max, "penalty": pen, "demand": demand, "cost": m["total_cost_USD"],
            "energy": m["energy_cost_USD"], "demand_cost": m["demand_cost_USD"], "unmet": m["unmet_energy_kWh"],
            "objective": m["total_cost_USD"] + C.BIG_M * m["unmet_energy_kWh"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--pmax", type=float, nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--hybrid", action="store_true", help="chọn cho Hybrid LP + LLF (run_lp_policy topup=True)")
    a = ap.parse_args()
    jobs = [(a.season, a.start, a.end, i, p, pen, d, a.hybrid) for i in ("oracle", "declared") for p in a.pmax
            for pen in PENALTIES for d in (False, True)]
    with ProcessPoolExecutor(a.workers) as ex:
        out = pd.DataFrame(list(ex.map(job, jobs)))
    pd.set_option("display.width", 200)
    print(out.round(2).to_string(index=False))
    tot = out.groupby(["penalty", "demand"])[["cost", "unmet", "objective"]].sum().round(2)
    print(tot.to_string())
    best = tot.objective.idxmin()
    tag = "_hybrid" if a.hybrid else ""
    print(f"\nChọn cho {a.season}{' (Hybrid)' if a.hybrid else ''}: LP_LATE_PENALTY = {best[0]}, phí đỉnh trong hàm mục tiêu = {best[1]}")
    out.to_csv(C.RESULTS / f"tune_lp_{'summer' if 'hè' in a.season else 'winter'}{tag}.csv", index=False)
