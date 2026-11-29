"""Mô hình dự báo N, L nào nên đưa vào LP: Random Forest (đang dùng) hay MLP (MAE thấp hơn)?
1) Chọn không nhìn tập kiểm thử: mục tiêu kiểm định tốt nhất (hóa đơn + BIG_M x kWh thiếu) của tools/tune_lp_forecast.py
   cho từng mô hình (results/tune_lp_forecast.csv, results/tune_lp_forecast_MLP.csv), mỗi mô hình với tham số chọn riêng.
2) 18 cửa sổ của run_05: LP-rolling và LP-hybrid dùng dự báo MLP (tham số chọn cho MLP), so với kết quả RF của run_05,
   bằng bootstrap khối theo ngày, gộp mọi cửa sổ và riêng các cửa sổ ngoài mẫu hoàn toàn (từ SIM_START).
    python tools/compare_forecast_model.py      # cần run_05, tune_lp_forecast.py và tune_lp_forecast.py --model MLP
Ghi results/fc_model_windows.csv (tổng theo cửa sổ) và results/fc_model_stats.csv (kiểm định)."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import numpy as np
import pandas as pd
from src import backtest as B
from src import config as C
from src import scheduling as S
from src import stats_tests as ST
import run_06_pmax_sweep as R6
import tune_lp_forecast as TL

MODELS = ("RandomForest", "MLP")
POLS = ("LP-rolling", "LP-hybrid")


def job(a):
    wid, w0, sim, defaults, fc, info, p, model, (gate, unc, alpha, coef) = a
    C.LP_GATE_ARRIVALS, C.LP_SAFETY_UNC_H, C.LP_PEAK_ALPHA, C.LP_PEAK_COEF = gate, unc, alpha, coef
    P = S.Problem(sim, info, defaults, C.TARIFF, t0=w0)
    res = [S.run_lp_policy(P, p, "LP-rolling", verbose=False, fc=fc), S.run_lp_policy(P, p, "LP-hybrid", verbose=False, fc=fc, topup=True)]
    key = {"window": wid, "info": info, "p_max_kW": p, "model": model}
    return ([{**key, **S.summarize(P, r, p)} for r in res],
            pd.concat([B._daily(P, r.load, r.delivered).assign(**key, policy=r.name) for r in res]))


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    # 1) chọn trên khoảng kiểm định
    ch = {m: TL.choose(pd.read_csv(C.RESULTS / f"tune_lp_forecast{'' if m == C.FORECAST_MODEL else '_' + m}.csv")) for m in MODELS}
    for m, (g, u, a, c, obj) in ch.items():
        print(f"{m}: gate={g}, unc={u}, alpha={a}, coef={c} -> mục tiêu kiểm định {obj:,.1f}")
    pick = min(MODELS, key=lambda m: ch[m][4])
    print(f"Chọn theo khoảng kiểm định: {pick}\n", flush=True)

    # 2) 18 cửa sổ: MLP mới chạy; RF chỉ chạy cửa sổ chính để tự kiểm tra với run_05 (còn lại dùng kết quả run_05)
    wins = {m: R6.window_inputs(m) for m in MODELS}
    jobs = [w + (i, p, "MLP", ch["MLP"][:4]) for w in wins["MLP"] for i in C.INFO_SCENARIOS for p in C.BACKTEST_PMAX]
    jobs += [w + (i, 40.0, "RandomForest", ch["RandomForest"][:4]) for w in wins["RandomForest"] if w[0] == C.SIM_START[:10]
             for i in C.INFO_SCENARIOS]
    print(f"{len(jobs)} cấu hình ...", flush=True)
    with ProcessPoolExecutor(6) as ex:
        out = list(ex.map(job, jobs))
    summ = pd.DataFrame([r for s, _ in out for r in s])
    daily = pd.concat([d for _, d in out])

    ref = pd.read_csv(C.RESULTS / "backtest_summary.csv")
    chk = summ[summ.model == "RandomForest"].merge(ref, on=["window", "info", "p_max_kW", "policy"], suffixes=("", "_r05"))
    gap = max((chk.total_cost_USD - chk.total_cost_USD_r05).abs().max(), (chk.unmet_energy_kWh - chk.unmet_energy_kWh_r05).abs().max())
    print(f"Kiểm tra RF với run_05 ({len(chk)} dòng): chênh lớn nhất = {gap:.4f} -> {'KHỚP' if gap < 0.01 else 'KHÔNG KHỚP'}")
    assert gap < 0.01

    rf = ref[ref.policy.isin(POLS) & (ref.tariff == C.TARIFF)].assign(model="RandomForest")
    allw = pd.concat([rf[summ.columns.intersection(rf.columns)], summ[summ.model == "MLP"]], ignore_index=True)
    allw.to_csv(C.RESULTS / "fc_model_windows.csv", index=False)

    # kiểm định MLP so với RF (cùng chiến lược, cùng kịch bản), gộp mọi cửa sổ và riêng cửa sổ ngoài mẫu
    bd = pd.read_csv(C.RESULTS / "backtest_daily.csv", parse_dates=["day"])
    daily["day"] = pd.to_datetime(daily.day)
    rows = []
    for pol in POLS:
        for info in C.INFO_SCENARIOS:
            for p in C.BACKTEST_PMAX:
                a = daily[(daily.model == "MLP") & (daily.policy == pol) & (daily["info"] == info) & (daily.p_max_kW == p)]
                b = bd[(bd.tariff == C.TARIFF) & (bd.policy == pol) & (bd["info"] == info) & (bd.p_max_kW == p)]
                m = a.merge(b, on=["window", "day"], suffixes=("_mlp", "_rf")).sort_values("day")
                assert len(m) == len(a) == len(b), (pol, info, p)
                clean = (m.window >= C.SIM_START[:10]).values
                for col, metric, f in (("unmet", "kWh thiếu giảm được", ST.diff), ("cost", "% tiết kiệm chi phí", ST.pct_better)):
                    X = m[[f"{col}_mlp", f"{col}_rf"]].values
                    r = {"policy": pol, "info": info, "p_max_kW": p, "metric": metric,
                         "rf_total": round(X[:, 1].sum(), 2), "mlp_total": round(X[:, 0].sum(), 2)}
                    for tag, mask in (("", np.ones(len(m), bool)), ("clean_", clean)):
                        est, lo, hi, _, _ = ST.boot_days(X[mask], f)
                        r.update({f"{tag}estimate": round(est, 3), f"{tag}CI95_low": round(lo, 3), f"{tag}CI95_high": round(hi, 3),
                                  f"{tag}significant_95": "có" if (lo > 1e-6 or hi < -1e-6) else "không"})
                    rows.append(r)
    st = pd.DataFrame(rows)
    st.to_csv(C.RESULTS / "fc_model_stats.csv", index=False)
    print(st.to_string(index=False))
    print("\nĐã lưu results/fc_model_windows.csv, fc_model_stats.csv")
