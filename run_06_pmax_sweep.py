"""
Độ nhạy theo công suất trạm P_max trên khoảng kiểm thử chính: chi phí và chất lượng phục vụ (QoS) cùng lúc, để kiểm tra
chiến lược nào rẻ hơn mà vẫn cấp đủ điện, hay chỉ rẻ vì cấp thiếu.
Chạy:  python run_06_pmax_sweep.py                    (sau run_02, run_02b, run_03; mặc định P_max = 30, 40, ..., 120 kW)
       python run_06_pmax_sweep.py --pmax 30 60 120
       python run_06_pmax_sweep.py --windows      (sau run_05: lặp trên 18 cửa sổ -> results/pmax_sweep_windows.csv)
Sinh ra: results/pmax_sweep.csv, pmax_bigm_check.csv (LP-rolling với mức phạt kWh thiếu BIG_M gấp 10),
         pmax_peak_check.csv (LP-rolling bật/tắt mục tiêu đỉnh LP_PEAK_ALPHA ở P_max lớn nhất),
         figures/pmax_cost.png, pmax_served.png, pmax_tradeoff.png
Dùng đúng hàm mô phỏng của run_03 (run_policies) và tự kiểm tra: mức P_max trùng run_03 phải cho đúng kết quả của run_03.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as C
from src import scheduling as S
from src import timeaxis as T
from src import backtest as B
from src import session_model as SM
from run_03_schedule import run_policies

WIN_PMAX = [40.0, 60.0, 80.0, 120.0]            # --windows: các mức P_max cho 18 cửa sổ của run_05
WIN_INFOS = ["oracle", "predicted"]

# màu theo chiến lược (bảng màu tham chiếu, thứ tự cố định) + hình điểm làm mã hóa phụ khi in đen trắng
STYLE = {"LP-rolling": ("#2a78d6", "o"), "LP-basic": ("#eb6834", "s"), "LLF": ("#1baf7a", "^"), "EDF": ("#eda100", "D"),
         "FCFS-Capped": ("#e87ba4", "v"), "LP-rolling-nofc": ("#008300", "P"), "Offline-optimal": ("#6250d6", "X"),
         "LP-hybrid": ("#e34948", "h")}
TRADE = ["FCFS-Capped", "LLF", "LP-basic", "LP-rolling", "LP-hybrid", "Offline-optimal"]     # ít đường hơn cho biểu đồ phân tán
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
W = 3.4                     # inch mỗi ô: hình ~10 inch, thu vào trang Word (~6 inch) chữ còn đọc được


def load_inputs():
    """Giống run_03: phiên của khoảng kiểm thử, giá trị mặc định học từ trước khoảng đó, dự báo ngoài mẫu."""
    s = pd.read_csv(C.DATA_PROC / "sessions.csv", parse_dates=["connect", "disconnect", "done_charging", "requested_departure"])
    sim0, sim1 = T.utc(C.SIM_START), T.utc(C.SIM_END)
    past = s[s["disconnect"] < sim0]
    defaults = (float(past["kwh_delivered"].median()), float(past["duration_h"].median()))
    sim = s[(s["connect"] >= sim0) & (s["connect"] < sim1)]
    sim = sim.merge(pd.read_csv(C.RESULTS / "session_predictions.csv"), on="session_id", how="left")
    sim = sim.fillna({"kwh_pred": defaults[0], "dur_pred": defaults[1]})
    fc = pd.read_csv(C.RESULTS / "forecast_predictions_test.csv", index_col=0, parse_dates=True)
    fcN = pd.DataFrame({"N": fc[f"N_{C.FORECAST_MODEL}"], "L": fc[f"L_{C.FORECAST_MODEL}"]})
    return sim, defaults, fcN


def style_ax(a):
    a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        a.spines[sp].set_color(MUTED)
    a.tick_params(colors=MUTED, labelsize=9)


def lines(ax, d, col, pols):
    for pol in pols:
        g = d[d.policy == pol]
        if len(g):
            c, m = STYLE[pol]
            ax.plot(g.p_max_kW, g[col], color=c, marker=m, ms=5, lw=1.8, label=pol)


def legend_below(fig, ax, bottom=0.16):
    """Chú thích chung dưới các ô (không đè lên dữ liệu)."""
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, bottom, 1, 1))


def plot(out, infos):
    pols = [p for p in STYLE if p in set(out.policy)]
    # 1) P_max -> tổng chi phí; đường ngang = sạc không điều khiển (không phụ thuộc P_max)
    fig, ax = plt.subplots(1, len(infos), figsize=(W * len(infos), 3.6), sharey=True, squeeze=False)
    for a, info in zip(ax[0], infos):
        d = out[out["info"] == info]
        unc = d.loc[d.policy == "FCFS-Uncontrolled", "total_cost_USD"].iloc[0]
        a.axhline(unc, color=MUTED, ls="--", lw=1.2)
        a.text(d.p_max_kW.max(), unc, "không điều khiển", color=MUTED, fontsize=8, ha="right", va="bottom")
        lines(a, d, "total_cost_USD", pols); style_ax(a)
        a.set_title(f"Kịch bản {info}", fontsize=11, color=INK); a.set_xlabel("P_max (kW)", fontsize=10)
    ax[0, 0].set_ylabel("Tổng chi phí 40 ngày (USD)", fontsize=10)
    legend_below(fig, ax[0, 0]); fig.savefig(C.FIGURES / "pmax_cost.png", dpi=150); plt.close(fig)

    # 2) P_max -> % năng lượng đáp ứng và % xe sạc đủ trước giờ rời
    fig, ax = plt.subplots(2, len(infos), figsize=(W * len(infos), 6.2), sharex=True, sharey="row", squeeze=False)
    for j, info in enumerate(infos):
        d = out[(out["info"] == info) & (out.policy != "FCFS-Uncontrolled")]
        for i, (col, lab) in enumerate([("pct_energy_served", "% năng lượng đáp ứng"),
                                        ("pct_sessions_fully_charged", "% xe sạc đủ")]):
            lines(ax[i, j], d, col, pols); style_ax(ax[i, j]); ax[i, 0].set_ylabel(lab, fontsize=10)
        ax[0, j].set_title(f"Kịch bản {info}", fontsize=11, color=INK); ax[1, j].set_xlabel("P_max (kW)", fontsize=10)
    legend_below(fig, ax[0, 0], 0.09); fig.savefig(C.FIGURES / "pmax_served.png", dpi=150); plt.close(fig)

    # 3) đánh đổi chi phí - QoS: mỗi đường nối các mức P_max của một chiến lược (nhãn P_max ở hai đầu)
    fig, ax = plt.subplots(1, len(infos), figsize=(W * len(infos), 3.6), sharey=True, squeeze=False)
    for a, info in zip(ax[0], infos):
        d = out[out["info"] == info]
        for pol in TRADE:
            g = d[d.policy == pol].sort_values("p_max_kW")
            if not len(g):
                continue
            c, m = STYLE[pol]
            a.plot(g.total_cost_USD, g.pct_energy_served, color=c, marker=m, ms=5, lw=1.4, label=pol)
            if pol == "LP-rolling":
                for k, off in ((0, (5, -10)), (-1, (0, 7))):
                    a.annotate(f"{g.p_max_kW.iloc[k]:g} kW", (g.total_cost_USD.iloc[k], g.pct_energy_served.iloc[k]),
                               textcoords="offset points", xytext=off, fontsize=8, color=MUTED)
        style_ax(a); a.set_title(f"Kịch bản {info}", fontsize=11, color=INK)
        a.set_xlabel("Tổng chi phí 40 ngày (USD)", fontsize=10)
    ax[0, 0].set_ylabel("% năng lượng đáp ứng", fontsize=10)
    legend_below(fig, ax[0, 0]); fig.savefig(C.FIGURES / "pmax_tradeoff.png", dpi=150); plt.close(fig)


def check_job(a):
    """LP-rolling với một mức phạt kWh thiếu BIG_M và một mục tiêu đỉnh LP_PEAK_ALPHA (None = tắt); C.* được đọc lúc chạy,
    mỗi việc tự đặt cả hai giá trị nên tiến trình được dùng lại không bị ảnh hưởng."""
    info, p, M, alpha = a
    C.BIG_M, C.LP_PEAK_ALPHA = M, alpha
    sim, defaults, fcN = load_inputs()
    P = S.Problem(sim, info, defaults)
    return {"info": info, "p_max_kW": p, "BIG_M": M, "peak_alpha": alpha or 0.0,
            **S.summarize(P, S.run_lp_policy(P, p, verbose=False, fc=fcN), p)}


def extra_checks(p_hi, workers=6):
    """(1) thiếu hụt của LP khi chỉ có ước lượng có phải do BIG_M quá thấp? thử phạt gấp 10.
    (2) đỉnh LP tự chọn khi không bị giới hạn có phải do mục tiêu đỉnh từ dự báo tải? tắt nó ở P_max lớn nhất."""
    infos, a0 = list(C.INFO_SCENARIOS), C.LP_PEAK_ALPHA
    bj = [(i, p, M, a0) for i in infos if i != "oracle" for p in (C.P_MAX_KW, 2 * C.P_MAX_KW) for M in (C.BIG_M, 10 * C.BIG_M)]
    pj = [(i, p_hi, C.BIG_M, a) for i in infos for a in (a0, None)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(check_job, bj + pj))
    bm, pk = pd.DataFrame(res[:len(bj)]), pd.DataFrame(res[len(bj):])
    bm.to_csv(C.RESULTS / "pmax_bigm_check.csv", index=False)
    pk.to_csv(C.RESULTS / "pmax_peak_check.csv", index=False)
    show = ["info", "p_max_kW", "BIG_M", "peak_alpha", "total_cost_USD", "demand_cost_USD", "peak_load_kW", "unmet_energy_kWh",
            "pct_sessions_fully_charged"]
    print("\nLP-rolling với BIG_M gấp 10:\n" + bm[show].to_string(index=False))
    print("\nLP-rolling bật/tắt mục tiêu đỉnh:\n" + pk[show].to_string(index=False))


def main(p_list, workers):
    sim, defaults, fcN = load_inputs()
    infos = list(C.INFO_SCENARIOS)
    probs = {i: S.Problem(sim, i, defaults) for i in infos}
    jobs = [(i, p) for i in infos for p in p_list]
    print(f"Quét P_max = {p_list} kW trên {C.SIM_START} -> {C.SIM_END} ({len(sim)} phiên), {len(jobs)} cấu hình ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = [f.result() for f in [ex.submit(run_policies, probs[i], p, False, fcN) for i, p in jobs]]
    rows = []
    for (info, p), rr in zip(jobs, res):
        t = pd.DataFrame([S.summarize(probs[info], r, p) for r in rr])
        base = t.loc[t.policy == "FCFS-Uncontrolled", "total_cost_USD"].iloc[0]
        t["cost_saving_vs_uncontrolled_%"] = (100 * (base - t.total_cost_USD) / base).round(2)
        t.insert(0, "p_max_kW", p); t.insert(0, "info", info)
        rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(C.RESULTS / "pmax_sweep.csv", index=False)

    # tự kiểm tra với run_03 ở các mức P_max chung
    ref = pd.read_csv(C.RESULTS / "schedule_summary.csv")
    m = out.merge(ref, on=["info", "p_max_kW", "policy"], suffixes=("", "_r03"))
    if len(m):
        gap = max((m.total_cost_USD - m.total_cost_USD_r03).abs().max(), (m.unmet_energy_kWh - m.unmet_energy_kWh_r03).abs().max())
        print(f"Kiểm tra với run_03 ({len(m)} dòng chung): chênh lớn nhất = {gap:.3f} -> {'KHỚP' if gap < 0.01 else 'KHÔNG KHỚP'}")
    cols = ["policy", "total_cost_USD", "demand_cost_USD", "peak_load_kW", "pct_energy_served", "pct_sessions_fully_charged",
            "unmet_energy_kWh"]
    for info in infos:
        print(f"\n[{info}]")
        print(out[out["info"] == info].pivot(index="p_max_kW", columns="policy", values="total_cost_USD").round(0).to_string())
        print(out[out["info"] == info].pivot(index="p_max_kW", columns="policy", values="pct_energy_served").round(2).to_string())
    plot(out, infos)
    extra_checks(max(p_list), workers)
    print("\nĐã lưu results/pmax_sweep.csv, pmax_bigm_check.csv, pmax_peak_check.csv và figures/pmax_*.png")


def window_inputs(model=C.FORECAST_MODEL):
    """Đầu vào của từng cửa sổ run_05: phiên, giá trị mặc định, dự báo nhu cầu từng xe (phân vị run_05 đã chọn, chỉ fit lại
    mô hình) và dự báo N, L ngoài mẫu đã lưu. Không học từ dữ liệu trong cửa sổ."""
    s = pd.read_csv(C.DATA_PROC / "sessions.csv", parse_dates=["connect", "disconnect", "done_charging", "requested_departure"])
    s = s.sort_values("connect").reset_index(drop=True)
    f = SM.session_features(s)
    bq = pd.read_csv(C.RESULTS / "backtest_session_quantiles.csv").set_index("window")
    fp = pd.read_csv(C.RESULTS / "backtest_forecast_predictions.csv", index_col=0, parse_dates=True)
    out = []
    for wid, w0, w1 in B.windows():
        tr, te = s.disconnect < w0, (s.connect >= w0) & (s.connect < w1)
        kp, dp = SM.fit_predict(s, f, tr, te, bq.loc[wid, "q_kwh"], bq.loc[wid, "q_dur"])
        sim = s[te].assign(kwh_pred=kp.round(6), dur_pred=dp.round(6))
        past = s[tr]
        defaults = (float(past["kwh_delivered"].median()), float(past["duration_h"].median()))
        win = fp[fp.window == wid]
        fc = pd.DataFrame({"N": win[f"N_{model}"], "L": win[f"L_{model}"]})
        out.append((wid, w0, sim, defaults, fc))
    return out


def window_job(a):
    wid, w0, sim, defaults, fc, info, p = a
    P = S.Problem(sim, info, defaults, C.TARIFF, t0=w0)
    res = [S.run_priority_policy(P, "fcfs", np.inf, "FCFS-Uncontrolled"), S.run_priority_policy(P, "fcfs", p, "FCFS-Capped"),
           S.run_priority_policy(P, "llf", p, "LLF"), S.run_lp_policy(P, p, "LP-rolling", verbose=False, fc=fc),
           S.run_lp_policy(P, p, "LP-basic", verbose=False, demand=False, safety=False),
           S.run_lp_policy(P, p, "LP-hybrid", verbose=False, fc=fc, topup=True)]
    t = pd.DataFrame([S.summarize(P, r, p) for r in res])
    base = t.loc[t.policy == "FCFS-Uncontrolled", "total_cost_USD"].iloc[0]
    t["cost_saving_vs_uncontrolled_%"] = (100 * (base - t.total_cost_USD) / base).round(2)
    t.insert(0, "p_max_kW", p); t.insert(0, "info", info); t.insert(0, "window", wid)
    return t


def sweep_windows(workers=6):
    """Lặp phép quét P_max trên 18 cửa sổ của run_05 (cần chạy run_05 trước)."""
    wins = window_inputs()
    jobs = [w + (i, p) for w in wins for i in WIN_INFOS for p in WIN_PMAX]
    print(f"Quét P_max = {WIN_PMAX} kW trên {len(wins)} cửa sổ, {len(jobs)} cấu hình ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        out = pd.concat(list(ex.map(window_job, jobs)), ignore_index=True)
    out.to_csv(C.RESULTS / "pmax_sweep_windows.csv", index=False)
    # tự kiểm tra: mức P_max trùng run_05 phải cho đúng kết quả của run_05
    ref = pd.read_csv(C.RESULTS / "backtest_summary.csv")
    m = out.merge(ref, on=["window", "info", "p_max_kW", "policy"], suffixes=("", "_r05"))
    gap = max((m.total_cost_USD - m.total_cost_USD_r05).abs().max(), (m.unmet_energy_kWh - m.unmet_energy_kWh_r05).abs().max())
    print(f"Kiểm tra với run_05 ({len(m)} dòng chung): chênh lớn nhất = {gap:.3f} -> {'KHỚP' if gap < 0.01 else 'KHÔNG KHỚP'}")
    pd.set_option("display.width", 250)
    for info in WIN_INFOS:
        d = out[(out["info"] == info) & (out.policy == "LP-rolling")]
        print(f"\n[{info}] LP-rolling: % tiết kiệm so với không điều khiển / % xe sạc đủ")
        print(d.pivot(index="window", columns="p_max_kW", values="cost_saving_vs_uncontrolled_%").round(1).to_string())
        print(d.pivot(index="window", columns="p_max_kW", values="pct_sessions_fully_charged").round(1).to_string())
    print("\nĐã lưu results/pmax_sweep_windows.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pmax", type=float, nargs="+", default=[float(p) for p in range(30, 121, 10)], help="các mức P_max (kW)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--windows", action="store_true", help="lặp trên 18 cửa sổ của run_05 (P_max 40, 60, 80, 120 kW)")
    a = ap.parse_args()
    sweep_windows(a.workers) if a.windows else main(a.pmax, a.workers)
