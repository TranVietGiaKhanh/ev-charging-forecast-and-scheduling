"""Kiểm tra nhanh các bất biến của mô phỏng lập lịch trên dữ liệu nhỏ tự tạo.
Chạy:  python -m pytest tests   hoặc   python tests/test_scheduling.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C
from src import scheduling as S
from src import timeaxis as T


def make_sessions(n=40, seed=0):
    rng = np.random.default_rng(seed)
    t0 = T.utc(C.SIM_START)
    connect = t0 + pd.to_timedelta(rng.uniform(6, 30, n), unit="h")
    dur = rng.uniform(1, 9, n)
    return pd.DataFrame({
        "session_id": range(n), "connect": connect,
        "disconnect": connect + pd.to_timedelta(dur, unit="h"),
        "kwh_delivered": rng.uniform(2, 20, n),
        # một nửa có khai báo (sai lệch so với thực tế), một nửa không
        "kwh_requested": np.where(np.arange(n) % 2 == 0, rng.uniform(2, 30, n), np.nan),
        "requested_departure": np.where(np.arange(n) % 2 == 0,
                                        connect + pd.to_timedelta(rng.uniform(1, 9, n), unit="h"), pd.NaT),
    })


def check(P, r, p_max):
    assert np.all(r.load <= p_max + 1e-6), "vượt P_max"
    assert np.all(r.delivered <= P.E + 1e-6), "cấp quá nhu cầu thật"
    assert abs(r.load.sum() * S.DT - r.delivered.sum()) < 1e-6, "tổng tải != tổng năng lượng đã cấp"


def test_invariants_and_offline_is_lower_bound():
    s = make_sessions()
    p_max = 30.0
    s["kwh_pred"], s["dur_pred"] = 8.0, 3.0
    fc = pd.DataFrame({"N": 1.5, "L": 20.0}, index=pd.date_range(T.utc(C.SIM_START), periods=48, freq="h"))
    for info in ["oracle", "declared", "predicted"]:
        P = S.Problem(s, info, defaults=(8.0, 5.0))
        for r in [S.run_priority_policy(P, "edf", p_max), S.run_priority_policy(P, "llf", p_max),
                  S.run_lp_policy(P, p_max, verbose=False), S.run_lp_policy(P, p_max, verbose=False, fc=fc),
                  S.run_lp_policy(P, p_max, verbose=False, fc=fc, topup=True)]:
            check(P, r, p_max)
    P = S.Problem(s, "oracle")
    off = S.run_offline_optimum(P, p_max)
    check(P, off, p_max)
    # hóa đơn thật (tiền điện năng + phí công suất đỉnh) + phạt kWh thiếu; sai số cho phép = phần phá hòa EPS_EARLY
    cost = lambda r: S.summarize(P, r, p_max)["total_cost_USD"] + C.BIG_M * (P.E - r.delivered).sum()
    for lp in [S.run_lp_policy(P, p_max, verbose=False), S.run_lp_policy(P, p_max, verbose=False, demand=False, safety=False),
               S.run_lp_policy(P, p_max, verbose=False, fc=fc), S.run_lp_policy(P, p_max, verbose=False, topup=True)]:
        assert cost(off) <= cost(lp) + 0.01, "tối ưu biết trước phải là cận dưới của LP cuốn chiếu"


def test_demand_aware_lp_flattens_peak():
    # 4 xe đỗ cả ngày, mỗi xe cần 10 kWh: LP biết phí đỉnh trải đều công suất thay vì sạc dồn cùng lúc
    t0 = T.utc(C.SIM_START) + pd.Timedelta(hours=8)
    s = pd.DataFrame({"session_id": range(4), "connect": [t0] * 4, "disconnect": [t0 + pd.Timedelta(hours=8)] * 4,
                      "kwh_delivered": [10.0] * 4, "kwh_requested": np.nan, "requested_departure": pd.NaT})
    P = S.Problem(s, "oracle")
    flat, basic = S.run_lp_policy(P, 40.0, verbose=False), S.run_lp_policy(P, 40.0, verbose=False, demand=False, safety=False)
    assert abs(flat.delivered.sum() - 40) < 1e-6 and abs(basic.delivered.sum() - 40) < 1e-6
    assert flat.load.max() < basic.load.max() - 1, (flat.load.max(), basic.load.max())


def test_forecast_gate_turns_off_buffer_without_arrivals():
    # dự báo không còn xe nào đến -> phần đệm chống dồn tải tắt; oracle không có phần đệm cho độ bất định -> như không đệm.
    # L dự báo = 0 nên mục tiêu đỉnh không đổi gì.
    s = make_sessions()
    P = S.Problem(s, "oracle", defaults=(8.0, 5.0))
    fc = pd.DataFrame({"N": 0.0, "L": 0.0}, index=pd.date_range(T.utc(C.SIM_START), periods=60, freq="h"))
    if C.LP_GATE_ARRIVALS > 0 and C.LP_SAFETY_UNC_H["oracle"] == 0:
        a, b = S.run_lp_policy(P, 30.0, verbose=False, fc=fc), S.run_lp_policy(P, 30.0, verbose=False, safety=False)
        assert np.allclose(a.load, b.load)


def test_hybrid_tops_up_without_raising_the_monthly_peak():
    # thứ Sáu 08:00: 8 xe khai báo đúng, đỗ 3 giờ -> đỉnh tháng chạm 40 kW. Thứ Hai 16:00 (giờ cao điểm): 4 xe khai báo đỗ 8 giờ
    # nhưng rời lúc 19:00; LP chờ qua 18:00 cho rẻ nên các xe này rời khi chưa đủ. Hybrid dùng công suất dư dưới đỉnh tháng đã
    # đạt để sạc ngay, nên cấp nhiều hơn mà đỉnh không vượt đỉnh của LP.
    t0 = T.utc(C.SIM_START) + pd.Timedelta(hours=8)          # SIM_START là thứ Sáu 22/03/2019
    conn = [t0] * 8 + [t0 + pd.Timedelta(days=3, hours=8)] * 4
    stay = [3] * 8 + [3] * 4
    decl = [3] * 8 + [8] * 4
    s = pd.DataFrame({"session_id": range(12), "connect": conn,
                      "disconnect": [c + pd.Timedelta(hours=h) for c, h in zip(conn, stay)],
                      "kwh_delivered": [20.0] * 8 + [10.0] * 4, "kwh_requested": [20.0] * 8 + [10.0] * 4,
                      "requested_departure": [c + pd.Timedelta(hours=h) for c, h in zip(conn, decl)]})
    P = S.Problem(s, "declared", defaults=(8.0, 5.0))
    lp, hy = S.run_lp_policy(P, 40.0, verbose=False), S.run_lp_policy(P, 40.0, verbose=False, topup=True)
    check(P, hy, 40.0)
    assert hy.delivered.sum() > lp.delivered.sum() + 1, (hy.delivered.sum(), lp.delivered.sum())
    assert hy.load.max() <= lp.load.max() + 1e-6, (hy.load.max(), lp.load.max())


def test_lp_parameters_follow_price_season():
    # tham số LP theo mùa: bước mùa hè dùng mức phạt/bật-tắt phí đỉnh của mùa hè; tắt phí đỉnh thì demand=True không đổi gì
    t0 = T.utc("2019-07-08 08:00")
    s = pd.DataFrame({"session_id": range(4), "connect": [t0] * 4, "disconnect": [t0 + pd.Timedelta(hours=8)] * 4,
                      "kwh_delivered": [10.0] * 4, "kwh_requested": np.nan, "requested_departure": pd.NaT})
    P = S.Problem(s, "oracle", t0=t0)
    assert (P.late_pen == C.LP_LATE_PENALTY["Mùa hè"]).all() and (P.demand_on == C.LP_DEMAND_BY_SEASON["Mùa hè"]).all()
    if not C.LP_DEMAND_BY_SEASON["Mùa hè"]:
        on, off = S.run_lp_policy(P, 40.0, verbose=False, demand=True), S.run_lp_policy(P, 40.0, verbose=False, demand=False)
        assert np.allclose(on.load, off.load)


def test_partial_steps_follow_real_presence():
    # xe cắm 08:07, rời 09:08 (61 phút), cần nhiều hơn mức có thể nạp -> tối đa 7 kW x 61/60 giờ
    t0 = T.utc(C.SIM_START)
    s = pd.DataFrame({"session_id": [0], "connect": [t0 + pd.Timedelta(hours=8, minutes=7)],
                      "disconnect": [t0 + pd.Timedelta(hours=9, minutes=8)], "kwh_delivered": [20.0],
                      "kwh_requested": [np.nan], "requested_departure": [pd.NaT]})
    P = S.Problem(s, "oracle", defaults=(8.0, 5.0))
    e_max = 7.0 * 61 / 60
    assert abs(P.E[0] - e_max) < 1e-9
    k0 = P.start[0]                                            # bước 08:00-08:15: chỉ có mặt 8/15
    for r in [S.run_priority_policy(P, "fcfs", np.inf), S.run_lp_policy(P, 30.0, verbose=False),
              S.run_offline_optimum(P, 30.0)]:
        assert abs(r.delivered[0] - e_max) < 1e-6, (r.name, r.delivered[0])
        assert r.load[k0] <= 7.0 * 8 / 15 + 1e-6 and r.load[:k0].sum() == 0
        assert r.load[P.end[0] - 1] <= 7.0 * 8 / 15 + 1e-6    # bước 09:00-09:15: chỉ có mặt 8/15
    Pd = S.Problem(s, "declared", defaults=(8.0, 0.5))          # bộ lập lịch tưởng xe rời sớm hơn
    r = S.run_lp_policy(Pd, 30.0, verbose=False)
    assert r.delivered[0] <= e_max + 1e-6 and r.load[k0] <= 7.0 * 8 / 15 + 1e-6


def test_tariff_bands():
    # SCE TOU-EV-4 (giờ địa phương): mùa đông T2 25/03/2019, T7 30/03/2019; mùa hè T3 10/07/2018
    t = pd.DatetimeIndex(["2019-03-25 03:00", "2019-03-25 08:00", "2019-03-25 14:00", "2019-03-25 20:00",
                          "2019-03-25 23:30", "2019-03-30 14:00", "2018-07-10 14:00", "2018-07-10 11:45"])
    price, peak = S.tariff_bands(t, C.TARIFFS["SCE_TOU_EV_4"])
    assert list(price) == [0.06087, 0.07492, 0.0869, 0.07492, 0.06087, 0.06087, 0.26668, 0.0925]
    assert list(peak) == [False, False, True, False, False, False, True, False]
    # trục giờ thực (UTC) được đổi sang giờ địa phương: 21:00 UTC = 14:00 PDT -> cao điểm
    p2, k2 = S.tariff_bands(pd.DatetimeIndex(["2019-03-25 21:00"], tz="UTC"), C.TARIFFS["SCE_TOU_EV_4"])
    assert list(p2) == [0.0869] and list(k2) == [True]


def test_demand_charge_is_monthly_peak_spread_over_days():
    day = pd.to_datetime(["2019-04-01"] * 2 + ["2019-04-02"] * 2)
    d = S.daily_costs(day, np.array([0.1, 0.1, 0.1, 0.1]), np.array([10.0, 30.0, 20.0, 0.0]), demand_charge=15.0)
    assert np.allclose(d["energy"], [(10 + 30) * 0.1 * S.DT, 20 * 0.1 * S.DT])
    assert np.allclose(d["demand"], [15.0 * 30 / 30] * 2)            # đỉnh tháng 4 = 30 kW, chia cho 30 ngày


def test_session_history_has_no_leakage():
    from src.session_model import session_features
    t = pd.Timestamp("2019-01-07 16:00", tz="UTC")
    s = pd.DataFrame({"user_id": ["u", "u", "u", None],
                      "connect": [t, t + pd.Timedelta(hours=1), t + pd.Timedelta(days=1), t],
                      "disconnect": [t + pd.Timedelta(hours=5), t + pd.Timedelta(hours=6),
                                     t + pd.Timedelta(days=1, hours=4), t + pd.Timedelta(hours=2)],
                      "kwh_delivered": [10.0, 4.0, 6.0, 3.0], "kwh_requested": np.nan,
                      "requested_departure": pd.NaT}).sort_values("connect")
    s["duration_h"] = (s.disconnect - s.connect).dt.total_seconds() / 3600
    f = session_features(s)
    # phiên thứ 2 cắm khi phiên 1 chưa kết thúc -> chưa được thấy lịch sử; phiên thứ 3 thấy cả 2
    assert list(f.loc[[0, 1, 2, 3], "u_n"]) == [0, 0, 2, 0]
    assert f.loc[2, "u_med_kwh"] == 7.0 and f.loc[2, "u_last_kwh"] == 4.0


if __name__ == "__main__":
    test_tariff_bands(); test_invariants_and_offline_is_lower_bound(); test_session_history_has_no_leakage()
    test_partial_steps_follow_real_presence(); test_demand_charge_is_monthly_peak_spread_over_days()
    test_demand_aware_lp_flattens_peak(); test_lp_parameters_follow_price_season()
    test_forecast_gate_turns_off_buffer_without_arrivals(); test_hybrid_tops_up_without_raising_the_monthly_peak()
    print("OK")
