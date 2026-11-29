# Dự báo nhu cầu sạc và tối ưu phân bổ nguồn sạc xe điện – mã nguồn tuần 6–7

## 1. Cấu trúc thư mục (cần có)

```
ev_charging_project/
├── data/
│   ├── raw/             <- ĐẶT file JSON hoặc CSV tải từ ACN-Data vào đây (Caltech, 05/2018 - 04/2019)
│   ├── processed/       <- tự sinh: sessions.csv, hourly.csv, features.csv
│   └── demo/            <- (tùy chọn) dữ liệu giả để chạy thử
├── src/                 <- mã nguồn dùng chung (không chạy trực tiếp)
│   ├── __init__.py
│   ├── config.py        <- MỌI tham số (ngày chia train/test, P_max, giá điện, ...)
│   ├── preprocess.py    <- làm sạch, tổng hợp theo giờ, tạo đặc trưng
│   ├── forecasting.py   <- Seasonal Naive 24h, Ridge, Random Forest, MLP
│   ├── session_model.py <- dự báo kWh cần và thời gian đỗ của từng xe (kịch bản "predicted")
│   ├── scheduling.py    <- bộ mô phỏng 15 phút, FCFS/EDF/LLF, LP cuốn chiếu (có/không dùng dự báo), tối ưu biết trước
│   ├── timeaxis.py      <- giờ thực (UTC) và giờ hiển thị (địa phương)
│   ├── stats_tests.py   <- kiểm định Diebold–Mariano, bootstrap khối theo ngày
│   └── backtest.py      <- kiểm thử nhiều giai đoạn (cửa sổ cuốn chiếu)
├── results/             <- tự sinh: bảng kết quả .csv
├── figures/             <- tự sinh: hình .png
├── run_01_preprocess.py
├── run_02_forecast.py
├── run_02b_session_model.py
├── run_03_schedule.py
├── run_04_stats.py
├── run_05_backtest.py
├── run_06_pmax_sweep.py
├── run_07_lp_ablation.py
├── tools/report/        <- cập nhật số liệu trong báo cáo docs/Bao_cao_Version1.docx
└── requirements.txt
```

## 2. Cài đặt và chạy

```bash
pip install -r requirements.txt   # Python 3.14; phiên bản thư viện cố định để tái lập đúng số trong báo cáo

# đặt file JSON/CSV ACN-Data vào data/raw/ (mục 3) rồi chạy cả pipeline bằng một lệnh:
python run_all.py                # mọi bước bên dưới + test (~2 giờ); --quick: chỉ khoảng kiểm thử chính (~10 phút); --report: cập nhật báo cáo

# hoặc chạy lần lượt:
python run_01_preprocess.py      # -> data/processed/*.csv
python run_02_forecast.py        # -> results/forecast_*.csv, figures/forecast_*.png, mlp_training_curve_*.png
python run_02b_session_model.py  # -> results/session_predictions.csv, session_model_metrics.csv (~2 phút)
python run_03_schedule.py        # -> results/schedule_*.csv, figures/schedule_*.png (~3 phút, chạy song song 6 tiến trình)
python run_05_backtest.py        # -> results/backtest_*.csv (kiểm thử nhiều giai đoạn, 18 cửa sổ, ~70 phút)
python run_04_stats.py           # -> results/stats_*.csv (kiểm định thống kê, gồm cả gộp nhiều giai đoạn nếu đã chạy run_05)
python run_06_pmax_sweep.py      # -> results/pmax_sweep.csv, figures/pmax_*.png (quét P_max 30–120 kW, ~5 phút)
python run_07_lp_ablation.py     # -> results/lp_ablation.csv (thí nghiệm hàm mục tiêu LP, ~25 phút)
python make_demo_page.py         # -> docs/demo.html
python tools/report/update_report.py   # -> cập nhật số liệu, bảng, hình trong docs/Bao_cao_Version1.docx
```


Đã kiểm tra tái lập trên môi trường sạch (clone mới, venv mới chỉ cài `requirements.txt`, Python 3.14.4, Windows):
`python run_all.py --quick` cho lại đúng từng con số của `data/processed/`, `results/schedule_summary.csv`, `results/pmax_*.csv`
và mọi hình, chỉ khác cột thời gian giải LP (`mean_solve_time_s`, phụ thuộc máy).

Tùy chọn của bước 3: `--pmax 30 40` (các mức giới hạn trạm), `--skip-lp` (bỏ LP cho nhanh), `--workers 6` (số tiến trình song song; giảm nếu máy ít RAM).

## 3. Lấy dữ liệu ACN-Data

Site Caltech, **22 tháng từ 01/05/2018 đến 29/02/2020** (khoảng này đặt trong `src/config.py`: `DATA_START`, `DATA_END`).
Dừng trước 03/2020: từ đó Caltech đóng cửa vì COVID-19 nên lượng xe sạc tụt về gần 0 và làm méo dữ liệu. Khoảng kiểm thử
chính vẫn là 22/03–30/04/2019; dữ liệu 05/2019–02/2020 chỉ dùng cho kiểm thử nhiều giai đoạn (gồm mùa hè 2019).

```powershell
$env:ACN_API_TOKEN = "<token của bạn>"     # chỉ có hiệu lực trong cửa sổ PowerShell này
python download_caltech.py --start 2018-05-01 --end 2020-02-29
```

Có hai cách: tải JSON từ ev.caltech.edu/dataset (dạng `{"_meta": ..., "_items": [ ... ]}`), hoặc chạy `python download_caltech.py` (cần `ACN_API_TOKEN`, tải từng
đoạn 30 ngày ra `data/raw/caltech_*.jsonl`; vẫn đọc được các file `sessions_caltech_*.csv`. Đặt tất cả vào `data/raw/`; các file `manifest_*` được bỏ qua, phiên trùng
giữa các đoạn được loại theo `sessionID`.

## 4. Cách mã hóa dữ liệu và huấn luyện

**Chuỗi theo giờ.** N = số xe bắt đầu cắm sạc trong giờ; L = tải trạm trung bình (kW). ACN-Data chỉ có tổng kWh của phiên
nên kWh được giả định cấp đều từ lúc cắm đến `doneChargingTime`, rồi cộng dồn vào từng giờ.

**Dự báo trước 24 giờ.** Mỗi hàng huấn luyện = một giờ t cần dự báo. Đặc trưng chỉ lấy từ dữ liệu cách t ít nhất 24 giờ
(lag 24h, 48h, 168h; trung bình 7 ngày cùng giờ) cộng giờ, thứ, cuối tuần, ngày lễ. 7 ngày đầu (01–07/05/2018) chỉ làm lịch sử
còn 7632 giờ train (08/05/2018–21/03/2019) + 960 giờ test (22/03–30/04/2019); các giờ sau đó chỉ dùng cho `run_05_backtest.py`.

**Chia dữ liệu.** Theo thời gian, không xáo trộn. Tập test chỉ dùng một lần để báo cáo.

**Chọn siêu tham số (Ridge, Random Forest).** `GridSearchCV` + `TimeSeriesSplit(4)` trên tập train:
mỗi fold huấn luyện trên đoạn quá khứ và kiểm tra trên đoạn ngay sau nó; chọn bộ tham số có MAE trung bình nhỏ nhất,
sau đó huấn luyện lại trên toàn bộ tập train.

**MLP.** Vòng lặp huấn luyện tự viết (`MLPForecaster` trong `src/forecasting.py`): tách 20% cuối của train làm validation,
huấn luyện từng epoch bằng Adam, dừng sớm nếu val-loss không giảm sau 30 epoch, ghi nhớ epoch tốt nhất, huấn luyện lại trên
toàn bộ train đúng số epoch đó, lặp với 5 hạt giống và lấy trung bình dự báo. Đường cong huấn luyện: `figures/mlp_training_curve_*.png`.

**Baseline.** Seasonal Naive 24h (lặp lại giá trị giờ đó của hôm trước); không cần huấn luyện.

## 5. Mô phỏng lập lịch

* Chạy trên **đúng khoảng kiểm thử** `SIM_START`–`SIM_END` (22/03–30/04/2019), nên dự báo LP-rolling dùng luôn là ngoài mẫu.
* Bước 15 phút; mỗi phiên có cổng riêng, công suất tối đa `PORT_MAX_KW`; sạc công suất không đổi
  (số xe đồng thời lớn nhất là 51, ít hơn 54 cổng của Caltech). Bước đầu/cuối của phiên chỉ có xe một phần thời gian
  (VD cắm 08:07 thì bước 08:00–08:15 có 8/15): công suất tối đa ở bước đó = 7 kW × tỷ lệ thời gian thực có mặt, nên không
  cấp điện trước lúc cắm hay sau lúc rút.
* "Sự thật" của mỗi phiên: xe rời lúc `disconnectTime`, ngừng nhận điện khi đã đủ `kWhDelivered`. Bộ lập lịch chỉ thấy xe sau khi xe cắm sạc.
* **Ba kịch bản thông tin** (`INFO_SCENARIOS`):
  * `oracle`: bộ lập lịch biết đúng kWh cần và giờ rời, là cận trên của lập lịch online.
  * `declared`: dùng `kWhRequested`/`requestedDeparture` nếu người dùng khai báo (~31% phiên); phiên không khai báo dùng
    trung vị kWh và thời gian đỗ của các phiên trước `SIM_START`. Khai báo kWh trung vị gấp ~1,67 lần thực nhận và
    57% khai báo giờ rời lệch quá 1 giờ, nên đây là kịch bản thực tế hơn.
  * `predicted`: kWh cần và thời gian đỗ do mô hình học máy dự báo lúc xe cắm (`run_02b_session_model.py`). Đặc trưng:
    giờ đến, thứ, khai báo (nếu có) và **lịch sử của chính người dùng** (`userID`, có ở ~87% phiên trong khoảng mô phỏng;
    chỉ dùng các phiên đã kết thúc trước lúc cắm). Mô hình `HistGradientBoostingRegressor` với hàm mất mát phân vị;
    phân vị (`SESSION_Q_KWH`, `SESSION_Q_DUR`) được chọn bằng mô phỏng LP trên 8 tuần cuối của giai đoạn huấn luyện
    (`SESSION_VAL_START`), không nhìn tập kiểm thử. Dự báo kWh hơi cao và giờ rời hơi sớm giúp LP thận trọng.
* Chiến lược: `FCFS-Uncontrolled` (không giới hạn trạm), `FCFS-Capped`, `EDF`, `LLF`, `LP-rolling` (giải lại LP mỗi 15 phút; hàm mục tiêu gồm tiền điện năng, phí công suất đỉnh và khoảng đệm trước
  giờ rời, xem dưới), `LP-basic` (LP-rolling bản đầu, chỉ tiền điện năng: để đo tác dụng của hai cải tiến),
  `LP-rolling-nofc` (đúng LP-rolling nhưng không dùng dự báo: chênh lệch với LP-rolling là giá trị của dự báo),
  `LP-hybrid` (Hybrid LP + LLF, xem dưới), và `Offline-optimal`
  (một LP cho cả giai đoạn, biết trước mọi xe; là cận dưới chi phí, chỉ chạy ở kịch bản `oracle`).
* **Quét nhiều mức P_max** (`P_MAX_LIST`, mặc định 20–40 kW) để thấy đánh đổi giữa chi phí và năng lượng không đáp ứng.
* **Biểu giá khớp với dữ liệu: SCE TOU-EV-4** (Southern California Edison, biểu giá cho hệ thống sạc xe điện đo đếm riêng,
  đơn vị USD, theo giờ địa phương California). Đây là biểu giá nhóm tác giả ACN dùng với chính dữ liệu Caltech:
  [Lee et al., IEEE TSG 2021, mục VI-D, Bảng III](https://arxiv.org/abs/2012.02636) và file
  [`sce_tou_ev_4_march_2019.json` trong acnportal](https://github.com/zach401/acnportal/blob/master/acnportal/signals/tariffs/tariff_schedules/sce_tou_ev_4_march_2019.json)
  (biểu giá gốc của SCE: <https://www1.sce.com/NR/sc3/tm2/pdf/ce141-12.pdf>).

  | Ngày thường (thứ 2–6) | Mùa hè (01/06–30/09) | Mùa đông (01/10–31/05) |
  |---|---|---|
  | 0:00–8:00, 23:00–24:00 | $0,05623/kWh | $0,06087/kWh |
  | 8:00–12:00, 18:00–23:00 | $0,0925/kWh | $0,07492/kWh |
  | 12:00–18:00 (cao điểm) | $0,26668/kWh | $0,0869/kWh |
  | Cuối tuần, cả ngày | $0,05623/kWh | $0,06087/kWh |

  Phí công suất đỉnh **$15,51/kW/tháng** trên đỉnh 15 phút của tháng, được cộng vào chi phí của mọi chiến lược
  (`scheduling.daily_costs`): phí của tháng chia đều cho số ngày của tháng, tháng chỉ có một phần trong khoảng mô phỏng thì
  chỉ tính phần ngày có mặt. Khoảng kiểm thử chính (22/03–30/04/2019) thuộc mùa đông; các cửa sổ 06–09/2019 dùng giá mùa hè.
  Hệ số phạt LP tính theo USD: `BIG_M` = 10 $/kWh, `BIG_M_FORECAST` = 1 $/kWh, `EPS_EARLY` = 1e-5 $/kWh mỗi bước.
* **LP-rolling cải tiến** (`LP_DEMAND_CHARGE`, `LP_SAFETY_H`, `LP_LATE_PENALTY`):
  * phí công suất đỉnh trong hàm mục tiêu: biến z ≥ 0 là phần tải vượt đỉnh đã xảy ra trong tháng, giá
    $15,51/kW chia cho số ngày còn lại của tháng (cách của Lee et al. 2021);
  * khoảng đệm chống "cận thị": mỗi kWh sạc trong `LP_SAFETY_H` = 1 giờ cuối trước giờ rời dự kiến bị phạt thêm
    `LP_LATE_PENALTY` = 0,5 $/kWh, nên LP không dồn việc sạc sát giờ rời. Độ dài 1 giờ được chọn trong {0; 0,5; 1; 2}
    giờ trên khoảng kiểm định 22/02–21/03/2019, trước khoảng kiểm thử.
  * tham số theo mùa giá điện (`LP_LATE_PENALTY`, `LP_DEMAND_BY_SEASON`, khóa là tên mùa trong `TARIFFS`): dùng chung
    giá trị mùa đông thì mùa hè LP dồn tải vào giờ cao điểm 12–18 giờ ($0,26668/kWh). Giá trị mùa hè được chọn lại trên
    06–09/2018 (trước mọi khoảng kiểm thử) bằng `python tools/tune_lp_season.py --season "Mùa hè" --start 2018-06-01
    --end 2018-10-01 --pmax 60 80 240` (60/80 kW tương ứng 30/40 kW vì hè 2018 tải trạm gấp đôi, 240 kW là giới hạn lỏng;
    kết quả ở `results/tune_lp_summer.csv`; thêm `--hybrid` để chọn cho Hybrid): tắt phí đỉnh trong hàm mục tiêu, giữ mức
    phạt 0,5 $/kWh. Cả LP lẫn Hybrid đều ra tắt: bật phí đỉnh làm hóa đơn hè 2018 thấp hơn nhưng thiếu nhiều kWh hơn (hè 2018
    rất đông), nên đắt hơn theo mức phạt 10 $/kWh. Tương tự, `tools/tune_lp_forecast.py` chọn trên cả 30, 40 và 120 kW.
  * dùng dự báo ngoài mẫu (Random Forest, tham số `fc` của `run_lp_policy`; run_03 và run_05 truyền vào):
    phần đệm chống dồn tải chỉ bật cho xe mà dự báo còn ≥ `LP_GATE_ARRIVALS` = 0,5 xe đến trước giờ rời của nó;
    phần đệm cho độ bất định của giờ rời `LP_SAFETY_UNC_H` (declared 1 giờ, oracle và predicted 0) luôn bật;
    mục tiêu đỉnh tháng = max(đỉnh đã có, `LP_PEAK_ALPHA` = 0,8 × tải dự báo lớn nhất trong tầm nhìn): LP coi phần dưới
    mục tiêu là đã trả. Ba tham số chọn trên 25/01–21/03/2019 bằng `python tools/tune_lp_forecast.py`
    (`results/tune_lp_forecast.csv`). Bước chọn phân vị của mô hình từng xe vẫn chạy LP không có dự báo.
    Dự báo đưa vào LP là Random Forest (`FORECAST_MODEL`): `python tools/tune_lp_forecast.py --model MLP` chọn lại với MLP
    (ra cùng tham số, mục tiêu kiểm định kém hơn 0,1%), và `python tools/compare_forecast_model.py` so MLP với RF trên 18 cửa
    sổ (`results/fc_model_stats.csv`): kWh thiếu và chi phí gần như không đổi, tức MAE tốt hơn không cho lịch sạc tốt hơn.
    Tác dụng chủ yếu là giảm kWh thiếu; mục tiêu đỉnh không giảm được phí đỉnh, và ở kịch bản oracle còn làm phí đỉnh
    tăng vì LP dùng công suất tới mức tải dự báo cả khi đỉnh thực của tháng thấp hơn (mục 5.11 của báo cáo).
* Kết quả: `results/schedule_summary.csv` (mọi kịch bản × P_max), `figures/schedule_tradeoff.png` (đánh đổi theo P_max),
  `schedule_comparison.png` và `schedule_load_profile_day.png` (ở `P_MAX_KW`).
* **Hybrid LP + LLF** (`run_lp_policy(..., topup=True)`): giữ kế hoạch của LP-rolling, rồi ở mỗi bước dùng phần công
  suất còn dư dưới đỉnh tháng đã đạt (phí đỉnh đã trả) để sạc tiếp các xe còn nhận điện, xe có độ trễ cho phép nhỏ trước
  như LLF; xe tự ngừng nhận khi đầy. Không có tham số mới, không làm đỉnh tháng vượt mức đã đạt. Kiểm tra trên khoảng kiểm
  định 25/01–21/03/2019 trước khi đánh giá: `python tools/tune_hybrid.py` (`results/tune_hybrid.csv`). Gộp 18 cửa sổ
  (predicted, 40 kW), Hybrid giảm ~1.700 kWh thiếu so với LP-rolling (18/18 cửa sổ) với chi phí +0,8%, vẫn thiếu hơn LLF
  ~380 kWh; khi giới hạn lỏng nó giữ phần quản lý phí đỉnh của LP (mục 5.13 của báo cáo).
* **Độ nhạy theo P_max** (`run_06_pmax_sweep.py`): quét P_max 30–120 kW trên khoảng kiểm thử chính cho FCFS-Capped, EDF,
  LLF, LP-basic, LP-rolling, LP-rolling-nofc và tối ưu biết trước, đánh giá cùng lúc chi phí và chất lượng phục vụ (% năng lượng,
  kWh thiếu, % xe sạc đủ trước giờ rời); thử thêm mức phạt `BIG_M` gấp 10 (`results/pmax_bigm_check.csv`). In "KHỚP" nếu các
  mức trùng run_03 cho đúng số của run_03. Kết quả chính: khi biết đúng nhu cầu, từ 50 kW LP-rolling tự giữ đỉnh ~50 kW, rẻ
  hơn sạc không điều khiển ~36% mà vẫn sạc đủ mọi xe, còn các chiến lược khác dùng hết P_max; khi chỉ có ước lượng, LP vẫn để
  vài % xe không sạc đủ dù công suất dư (tăng `BIG_M` không đổi được), còn LLF sạc đủ mọi xe (mục 5.12 của báo cáo).
  `python run_06_pmax_sweep.py --windows` (sau run_05) lặp phép quét ở 40/60/80/120 kW trên 18 cửa sổ
  (`results/pmax_sweep_windows.csv`): ngoài mùa hè LP ở 120 kW vẫn tiết kiệm ~31–49%, nhưng mùa hè chỉ ~2–18% vì tham
  số mùa hè tắt phí đỉnh trong hàm mục tiêu; LP sạc đủ ít xe hơn LLF ở mọi cửa sổ khi chỉ có ước lượng.
* **Thí nghiệm hàm mục tiêu LP** (`run_07_lp_ablation.py`, khoảng kiểm thử chính): bật lần lượt từng thành phần
  (chỉ tiền điện năng, chỉ phí đỉnh, cả hai, + khoảng đệm, + dự báo), đổi `BIG_M` 1–100 $/kWh, đổi tầm nhìn 4–48 giờ, và so
  mục tiêu đỉnh từ tải dự báo với từ năng lượng xe đến thực tế. Kết quả: tiết kiệm gần như toàn bộ đến từ phí đỉnh; `BIG_M`
  và tầm nhìn trên 12 giờ gần như không đổi kết quả; mục tiêu đỉnh dù lấy từ đâu cũng chỉ là khoảng công suất miễn phí
  (mục 5.12 của báo cáo).
* Kiểm tra bất biến: `python tests/test_scheduling.py` (không vượt P_max, không cấp quá nhu cầu, tối ưu biết trước ≤ LP cuốn chiếu,
  lịch sử người dùng không rò rỉ thông tin tương lai).

## 6. Kiểm định thống kê (`run_04_stats.py`)

* **Dự báo:** kiểm định Diebold–Mariano trên sai số tuyệt đối. Dự báo trước 24 giờ nên sai số các giờ liền nhau tương quan:
  phương sai Newey–West 24 độ trễ, hiệu chỉnh mẫu nhỏ Harvey–Leybourne–Newbold, phân phối t. Các phép so sánh định sẵn, không
  chọn mô hình tốt nhất trên tập kiểm thử: mọi mô hình học máy so với Seasonal Naive 24h, và MLP so với Random Forest; cột
  `p_holm` của `results/stats_forecast_dm.csv` là p hiệu chỉnh Holm cho cả họ phép so sánh.
* **Dự báo và lập lịch:** bootstrap khối di động dạng vòng (moving block bootstrap): ghép các khối `BOOT_BLOCK_DAYS` = 7 ngày
  liên tiếp, 10.000 lần, khoảng tin cậy 95% theo phân vị. Lấy theo khối vì các ngày liền nhau phụ thuộc nhau (xe đỗ qua đêm,
  chu kỳ tuần). Ngày tính theo lịch địa phương. Cột `days_differ` cho biết bao nhiêu ngày hai chiến lược thực sự khác nhau.
* **Kiểm thử nhiều giai đoạn** (`run_05_backtest.py`, cửa sổ trong `BACKTEST_WINDOWS`): 18 cửa sổ liên tiếp 05/10/2018–29/02/2020
  (cửa sổ 22/03–30/04/2019 = khoảng kiểm thử chính; run_05 in ra "KHỚP" nếu cửa sổ này cho đúng số của run_03). Mỗi cửa sổ huấn luyện lại mọi mô hình chỉ trên dữ liệu trước nó (mô hình từng xe chọn
  phân vị trên 56 ngày ngay trước), rồi mô phỏng các chiến lược chính ở `BACKTEST_PMAX`. `run_04_stats.py` gộp mọi ngày của mọi
  cửa sổ để kiểm định (`results/stats_backtest.csv`, kèm số cửa sổ cùng chiều và nhỏ nhất/lớn nhất theo cửa sổ).
  Tham số LP mùa đông được chọn một lần trên 25/01–21/03/2019, nên 6 cửa sổ đầu (trước hoặc trùng khoảng chọn) là kiểm thử
  hồi cứu; các cột `clean_*` lặp lại kiểm định chỉ trên 12 cửa sổ từ 22/03/2019, hoàn toàn ngoài mẫu.

## 7. Cập nhật báo cáo (`tools/report/`)

```
python tools/report/update_report.py             # sau khi chạy lại run_01..run_07
python tools/report/update_report.py --no-word   # máy không có Microsoft Word
```

Đọc `results/` và `figures/`, rồi viết lại trong `docs/Bao_cao_Version1.docx` mọi con số, bảng kết quả, hình 1–10 và các câu kết
luận phụ thuộc kết quả (có/không có ý nghĩa thống kê, LP có trùng tối ưu không, ...). Phần chữ không phụ thuộc kết quả giữ nguyên,
nên vẫn sửa tay báo cáo trong Word được. Bản trước được lưu thành `docs/Bao_cao_Version1.docx.bak` (không đưa lên git). Nếu máy có
Word, script tự cập nhật mục lục; nếu không, mở báo cáo, chuột phải vào mục lục → Update Field.

* `refresh_report_us.py`: số liệu chương 1–8 (dự báo, lập lịch, biểu giá, kiểm định khoảng chính, nhận xét, phụ lục).
* `refresh_backtest.py`: đoạn về trục thời gian UTC, bootstrap khối và toàn bộ mục 5.11 (dựng lại mỗi lần chạy).
* `refresh_pmax.py`: mục 5.12 (quét P_max: Bảng 20, Hình 8–10) và các câu liên quan ở tóm tắt, nhận xét, chương 7.
* `docx_el.py`, `docx_tools.py`: tách và dựng lại đoạn văn, bảng trong `word/document.xml`, giữ định dạng (kể cả chữ đậm).
* Script tìm đoạn cần sửa theo cụm từ mở đầu của đoạn. Nếu sửa tay câu mở đầu của một đoạn có số liệu, script sẽ báo lỗi
  `KeyError` và không ghi đè báo cáo: sửa lại cụm từ đó trong script hoặc trong báo cáo.

## 8. Trang demo

```
python make_demo_page.py        # -> docs/demo.html
```

Một file HTML duy nhất, mở bằng trình duyệt (bấm đúp), **không cần mạng**: dữ liệu và Chart.js (`docs/vendor/`, giấy phép MIT)
được nhúng sẵn. Gồm 4 phần: dữ liệu, dự báo (chọn đại lượng/tuần/mô hình), lập lịch (chọn P_max, kịch bản thông tin, ngày),
đánh đổi theo P_max. Cần chạy run_01–run_03 (cả run_02b) trước. Chạy lại `make_demo_page.py` mỗi khi kết quả thay đổi.

## 9. Lưu ý

* Số phiên sau làm sạch phụ thuộc quy tắc lọc trong `clean_sessions` (xem nhật ký in ra); chỉnh `MIN_KWH` và các bước lọc nếu cần.
* `cost_saving_vs_uncontrolled_%` chỉ có ý nghĩa khi so sánh các chiến lược cùng đáp ứng đủ năng lượng; hãy đọc kèm `pct_energy_served` và `cost_per_kWh_USD` (gồm phí công suất đỉnh; tách riêng ở `energy_cost_USD`, `demand_cost_USD`).
* Phạt `EPS_EARLY` trong LP chỉ là cách phá hòa: khi hai thời điểm cùng giá thì ưu tiên sạc sớm.
* **Thời gian:** mọi mốc lưu theo giờ thực (UTC); chỉ mục các bảng theo giờ là `timestamp_utc`, cột `local_time`/`time_local`
  là giờ hiển thị. Giờ địa phương chỉ dùng cho đặc trưng lịch, khung giờ giá điện, gom ngày và hình vẽ. Ngày 04/11/2018 có
  25 giờ địa phương, 10/03/2019 có 23 giờ, không gộp và không thiếu (`python tests/test_preprocess.py`). Các mốc trong
  `config.py` viết theo giờ địa phương và được đổi bằng `timeaxis.utc()`. Trễ (lag) tính theo giờ thực.
* Mô hình từng xe và giá trị mặc định chỉ học từ các phiên đã **kết thúc** trước mốc (nhãn kWh, thời gian đỗ mới biết khi xe rời).
* `HOLIDAYS` mới chỉ có ngày lễ liên bang Mỹ; nếu biết Caltech nghỉ thêm ngày nào (ví dụ cuối tháng 12) thì thêm vào.
