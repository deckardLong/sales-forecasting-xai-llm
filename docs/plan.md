# Kế hoạch dự án: Sales Forecasting trên Favorita + XAI + LLM

Tài liệu mô tả các bước thực hiện, cấu trúc thư mục, kiến trúc hệ thống và các ý tưởng dùng Pandas / NumPy / Matplotlib cho dự án dự báo doanh số trên bộ dữ liệu **Corporación Favorita Grocery Sales Forecasting** (Kaggle), kết hợp giải thích mô hình (XAI) và LLM.

> Lưu ý: mô tả cột/ý nghĩa dữ liệu bên dưới dựa trên hiểu biết về cuộc thi, nên hãy đối chiếu lại với tab **Data** trên Kaggle ngay ở bước đầu (xem mục 3). Những chỗ chưa chắc chắn được ghi rõ là "cần kiểm tra bằng code".

---

## 1. Mục tiêu và phạm vi

**Bài toán gốc:** dự báo `unit_sales` cho từng cặp (cửa hàng, sản phẩm) trong 16 ngày tiếp theo (16/08/2017 – 31/08/2017) dựa trên lịch sử từ 01/01/2013 đến 15/08/2017.

**Mục tiêu của đồ án (3 lớp):**

| Lớp | Mục tiêu | Đầu ra |
|---|---|---|
| 1. Forecasting | Mô hình dự báo 16 ngày, đánh giá bằng chỉ số của cuộc thi (NWRMSLE) | Mô hình + bảng so sánh với baseline |
| 2. XAI | Giải thích toàn cục và cục bộ (SHAP) vì sao mô hình dự báo như vậy | Biểu đồ + "bảng sự kiện giải thích" dạng JSON |
| 3. LLM | Biến kết quả XAI thành lời giải thích tiếng Việt/Anh cho người dùng nghiệp vụ, có kiểm chứng chống bịa (hallucination) | Module narrator + bộ đánh giá chất lượng giải thích |

**Điểm khác biệt có thể nêu trong luận văn:** nghiên cứu trước đó đã có forecasting + SHAP (trên M5/Favorita) và SHAP → LLM (trên dữ liệu tabular tổng quát), nhưng chưa có bài ghép đủ cả ba bước trên dữ liệu doanh số bán lẻ. Đồ án của bạn lấp đúng khoảng trống này.

### 1.1. Thu hẹp phạm vi để chạy được trên máy cá nhân

File `train.csv` rất lớn (cỡ ~125 triệu dòng, vài GB), nên chia hai mức:

- **Mức A (khuyến nghị cho luận văn):** chỉ lấy khoảng 12–18 tháng gần nhất (ví dụ từ 2016-01-01), và/hoặc một nhóm cửa hàng (một vài `cluster`) và top-N sản phẩm bán nhiều nhất hoặc một vài `family`. Chạy thoải mái trên laptop 16 GB RAM.
- **Mức B (mở rộng):** dùng toàn bộ dữ liệu, đọc theo chunk, lưu Parquet, huấn luyện trên danh sách chuỗi đã lọc.

Mọi quyết định lọc phải được ghi vào file config (không hard-code trong code) để báo cáo được tính tái lập.

---

## 2. Kiến trúc tổng thể

```
┌────────────┐   ┌────────────┐   ┌──────────────┐   ┌────────────────┐
│ Raw CSV    │──▶│ Ingestion  │──▶│ Cleaning &   │──▶│ Feature        │
│ (Kaggle)   │   │ → Parquet  │   │ Preprocessing│   │ Engineering    │
└────────────┘   └────────────┘   └──────────────┘   └───────┬────────┘
                                                             │
                     ┌───────────────────────────────────────┘
                     ▼
            ┌─────────────────┐    ┌────────────────┐    ┌───────────────┐
            │ Validation /    │──▶ │ Model training │──▶ │ Evaluation    │
            │ Backtest splits │    │ (Baseline +    │    │ (NWRMSLE,     │
            │                 │    │  LightGBM)     │    │  per segment) │
            └─────────────────┘    └───────┬────────┘    └───────────────┘
                                           │ model + predictions
                                           ▼
                                ┌─────────────────────┐
                                │ XAI layer           │
                                │ SHAP global + local │
                                │ → "facts JSON"      │
                                └──────────┬──────────┘
                                           │ facts JSON (nguồn sự thật duy nhất)
                                           ▼
                        ┌─────────────────────────────────────┐
                        │ LLM layer (LangChain / LangGraph)   │
                        │ prompt + structured output          │
                        │ → validator (số liệu, dấu, tên biến)│
                        │ → (tuỳ chọn) LLM-as-judge           │
                        └──────────┬──────────────────────────┘
                                   ▼
                      Giải thích ngôn ngữ tự nhiên + báo cáo / demo UI
```

**Nguyên tắc thiết kế quan trọng:**

1. **LLM không được tự suy luận về mô hình.** LLM chỉ "chuyển đổi" facts JSON (do SHAP và dữ liệu sinh ra) thành văn bản. Mọi con số trong câu trả lời phải truy ngược được về facts JSON. Đây là cách giảm hallucination chính, và là điểm mà các nghiên cứu về SHAP → LLM đều nhấn mạnh.
2. **Tách lớp rõ ràng:** mỗi lớp (data, features, models, xai, llm) chạy độc lập, giao tiếp qua file (Parquet/JSON) hoặc hàm có schema rõ ràng, để dễ test và dễ thay thế (ví dụ đổi LightGBM sang XGBoost hoặc đổi LLM).
3. **Ưu tiên thư viện có sẵn** thay vì tự viết: `lightgbm`, `shap`, `optuna`, `langchain`/`langgraph`, `pydantic`, `pyarrow`. Pandas/NumPy/Matplotlib dùng cho xử lý và trực quan hoá.

---

## 3. Dữ liệu cần dùng

Tải bằng Kaggle CLI sau khi đã tham gia cuộc thi và chấp nhận điều khoản trên trang cuộc thi:

```bash
kaggle competitions download -c favorita-grocery-sales-forecasting -p data/raw
```

Một số file có thể được nén dạng `.7z` (cần `py7zr` hoặc công cụ 7-Zip để giải nén). Cuộc thi đã kết thúc nên nhãn tập test không công khai: hãy dựa chủ yếu vào **validation nội bộ** (mục 7); nếu Kaggle còn cho late submission thì dùng thêm như một con số tham khảo.

| File | Nội dung chính | Vai trò trong dự án |
|---|---|---|
| `train.csv` | `id, date, store_nbr, item_nbr, unit_sales, onpromotion` | Bảng sự kiện chính; mục tiêu là `unit_sales` |
| `test.csv` | `id, date, store_nbr, item_nbr, onpromotion` (16 ngày tương lai) | Cho biết **cặp (store, item) nào cần dự báo** và `onpromotion` tương lai |
| `stores.csv` | `store_nbr, city, state, type, cluster` | Metadata cửa hàng (đặc trưng tĩnh) |
| `items.csv` | `item_nbr, family, class, perishable` | Metadata sản phẩm; `perishable` quyết định **trọng số** trong chỉ số |
| `transactions.csv` | số giao dịch theo cửa hàng-ngày | Chỉ có ở quá khứ, **không có trong tương lai** → chỉ dùng dạng lag |
| `oil.csv` | giá dầu theo ngày (`dcoilwtico`) | Biến kinh tế vĩ mô (Ecuador phụ thuộc dầu mỏ); có ngày thiếu |
| `holidays_events.csv` | ngày lễ/sự kiện: `type, locale, locale_name, description, transferred` | Đặc trưng lịch **và là nguồn text tự nhiên** cho lớp LLM |

**Những đặc điểm dữ liệu cần nắm trước khi làm (kiểm chứng bằng code ở bước EDA):**

- `unit_sales` có thể **âm** (trả hàng). Chỉ số cuộc thi coi giá trị âm như 0.
- `train.csv` **chỉ chứa dòng có phát sinh bán hàng**; cặp (store, item, date) vắng mặt có thể nghĩa là bán bằng 0, hết hàng hoặc sản phẩm chưa/không còn được bán. Đây là vấn đề trung tâm của tiền xử lý.
- `onpromotion` có giá trị thiếu ở giai đoạn đầu của dữ liệu → cần kiểm tra tỷ lệ thiếu theo thời gian, không được tự ý điền 0 mà không phân biệt "không khuyến mãi" với "không biết".
- `unit_sales` của sản phẩm cân theo kg có thể là số thực, không phải số nguyên.
- Một số ngày cửa hàng đóng cửa hàng loạt (ví dụ 25/12, 01/01) nên không có dòng nào.
- Có sự kiện đặc biệt cần chú ý: **động đất Ecuador ngày 16/04/2016** (ảnh hưởng doanh số và lịch sự kiện), và **lương khu vực công trả vào ngày 15 và cuối tháng** (ảnh hưởng nhu cầu).

**Chỉ số đánh giá (NWRMSLE):**

```
NWRMSLE = sqrt( Σ w_i · (ln(ŷ_i + 1) − ln(y_i + 1))² / Σ w_i )
w_i = 1.25 nếu sản phẩm perishable, 1.00 nếu không
```

Vì chỉ số dùng `ln(x + 1)`, nên huấn luyện trên `log1p(unit_sales)` bằng loss RMSE là tự nhiên nhất.

*(Tuỳ chọn tiện lợi)* Thư viện `datasetsforecast` của Nixtla có sẵn bản Favorita đã xử lý (tiện cho thử nghiệm nhanh). Nên giữ pipeline riêng trên dữ liệu Kaggle để kiểm soát từng bước tiền xử lý và có nội dung để viết vào luận văn.

---

## 4. Cấu trúc thư mục đề xuất

Mỗi file nhỏ, một trách nhiệm, chia theo thư mục từng mối quan tâm (data / features / models / xai / llm...):

```
favorita-forecasting-xai-llm/
├── README.md
├── pyproject.toml                  # hoặc requirements.txt
├── .gitignore                      # bỏ data/, models/, .env
├── .env.example                    # khoá API LLM (không commit khoá thật)
│
├── configs/
│   ├── data.yaml                   # đường dẫn, khoảng ngày, bộ lọc store/item
│   ├── preprocessing.yaml          # quy tắc xử lý âm, thiếu, điền 0
│   ├── features.yaml               # danh sách lag, cửa sổ rolling, nhóm biến
│   ├── model.yaml                  # tham số LightGBM, số horizon
│   ├── validation.yaml             # mốc cắt các fold
│   ├── xai.yaml                    # số mẫu giải thích, nhóm biến, top-k
│   └── llm.yaml                    # model, nhiệt độ, ngôn ngữ, prompt version
│
├── data/                           # KHÔNG commit
│   ├── raw/                        # CSV gốc từ Kaggle
│   ├── interim/                    # Parquet sau khi đọc theo chunk, đã lọc
│   ├── processed/                  # bảng sạch, bảng đặc trưng
│   └── external/                   # dữ liệu ngoài (nếu có)
│
├── notebooks/
├── 01_eda.ipynb                 # gồm cả phần kiểm tra tổng quan dữ liệu sau ingest
├── 02_preprocessing.ipynb       # làm sạch + tạo lưới + (xem ghi chú bên dưới)
├── 03_model_training.ipynb      # baseline + LightGBM + tuning
├── 04_evaluation.ipynb          # NWRMSLE theo fold, theo phân khúc, phần dư
├── 05_explainability.ipynb      # SHAP toàn cục + cục bộ + what-if
├── 06_llm_explanation.ipynb     # facts JSON → narrator → validator → đánh giá
└── 07_end_to_end_demo.ipynb     # (tuỳ chọn) chọn store/item/date → dự báo + giải thích
│
├── src/favorita/
│   ├── config/
│   │   └── loader.py               # đọc YAML → object cấu hình
│   ├── data/
│   │   ├── schema.py               # dtype, tên cột chuẩn cho từng file
│   │   ├── ingest.py               # CSV → Parquet theo chunk
│   │   ├── subset.py               # lọc khoảng ngày, store, item
│   │   └── load.py                 # hàm đọc Parquet đã chuẩn hoá
│   ├── eda/
│   │   ├── summary.py              # thống kê mô tả, kiểm tra chất lượng
│   │   ├── time_patterns.py        # xu hướng, mùa vụ, tuần/tháng
│   │   ├── promo_analysis.py
│   │   ├── calendar_analysis.py
│   │   └── external_analysis.py    # dầu, transactions
│   ├── preprocessing/
│   │   ├── returns.py              # xử lý giá trị âm
│   │   ├── missing_promo.py        # xử lý onpromotion thiếu
│   │   ├── densify.py              # tạo lưới (store,item,date), điền 0
│   │   ├── oil.py                  # nội suy giá dầu
│   │   └── holidays.py             # chuẩn hoá holiday, xử lý transferred
│   ├── features/
│   │   ├── target.py               # log1p, tạo nhãn theo horizon
│   │   ├── lags.py                 # lag theo (store,item)
│   │   ├── rolling.py              # trung bình/độ lệch chuẩn cuộn
│   │   ├── calendar.py             # thứ, ngày trong tháng, ngày lương
│   │   ├── promo.py                # onpromotion hiện tại, tổng 7/14 ngày
│   │   ├── holiday_flags.py
│   │   ├── static_meta.py          # store/item metadata, encoding
│   │   ├── macro.py                # dầu (lag), transactions (lag)
│   │   ├── groups.py               # ánh xạ feature → nhóm (cho SHAP theo nhóm)
│   │   └── assemble.py             # ghép toàn bộ bảng đặc trưng
│   ├── validation/
│   │   └── splits.py               # tạo fold theo thời gian
│   ├── models/
│   │   ├── baselines.py            # naive, seasonal naive, moving average
│   │   ├── lgbm_trainer.py
│   │   ├── tuning.py               # Optuna
│   │   └── io.py                   # lưu/nạp mô hình
│   ├── evaluation/
│   │   ├── metrics.py              # NWRMSLE và các chỉ số phụ
│   │   ├── segment_report.py       # lỗi theo family/store/ngày
│   │   └── backtest.py
│   ├── xai/
│   │   ├── shap_global.py          # mean|SHAP|, beeswarm
│   │   ├── shap_local.py           # giải thích từng dự báo
│   │   ├── grouped.py              # gộp SHAP theo nhóm biến
│   │   ├── what_if.py              # đổi onpromotion 0→1 rồi dự báo lại
│   │   ├── stability.py            # so sánh SHAP giữa các fold
│   │   └── facts_builder.py        # xuất "facts JSON" cho LLM
│   ├── llm/
│   │   ├── schemas.py              # Pydantic: facts, explanation
│   │   ├── prompts/                # file prompt tách riêng, có version
│   │   │   ├── narrator_vi.md
│   │   │   └── judge_vi.md
│   │   ├── narrator.py             # chuỗi LangChain: facts → giải thích
│   │   ├── validators.py           # kiểm tra số, dấu, tên biến
│   │   ├── judge.py                # LLM-as-judge (tuỳ chọn)
│   │   ├── event_context.py        # lấy text sự kiện từ holidays_events
│   │   └── agent.py                # (tuỳ chọn) LangGraph agent hỏi-đáp
│   ├── viz/
│   │   ├── style.py                # rcParams dùng chung
│   │   ├── eda_plots.py
│   │   └── model_plots.py
│   └── pipelines/
│       ├── run_ingest.py
│       ├── run_features.py
│       ├── run_train.py
│       ├── run_xai.py
│       └── run_explain.py
│
├── reports/
│   ├── figures/                    # PNG xuất từ Matplotlib
│   ├── tables/                     # CSV kết quả
│   └── explanations/               # JSON + văn bản LLM sinh ra
│
├── models/                         # file mô hình đã huấn luyện (không commit)
└── tests/
    ├── test_metrics.py             # NWRMSLE đúng với ví dụ tay
    ├── test_features_leakage.py    # kiểm tra không rò rỉ tương lai
    ├── test_facts_builder.py
    └── test_validators.py
```

**Quy ước:** notebook chỉ gọi hàm từ `src/`; mọi tham số lấy từ `configs/`; mọi file đầu ra ghi vào `data/processed`, `reports/` hoặc `models/`.

---

## 5. Các bước thực hiện (lộ trình)

### Bước 0 — Chuẩn bị môi trường
- Tạo virtualenv, cài: `pandas numpy matplotlib pyarrow lightgbm shap optuna scikit-learn pydantic pyyaml langchain langgraph` (cộng gói LLM provider bạn dùng).
- Khởi tạo Git, `.gitignore` cho `data/`, `models/`, `.env`.
- Viết `configs/*.yaml` và `config/loader.py` trước khi viết logic khác.

### Bước 1 — Ingest dữ liệu
- Đọc `train.csv` theo chunk (3–5 triệu dòng/chunk) với dtype tiết kiệm bộ nhớ, lọc khoảng ngày theo config, ghi Parquet.
- Đọc các file nhỏ (`stores`, `items`, `oil`, `holidays_events`, `transactions`, `test`) và ghi Parquet cùng schema chuẩn.
- Kiểm tra sau ingest: số dòng, khoảng ngày, số store/item, dung lượng bộ nhớ.

### Bước 2 — EDA (chi tiết ở mục 6)
Trả lời được các câu hỏi: dữ liệu thưa đến mức nào, mùa vụ ra sao, khuyến mãi có tác động không, ngày lễ/lương/động đất ảnh hưởng thế nào, những chuỗi nào khó dự báo.

### Bước 3 — Tiền xử lý (chi tiết ở mục 7)
Xử lý số âm, thiếu `onpromotion`, tạo lưới đầy đủ và điền 0 có kiểm soát, nội suy dầu, chuẩn hoá holiday.

### Bước 4 — Feature engineering (chi tiết ở mục 8)
Lag, rolling, lịch, khuyến mãi, ngày lễ, metadata, biến vĩ mô trễ; gom nhóm biến để SHAP theo nhóm.

### Bước 5 — Thiết kế validation và baseline
- Chia fold theo thời gian mô phỏng đúng bài toán (dự báo 16 ngày).
- Chạy baseline để có mốc so sánh trước khi huấn luyện mô hình phức tạp.

### Bước 6 — Huấn luyện mô hình
- LightGBM trên `log1p(unit_sales)`; thử hai chiến lược đa horizon (mục 9).
- Tối ưu siêu tham số bằng Optuna trên các fold.
- Đánh giá NWRMSLE tổng và theo phân khúc (family, cluster, perishable, tuần trong horizon).

### Bước 7 — XAI
- SHAP toàn cục, SHAP cục bộ cho các ca chọn lọc, SHAP theo nhóm biến, kiểm tra độ ổn định, what-if (mục 10).
- Xuất facts JSON.

### Bước 8 — Lớp LLM
- Xây narrator có structured output, validator, và (tuỳ chọn) judge (mục 11).

### Bước 9 — Đánh giá chất lượng giải thích
- Faithfulness tự động, đánh giá bởi người trên một tập nhỏ, so sánh các biến thể prompt/mô hình (mục 12).

### Bước 10 — Báo cáo và demo
- Xuất hình/bảng, viết luận văn; (tuỳ chọn) demo nhỏ bằng Streamlit hoặc notebook cho phép chọn (store, item, date) rồi xem dự báo + giải thích.

---

## 6. Chi tiết EDA

Với mỗi mục: **câu hỏi → cách làm → biểu đồ → kết luận dùng cho bước sau.** Lưu mọi hình vào `reports/figures/` với DPI 150.

### 6.1. Kiểm tra chất lượng và cấu trúc dữ liệu
| Việc cần làm | Cách làm (Pandas/NumPy) | Dùng để |
|---|---|---|
| Kích thước, kiểu dữ liệu, bộ nhớ | `df.info(memory_usage="deep")`, `df.dtypes` | Chọn dtype nhỏ hơn |
| Khoảng ngày, số ngày thiếu | `df["date"].agg(["min","max"])`, so với `pd.date_range` | Phát hiện ngày cửa hàng đóng |
| Số store, item, số cặp (store,item) | `nunique`, `drop_duplicates` | Ước lượng kích thước lưới |
| Tỷ lệ thiếu từng cột | `df.isna().mean()` | Quy tắc xử lý thiếu |
| Tỷ lệ thiếu `onpromotion` theo tháng | `groupby(df["date"].dt.to_period("M"))["onpromotion"].apply(lambda s: s.isna().mean())` | Quyết định cách xử lý |
| Số dòng `unit_sales < 0` và độ lớn | `(df["unit_sales"] < 0).mean()`, `describe()` | Quy tắc xử lý trả hàng |
| Phân phối `unit_sales` | thống kê phân vị, `np.log1p` rồi vẽ histogram | Xác nhận cần log |
| Trùng khoá (date, store, item) | `df.duplicated(["date","store_nbr","item_nbr"]).sum()` | Làm sạch |
| Cặp (store,item) trong test nhưng không có/ít lịch sử trong train | `merge` với `indicator=True` | **Vấn đề cold-start** |

### 6.2. Phân tích chuỗi thời gian doanh số
1. **Tổng doanh số theo ngày** (`groupby("date")["unit_sales"].sum()`), vẽ đường + trung bình trượt 7 và 28 ngày. Nhận xét xu hướng, mùa vụ năm, cú sốc.
2. **Mùa vụ theo thứ trong tuần:** boxplot hoặc cột trung bình theo `date.dt.dayofweek`.
3. **Mùa vụ theo ngày trong tháng:** trung bình theo `dt.day` → xem hiệu ứng ngày lương (15 và cuối tháng).
4. **Heatmap tháng × năm** (`pivot_table` rồi `imshow`) → xem mùa vụ năm và tăng trưởng.
5. **Tự tương quan (ACF)** trên tổng doanh số: `pd.plotting.autocorrelation_plot` hoặc tự tính bằng NumPy → xác nhận lag 7, 14, 28 quan trọng.
6. **Phân rã xu hướng/mùa vụ** (statsmodels `seasonal_decompose` trên chuỗi tổng) để minh hoạ.
7. **Cú sốc:** đánh dấu 16/04/2016 (động đất) bằng `axvline`/`axvspan`; kiểm tra các ngày bất thường (giá trị vượt 3 độ lệch chuẩn của trung bình trượt).

### 6.3. Phân tích theo cửa hàng và sản phẩm
- Top 10/20 `family` theo tổng doanh số (cột ngang); tỷ trọng perishable vs non-perishable.
- Doanh số trung bình theo `store type`, `cluster`, `city`, `state` (small multiples bằng `plt.subplots`).
- Phân phối **độ thưa**: với mỗi cặp (store,item), tỷ lệ ngày có bán / tổng ngày. Vẽ histogram → thấy bao nhiêu chuỗi "intermittent" (bán gián đoạn). Đây là yếu tố quyết định mô hình có dự báo tốt hay không.
- Phân phối **số ngày lịch sử** của mỗi chuỗi (chuỗi mới xuất hiện).
- Chuỗi nhiều bán nhất/ít nhất; hệ số biến thiên (`std/mean`) để phân loại chuỗi ổn định vs biến động.
- Cửa hàng mới mở/đóng: ngày đầu và ngày cuối có dữ liệu của từng store.

### 6.4. Phân tích khuyến mãi
- Tỷ lệ dòng có `onpromotion=True` theo thời gian và theo family.
- So sánh `log1p(unit_sales)` giữa có/không khuyến mãi (histogram chồng hoặc boxplot), **kiểm soát theo từng chuỗi** (so cùng một chuỗi ở ngày có/không khuyến mãi) để tránh nhầm lẫn do sản phẩm khuyến mãi vốn đã bán nhiều.
- Hiệu ứng "kéo dài" của khuyến mãi: doanh số ngày trước/sau ngày khuyến mãi.
- Kiểm tra `onpromotion` trong test so với train (tỷ lệ có khuyến mãi có khác không).

### 6.5. Ngày lễ và sự kiện
- Chuẩn hoá `holidays_events`: loại `Transfer` và `transferred=True` cần xử lý riêng (ngày lễ gốc bị chuyển sang ngày khác).
- Doanh số trung bình trong ngày lễ vs ngày thường, tách theo `locale` (National/Regional/Local) và so khớp với địa phương cửa hàng (`city`/`state`).
- Quan sát các ngày Giáng sinh, Tết dương lịch, Carnaval, Mother's Day... qua đường doanh số.

### 6.6. Biến ngoại sinh
- **Giá dầu:** vẽ chuỗi dầu (`twinx` cùng doanh số tổng), tính tương quan có độ trễ; xử lý ngày thiếu (cuối tuần/lễ) bằng forward fill.
- **Transactions:** scatter `transactions` vs tổng doanh số cửa hàng-ngày; xác nhận mối quan hệ mạnh nhưng nhớ rằng **không có transactions cho tương lai**, nên chỉ dùng dạng lag hoặc trung bình cuộn.

### 6.7. Tổng kết EDA → quyết định
Cuối giai đoạn EDA, ghi lại một bảng "phát hiện → quyết định thiết kế", ví dụ: "~X% chuỗi có tỷ lệ ngày bán < 30% → cần đặc trưng độ thưa + log1p"; "thiếu onpromotion trước tháng Y → thêm cờ `promo_known`"; "ngày lương 15/cuối tháng có đỉnh → thêm đặc trưng khoảng cách tới ngày lương". Bảng này chính là phần "cơ sở thiết kế" trong luận văn.

---

## 7. Chi tiết tiền xử lý

Thứ tự khuyến nghị (mỗi bước là một module trong `src/favorita/preprocessing/`):

### 7.1. Ép kiểu và đọc tiết kiệm bộ nhớ
```python
dtypes = {
    "id": "int32", "store_nbr": "int16", "item_nbr": "int32",
    "unit_sales": "float32", "onpromotion": "object",   # có giá trị thiếu
}
chunks = pd.read_csv(path, dtype=dtypes, parse_dates=["date"], chunksize=5_000_000)
for i, chunk in enumerate(chunks):
    chunk = chunk[chunk["date"] >= start_date]
    chunk["onpromotion"] = chunk["onpromotion"].map(
        {True: 1, False: 0, "True": 1, "False": 0}
    ).fillna(-1).astype("int8")          # -1 = không biết
    chunk.to_parquet(f"data/interim/train/part_{i:03d}.parquet", index=False)
```
Ý tưởng: `category` cho cột lặp nhiều, `int8/int16/int32` thay `int64`, `float32` thay `float64`.

### 7.2. Xử lý doanh số âm (trả hàng)
- Quy tắc: `clip(lower=0)` cho nhãn huấn luyện (khớp với cách chỉ số tính). Ghi lại số dòng bị clip để báo cáo.
- Tuỳ chọn: giữ cột `is_return` để khám phá, nhưng không đưa vào mô hình nếu không có trong tương lai.

### 7.3. Xử lý `onpromotion` thiếu
- Giữ giá trị `-1` (không biết) thành **cờ riêng** `promo_known`, và đặt `onpromotion = 0` cho mô hình kèm cờ đó. Cách này tránh nhầm "không biết" với "không khuyến mãi".
- Kiểm tra tỷ lệ thiếu theo thời gian ở EDA để quyết định có nên **bỏ giai đoạn đầu** (chỉ huấn luyện từ mốc dữ liệu khuyến mãi đã đầy đủ).

### 7.4. Tạo lưới đầy đủ và điền 0 (bước quan trọng nhất)
Vì `train.csv` chỉ có dòng có bán hàng, để tính lag/rolling đúng cần lưới `ngày × cửa hàng × sản phẩm`:
- Chỉ tạo lưới cho **các chuỗi đã chọn** (mục 1.1) hoặc các cặp xuất hiện trong `test.csv`.
- Cách tiết kiệm bộ nhớ: `pivot_table(index=["store_nbr","item_nbr"], columns="date", values="unit_sales", fill_value=0)` rồi `to_numpy(dtype="float32")` → ma trận `(n_chuỗi, n_ngày)`; từ đó tính lag/rolling bằng NumPy rất nhanh.
- **Cẩn trọng:** điền 0 cho ngày cửa hàng đóng cửa hoặc sản phẩm chưa ra mắt có thể gây sai lệch. Gợi ý: tạo cột `days_since_first_sale` và chỉ giữ ngày **sau** lần bán đầu tiên của chuỗi; ngày cửa hàng cả ngày không có giao dịch nào (đóng cửa) đánh dấu cờ `store_closed` thay vì coi là bán 0.

### 7.5. Giá dầu
- Reindex theo `pd.date_range` đầy đủ, `ffill()` rồi `bfill()` cho ngày đầu.
- Vì giá dầu tương lai không biết: dùng giá trị mới nhất đã biết tại ngày cắt (cutoff) và các thống kê trễ (trung bình 7/28 ngày trước cutoff), không dùng giá của chính ngày dự báo.

### 7.6. Ngày lễ
- Loại bỏ hoặc xử lý riêng dòng `transferred=True` (ngày lễ thật nằm ở dòng loại `Transfer`).
- Biến thành bảng `(date, locale, locale_name) → cờ`; join vào lưới theo quốc gia (`National`), tiểu bang (`Regional`) và thành phố (`Local`) của cửa hàng.
- Giữ lại cột `description` (văn bản) cho lớp LLM (mục 11.4).

### 7.7. Kiểm tra sau tiền xử lý
- Không còn NaN ngoài ý muốn; số dòng của lưới = số chuỗi × số ngày.
- Tổng doanh số trước/sau (chênh lệch chỉ do clip số âm).
- Viết test: nhãn tại ngày `t` không dùng bất kỳ thông tin nào sau `t`.

---

## 8. Chi tiết feature engineering

**Nguyên tắc chống rò rỉ tương lai (leakage):** tại ngày cắt `T`, chỉ được dùng dữ liệu `≤ T` cho mọi đặc trưng lịch sử; các biến **đã biết trước** (lịch, ngày lễ, `onpromotion` trong test) mới được lấy theo ngày dự báo.

| Nhóm | Đặc trưng gợi ý | Ghi chú |
|---|---|---|
| Lag | doanh số ngày `T`, `T-1`, …, lag 7, 14, 21, 28 | Với dự báo nhiều bước, lag phải tính từ ngày cắt, không từ ngày đích |
| Rolling | mean/std/max của 3, 7, 14, 28, 56 ngày gần nhất; tỷ lệ ngày có bán | Dùng `sliding_window_view` hoặc `cumsum` trên ma trận NumPy |
| Theo thứ trong tuần | trung bình doanh số của cùng thứ trong 4–8 tuần gần nhất | Bắt mùa vụ tuần của từng chuỗi |
| Lịch | thứ, ngày trong tháng, tháng, tuần trong năm, khoảng cách tới ngày 15/cuối tháng, cờ đầu/cuối tháng | Đã biết trước |
| Khuyến mãi | `onpromotion` ngày đích, tổng khuyến mãi 7/14 ngày gần nhất, số ngày từ lần khuyến mãi gần nhất, cờ `promo_known` | `onpromotion` tương lai có trong test |
| Ngày lễ | cờ quốc gia/vùng/địa phương, khoảng cách tới ngày lễ gần nhất | Join theo địa phương cửa hàng |
| Metadata | `store_nbr`, `type`, `cluster`, `city`, `state`, `family`, `class`, `perishable` | Dùng `category` dtype của LightGBM, hạn chế one-hot |
| Vĩ mô | giá dầu cutoff, trung bình 7/28 ngày | Chỉ dạng trễ |
| Giao dịch | trung bình `transactions` 7/28 ngày của cửa hàng tới cutoff | Chỉ dạng trễ |
| Độ thưa/vòng đời | `days_since_first_sale`, tỷ lệ ngày bán 28/56 ngày, số ngày từ lần bán gần nhất | Quan trọng cho chuỗi gián đoạn |

`groups.py` nên định nghĩa ánh xạ **feature → nhóm** (`lag`, `rolling`, `calendar`, `promo`, `holiday`, `store_meta`, `item_meta`, `macro`, `transactions`) vì lớp XAI và LLM sẽ giải thích theo nhóm để câu trả lời dễ đọc hơn.

---

## 9. Validation, baseline và mô hình

### 9.1. Validation theo thời gian
Bài toán thật dự báo 16 ngày sau ngày cắt, nên mô phỏng đúng như vậy:

```
Fold cuối : train ≤ 2017-07-30 | valid 2017-07-31 … 2017-08-15  (16 ngày)
Fold -1   : lùi 1 tuần/2 tuần  (kiểm tra độ ổn định)
Fold -2   : cùng mùa năm ngoái (nếu dùng đủ lịch sử) hoặc giai đoạn khác
```
- Không dùng `train_test_split` ngẫu nhiên và không dùng K-fold thông thường.
- Với mỗi fold, mọi đặc trưng lịch sử phải được tính **lại từ dữ liệu ≤ ngày cắt**.

### 9.2. Baseline (bắt buộc có)
1. Naive: doanh số ngày cuối cùng.
2. Seasonal naive: doanh số cùng thứ của tuần trước.
3. Trung bình cùng thứ trong N tuần gần nhất.
4. Trung bình trượt 7/14 ngày.
Tính NWRMSLE cho tất cả để có mốc; mô hình chính phải thắng baseline rõ ràng.

### 9.3. Mô hình chính — LightGBM
Hai chiến lược đa horizon (thử cả hai nếu thời gian cho phép):
- **A. Direct:** mỗi horizon `h = 1…16` một mô hình (hoặc nhóm horizon), nhãn là doanh số tại `T+h`. Đơn giản, ổn định, cho giải thích rõ theo từng horizon.
- **B. Một mô hình với đặc trưng `horizon`:** gom mẫu của mọi horizon, thêm cột `h`. Ít mô hình hơn nhưng SHAP phải diễn giải thêm biến `h`.

Cấu hình tham khảo: loss `regression` (RMSE) trên `log1p`, `categorical_feature` cho id/metadata, early stopping trên fold validation, trọng số mẫu = trọng số NWRMSLE (1.25 cho perishable). Tối ưu bằng Optuna (số lá, learning rate, `min_data_in_leaf`, `feature_fraction`, `lambda`).

### 9.4. Đánh giá chi tiết
- NWRMSLE tổng, theo `family`, `cluster`, `perishable`, theo horizon (1…16), theo nhóm chuỗi thưa/dày.
- Biểu đồ dự báo vs thực tế cho vài chuỗi tiêu biểu (dày, thưa, có khuyến mãi, có lễ).
- Phân tích phần dư: theo thứ trong tuần, theo ngày lễ, theo khuyến mãi.

---

## 10. Chi tiết lớp XAI

### 10.1. Công cụ
`shap.TreeExplainer` cho LightGBM (hoặc `Booster.predict(..., pred_contrib=True)` để nhanh hơn trên tập lớn). Giải thích trên **không gian `log1p`** — nhớ ghi rõ trong báo cáo: đóng góp SHAP là cộng tính trong log, tương ứng thay đổi nhân tính trên doanh số gốc.

### 10.2. Giải thích toàn cục
- Bảng/biểu đồ `mean(|SHAP|)` theo từng biến và **theo nhóm biến**.
- Beeswarm (`summary_plot`) cho top-20 biến.
- Dependence plot cho các biến then chốt (`onpromotion`, lag 7, thứ trong tuần, ngày lễ).
- So sánh theo horizon: biến nào quan trọng ở ngày 1 vs ngày 16.

### 10.3. Giải thích cục bộ — chọn ca có chủ đích
Không giải thích ngẫu nhiên; chọn các nhóm ca: (1) dự báo tăng đột biến do khuyến mãi, (2) ngày lễ, (3) ngày lương, (4) dự báo sai nhiều (outlier), (5) chuỗi thưa, (6) chuỗi mới (cold-start). Mỗi nhóm khoảng 10–20 ca để vừa làm hình minh hoạ vừa làm tập đánh giá LLM.

### 10.4. Kiểm chứng độ tin cậy của giải thích
- **Ổn định:** SHAP trung bình theo biến giữa các fold/seed khác nhau.
- **Đối chiếu:** so với permutation importance trên tập validation.
- **Biến tương quan cao** (lag 7 vs rolling mean 7...): giải thích theo **nhóm biến** để tránh SHAP chia điểm tuỳ tiện giữa các biến gần giống nhau.
- **What-if (phản thực tế theo mô hình):** đổi `onpromotion` 0→1 (giữ các biến khác), dự báo lại, báo cáo mức thay đổi. Phải ghi rõ đây là *hành vi của mô hình*, **không phải hiệu ứng nhân quả thực** — các nghiên cứu về SHAP/LIME đã cảnh báo việc diễn giải attribution như nguyên nhân thật là lỗi phổ biến; một bài còn cho thấy SHAP có thể gán điểm rất thấp cho hiệu ứng khuyến mãi trên dữ liệu tương quan cao.

### 10.5. Facts JSON (đầu ra của lớp XAI, đầu vào của lớp LLM)
Ví dụ cấu trúc (tên trường nên được định nghĩa bằng Pydantic ở `llm/schemas.py`):

```json
{
  "case_id": "s24_i1234567_2017-08-20",
  "store": {"store_nbr": 24, "city": "Guayaquil", "type": "D", "cluster": 1},
  "item": {"item_nbr": 1234567, "family": "BEVERAGES", "perishable": false},
  "target_date": "2017-08-20",
  "horizon": 5,
  "prediction": {"units": 38.2, "baseline_units": 24.5, "delta_pct": 55.9},
  "top_drivers": [
    {"group": "promo", "feature": "onpromotion", "value": 1,
     "shap_log": 0.31, "direction": "increase"},
    {"group": "lag", "feature": "lag_7", "value": 33.0,
     "shap_log": 0.18, "direction": "increase"},
    {"group": "calendar", "feature": "dayofweek", "value": 6,
     "shap_log": 0.12, "direction": "increase"}
  ],
  "context_events": ["Sunday", "Không có ngày lễ quốc gia"],
  "caveats": ["Giải thích mô tả hành vi mô hình, không phải nguyên nhân thực"]
}
```
`baseline_units` là dự báo "nền" (ví dụ giá trị kỳ vọng SHAP) chuyển ngược về đơn vị gốc để câu giải thích dễ hiểu.

---

## 11. Chi tiết lớp LLM

### 11.1. Narrator (facts JSON → giải thích)
- Dùng **LangChain**: `ChatPromptTemplate` + `with_structured_output(ExplanationSchema)` (Pydantic) để ép LLM trả về có cấu trúc: `headline`, `drivers[]` (mỗi driver tham chiếu `feature` có trong facts), `caveats`.
- Prompt đặt ở `llm/prompts/narrator_vi.md`, có version và ghi trong `llm.yaml`. Quy tắc trong prompt: chỉ dùng thông tin trong facts; không đưa số mới; không khẳng định nguyên nhân; dùng giọng nghiệp vụ, ngắn gọn.
- Nhiệt độ thấp (0–0.2); zero-shot trước, few-shot sau nếu cần (nghiên cứu cho thấy prompting đơn giản có hiệu quả gần bằng kỹ thuật tốn kém hơn nhiều lần).

### 11.2. Validator tự động (rẻ và hiệu quả nhất)
Chạy sau mỗi lần LLM trả lời, không cần LLM khác:
- Mọi **số** trong văn bản phải khớp một giá trị trong facts (sai số làm tròn cho phép).
- Mọi **tên biến/nhóm** được nhắc phải thuộc facts.
- **Hướng** (tăng/giảm) khớp với dấu SHAP.
- Không có từ khoá nhân quả mạnh ("gây ra", "do chắc chắn") khi chưa có kiểm chứng; luôn có caveat.
- Nếu fail → thử lại tối đa N lần với thông báo lỗi, rồi mới đánh dấu thất bại.

### 11.3. LLM-as-judge (tuỳ chọn)
Một mô hình khác chấm theo rubric (faithfulness, đầy đủ, rõ ràng). Lưu ý mức đồng thuận của judge với người chỉ ở mức trung bình và có thiên lệch (vị trí, tự ưu ái, dài dòng), nên **không dùng judge làm thước đo duy nhất**; kết hợp với validator và đánh giá người.

### 11.4. Dùng text tự nhiên từ `holidays_events`
Đây là cách tự nhiên để thêm dữ liệu text vào pipeline mà không cần dataset ngoài:
- `event_context.py` tạo đoạn mô tả theo (ngày, cửa hàng): ví dụ "Ngày 2017-08-10: lễ địa phương tại Quito (Primer Grito de Independencia), không bị chuyển ngày".
- Đưa vào facts dưới `context_events`, và để LLM chỉ **diễn đạt lại**, không suy diễn thêm.
- *(Mở rộng)* theo hướng nghiên cứu mới: để LLM tạo mô tả sự kiện tổng hợp rồi dùng làm biến text cho mô hình — chỉ làm nếu còn thời gian, vì phải chứng minh biến đó có ích.

### 11.5. Agent hỏi-đáp (mở rộng)
Dùng **LangGraph** với các tool: `get_forecast(store, item, date)`, `get_shap_facts(case)`, `get_history(store, item, window)`, `compare_periods(...)`. Người dùng hỏi "Vì sao dự báo tăng tuần sau?" → agent gọi tool lấy facts → narrator trả lời. Mọi con số vẫn phải đi qua validator.

---

## 12. Đánh giá chất lượng giải thích

| Khía cạnh | Cách đo | Tự động? |
|---|---|---|
| Faithfulness | Tỷ lệ câu trả lời qua validator ngay lần đầu; số lỗi số liệu/hướng | Có |
| Coverage | Top-k driver theo SHAP có được nhắc đến không | Có |
| Hallucination | Tỷ lệ câu chứa thông tin ngoài facts | Có (validator) + kiểm tay mẫu |
| Nhất quán | Chạy lại nhiều lần/seed, so sánh driver được nêu | Có |
| Hữu ích, dễ hiểu | Chấm Likert 1–5 của vài người (30–50 ca) | Không |
| Chi phí/độ trễ | Token, giây/ca | Có |

Có thể so sánh: (a) prompt zero-shot vs few-shot, (b) có/không có validator-retry, (c) hai LLM khác nhau, (d) giải thích theo biến đơn vs theo nhóm biến. Hiện chưa có benchmark chuẩn có nhãn người cho "giải thích dự báo", nên bộ đánh giá nhỏ của bạn có giá trị đóng góp.

---

## 13. Ý tưởng áp dụng Pandas, NumPy, Matplotlib

### 13.1. Pandas
- **Đọc & bộ nhớ:** `usecols`, `dtype`, `parse_dates`, `chunksize`; `category` cho cột lặp; `df.memory_usage(deep=True).sum()` để theo dõi.
- **Lưu trữ:** Parquet qua `to_parquet`/`read_parquet(columns=[...])`, nhanh và nhỏ hơn CSV nhiều lần.
- **Gom nhóm:** `groupby([...]).agg(...)` nhiều thống kê một lần; `groupby(...).transform("mean")` để gắn thống kê nhóm về từng dòng.
- **Lag theo chuỗi:** `df.groupby(["store_nbr","item_nbr"])["y"].shift(k)`; rolling theo nhóm: `groupby(...)["y"].transform(lambda s: s.shift(1).rolling(7).mean())` (nhớ `shift(1)` để tránh rò rỉ; với dữ liệu lớn nên chuyển sang NumPy ở mục 13.2).
- **Thời gian:** `dt.dayofweek`, `dt.day`, `dt.to_period("M")`, `pd.date_range`, `reindex`, `resample("W")`.
- **Join an toàn:** `merge(..., how="left", validate="m:1")` để bắt lỗi nhân dòng; `indicator=True` để thấy dòng không khớp; `merge_asof` cho giá dầu/giá trị gần nhất trước một ngày.
- **Bảng chéo:** `pivot_table` (store×date, item×date), `pd.crosstab` (family×cluster), `value_counts(normalize=True)`.
- **Làm sạch:** `clip`, `where`/`mask`, `fillna(method="ffill")` (hoặc `ffill()`), `duplicated`, `assign` để viết pipeline dạng chuỗi (`.pipe(...)`).
- **Kiểm tra nhanh:** `describe(percentiles=[.01,.05,.5,.95,.99])`, `query`, `nlargest`.

### 13.2. NumPy
- **Ma trận chuỗi thời gian:** sau `pivot_table`, `to_numpy("float32")` → mảng `(n_chuỗi, n_ngày)`; mọi phép tính theo chuỗi là phép toán theo `axis=1`, không cần vòng lặp.
- **Lag:** `np.roll(arr, k, axis=1)` rồi gán NaN cho k cột đầu; hoặc cắt lát `arr[:, :-k]`.
- **Rolling nhanh:** `np.lib.stride_tricks.sliding_window_view(arr, window, axis=1).mean(-1)`; hoặc mẹo `cumsum` để tính trung bình cuộn trong O(n).
- **Biến đổi log:** `np.log1p(np.clip(x, 0, None))` và nghịch đảo `np.expm1`.
- **Chỉ số:** tự cài NWRMSLE bằng NumPy để kiểm thử độc lập với thư viện:

```python
def nwrmsle(y_true, y_pred, perishable):
    w = np.where(perishable == 1, 1.25, 1.0)
    err = (np.log1p(np.clip(y_pred, 0, None)) - np.log1p(np.clip(y_true, 0, None))) ** 2
    return np.sqrt((w * err).sum() / w.sum())
```
- **Phát hiện bất thường:** `np.where(np.abs(z) > 3, 1, 0)` với `z` tính từ trung bình/độ lệch chuẩn trượt.
- **Tái lập:** `rng = np.random.default_rng(seed)` cho mọi lần lấy mẫu (chọn chuỗi, chọn ca giải thích).
- **Vector hoá:** thay `apply` từng dòng bằng `np.select`/`np.where` khi tạo cờ (ví dụ ngày lương: `np.where((day == 15) | is_month_end, 1, 0)`).

### 13.3. Matplotlib
Đặt phong cách chung ở `viz/style.py` (`plt.rcParams`: cỡ chữ, kích thước, lưới nhẹ, bảng màu nhất quán) và mọi hình lưu bằng `fig.savefig(path, dpi=150, bbox_inches="tight")`.

| Mục đích | Gợi ý biểu đồ |
|---|---|
| Xu hướng tổng | `plot` + đường trượt 7/28 ngày, `axvline`/`axvspan` đánh dấu động đất, lễ lớn |
| Mùa vụ tuần/tháng | `boxplot` theo thứ; cột trung bình theo ngày trong tháng |
| Mùa vụ năm | heatmap tháng×năm bằng `imshow` + `colorbar` |
| Độ thưa | histogram tỷ lệ ngày có bán (có thể trục log) |
| Phân phối doanh số | histogram `log1p(unit_sales)` |
| Khuyến mãi | histogram/boxplot chồng có-không khuyến mãi; đường doanh số quanh ngày khuyến mãi |
| So sánh nhóm | `plt.subplots` small multiples theo `cluster`/`type`/`family` |
| Dầu vs doanh số | `twinx` hai trục |
| Quan hệ transactions | `scatter` có `alpha` thấp hoặc `hexbin` cho dữ liệu lớn |
| Tự tương quan | `plt.stem` của ACF theo lag 1…60, đánh dấu lag 7/14/28 |
| Dự báo vs thực tế | `plot` hai đường + `fill_between` cho dải sai số; vùng huấn luyện/dự báo tô màu khác |
| Phần dư | `hist`, `scatter` theo horizon, `boxplot` theo thứ/ngày lễ |
| Lỗi theo phân khúc | `barh` NWRMSLE theo family/cluster |
| XAI | `shap.summary_plot`, `shap.plots.waterfall`, `dependence_plot` (`show=False` rồi lưu bằng `savefig`); tự vẽ `barh` cho SHAP theo nhóm biến |

Mẹo: dùng `fig, axes = plt.subplots(...)` kiểu hướng đối tượng, tránh `plt.plot` rời rạc; tạo hàm vẽ trong `viz/` nhận `ax` làm tham số để tái sử dụng giữa notebook và báo cáo.

---

## 14. Lịch trình gợi ý (tham khảo, điều chỉnh theo thời hạn)

| Tuần | Công việc | Sản phẩm |
|---|---|---|
| 1 | Môi trường, ingest, config, kiểm tra dữ liệu | Parquet + `01_data_overview` |
| 2–3 | EDA + chốt quyết định tiền xử lý | Bộ hình EDA + bảng "phát hiện → quyết định" |
| 3–4 | Tiền xử lý + feature engineering + test chống rò rỉ | Bảng đặc trưng |
| 4–5 | Validation, baseline, LightGBM, tuning | Bảng so sánh NWRMSLE |
| 6 | XAI toàn cục + cục bộ + ổn định + what-if | Hình SHAP, facts JSON |
| 7 | Narrator + validator | Giải thích cho tập ca mẫu |
| 8 | Đánh giá giải thích (tự động + người), so sánh biến thể | Bảng kết quả |
| 9 | (Tuỳ chọn) agent hỏi-đáp / demo UI | Demo |
| 10 | Viết luận văn, rà soát tái lập | Báo cáo + repo sạch |

---

## 15. Rủi ro và cách giảm

| Rủi ro | Cách giảm |
|---|---|
| Dữ liệu quá lớn, tràn RAM | Làm việc ở Mức A, chunk + Parquet, dtype nhỏ, lọc theo config |
| Rò rỉ tương lai trong đặc trưng | Test tự động (`test_features_leakage.py`), luôn `shift(1)`/cắt theo cutoff |
| Nhầm "không bán" với "không có dữ liệu" | Cờ `store_closed`, `days_since_first_sale`, ghi rõ giả định trong báo cáo |
| SHAP bị chia điểm giữa biến tương quan | Giải thích theo nhóm biến, đối chiếu permutation importance |
| Diễn giải attribution như nguyên nhân thật | Caveat bắt buộc trong facts và validator; what-if gọi là "hành vi mô hình" |
| LLM bịa số/nguyên nhân | LLM chỉ đọc facts JSON, validator + retry, nhiệt độ thấp |
| Judge LLM thiên lệch | Kết hợp validator tự động + đánh giá người, không dựa riêng judge |
| Kết quả không tái lập | Cố định seed, version config/prompt, lưu facts và đầu ra LLM vào `reports/explanations/` |
| Chi phí gọi LLM | Giới hạn tập ca giải thích, cache theo `case_id` + version prompt |

---

## 16. Checklist hoàn thành

- [ ] Ingest xong, Parquet kiểm tra được; config lưu mọi quyết định lọc
- [ ] EDA có bảng "phát hiện → quyết định"
- [ ] Tiền xử lý có test; không rò rỉ tương lai
- [ ] Baseline và LightGBM có NWRMSLE trên ≥ 2 fold
- [ ] SHAP toàn cục + cục bộ + theo nhóm + kiểm tra ổn định
- [ ] Facts JSON có schema Pydantic
- [ ] Narrator + validator chạy trên tập ca mẫu; có đo tỷ lệ qua validator
- [ ] Đánh giá người trên tập nhỏ; so sánh ≥ 2 biến thể
- [ ] Hình/bảng xuất vào `reports/`; README hướng dẫn chạy lại từ đầu
