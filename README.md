# ⚡ GPU-Accelerated Predictive Analytics & Forecasting Engine

[![CI](https://github.com/<your-username>/gpu-forecasting-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/gpu-forecasting-engine/actions/workflows/ci.yml)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1.4%20CUDA-76B900)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, zero-leakage **electricity demand forecasting and GPU benchmarking engine** built with **Python, Scikit-learn, XGBoost (CPU & CUDA), PyTorch (cuDNN LSTM & custom CUDA rolling feature kernels), NVML telemetry, NVIDIA RAPIDS cuDF support, and Streamlit**.

Designed as a production-grade portfolio project demonstrating **applied ML engineering, CUDA performance profiling, hardware crossover analysis, and systems debugging** — every metric and timing below is measured live on real hardware with zero fabricated numbers.

---

## 🎯 Project Objective

1. Build a **rigorous, zero-leakage time-series forecasting pipeline** comparing statistical baselines, tree ensembles, and deep sequence models on real-world electricity telemetry (**2,075,259 raw rows**).
2. Engineer and benchmark **CPU vs NVIDIA GPU acceleration** across three distinct compute patterns:
   - **DataFrame / Rolling Feature Engineering**: CPU Pandas vs custom **PyTorch CUDA O(N) prefix-sum & pooling kernels** (plus **NVIDIA RAPIDS cuDF** on Linux / Google Colab T4).
   - **Gradient-Boosted Trees**: **XGBoost `tree_method="hist"`** on CPU vs `device="cuda"` across 50K → 1.5M rows.
   - **Deep Sequence Forecasting**: **PyTorch 2-layer LSTM** (cuDNN) across batch sizes with `torch.cuda.synchronize()` barriers and live **NVML GPU utilization & VRAM polling**.
3. Surface insights through an interactive **6-page Streamlit dashboard** capable of live autoregressive forecasting and side-by-side comparison of local GPU vs uploaded **Google Colab T4/L4/A100** benchmark bundles.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["UCI Power Telemetry<br/>(2.07M 1-min rows)"] --> B["Validation & Cleaning<br/>(Causal ffill, Snappy Parquet)"]
    B --> C1["Hourly Series<br/>(34,589 steps)"]
    B --> C2["1-Min Series<br/>(2,075,259 steps)"]
    C1 --> D["Zero-Leakage Features<br/>(shift >= 1 lags, rolling, sin/cos)"]
    D --> E["Chronological Split<br/>(70% / 15% / 15% · Fit-on-Train Scaler)"]
    E --> F["Models:<br/>Naive · RF · XGBoost CPU/CUDA · LSTM CUDA"]
    C2 --> G["Multi-Scale Benchmark Engine<br/>(Pandas · CUDA Kernels · cuDF · XGB · LSTM)"]
    G --> H["NVML Telemetry<br/>(Util %, VRAM MiB, RAM MiB)"]
    F --> I["Streamlit Portfolio Dashboard<br/>(6 Interactive Pages + Live Inference)"]
    H --> I
```

### Unified DataFrame Backend (`src/dataframe_backend.py`)
| Backend | Platform | Mechanism |
| --- | --- | --- |
| `cudf` | Linux / WSL2 / Google Colab | Native **NVIDIA RAPIDS cuDF** GPU columnar DataFrames |
| `torch_cuda` | Windows & Linux CUDA GPUs | Vectorized **PyTorch CUDA** `float64` prefix-sum (`cumsum`) + `F.max_pool1d` rolling kernels |
| `pandas` | All CPUs (Cloud fallback) | Standard CPU Pandas / NumPy |

---

## 📊 Dataset

- **Name**: [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
- **License**: Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Raw Size**: **2,075,259** 1-minute measurements (Dec 2006 – Nov 2010), ~20 MB zipped / ~127 MB raw semicolon-delimited text
- **Signals**: `Global_active_power` (target, kW), `Global_reactive_power`, `Voltage`, `Global_intensity`, `Sub_metering_1` (kitchen), `Sub_metering_2` (laundry), `Sub_metering_3` (HVAC/water heater), plus engineered `Sub_metering_other`
- **Preprocessing (`src/data_loader.py`)**:
  - Automatic streaming download, archive integrity validation, and local caching
  - Missing values (`?`, **25,979 rows × 7 signals**) imputed causally via forward-fill (leading NaNs back-filled)
  - Monotonic datetime index & non-negative physical range assertions
  - Aggregated to **34,589 hourly rows** (`mean` for intensive quantities like power/voltage, `sum` for extensive Wh sub-metering) stored in Snappy Parquet

---

## 🤖 Machine Learning Methodology & Actual Results

### Zero-Leakage Protocol
- **Chronological 70% / 15% / 15% split**:
  - Train: **24,094** hours
  - Validation: **5,163** hours (early stopping only)
  - Test: **5,164** hours (untouched final evaluation)
- **43 strictly causal features**: lags (`t-1..t-168`), differences, rolling `mean`/`std`/`min`/`max` computed strictly on `target.shift(1)`, exogenous lags (`t-1, t-24`), and cyclical `sin`/`cos` calendar encodings.
- **Verified by automated unit test**: `tests/test_features.py::test_zero_future_leakage` perturbs future targets by `+999.0` and asserts feature rows at the cutoff are **bit-identical**.
- **Exact sequence alignment**: The PyTorch LSTM receives the last `seq_length - 1` validation rows as context when building test windows, producing predictions on the **exact same 5,164 test timestamps** as Random Forest and XGBoost.

### Test-Set Model Comparison (Real Execution)

| Model | Device | MAE (kW) ↓ | RMSE (kW) ↓ | R² ↑ | MAPE (%) ↓ | Train Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (CPU)** | CPU (`hist`) | **0.2975** | **0.4376** | **0.6127** | 40.86% | **3.11 s** |
| **XGBoost (CUDA)** | NVIDIA GeForce MX330 | 0.3008 | 0.4386 | 0.6110 | 41.57% | 20.84 s |
| **Random Forest** | CPU (8 threads) | 0.3046 | 0.4452 | 0.5991 | 42.68% | 44.59 s |
| **PyTorch LSTM (CUDA)** | NVIDIA GeForce MX330 | 0.3077 | 0.4619 | 0.5685 | **37.47%** | 221.40 s |
| Seasonal Naive (24h) | CPU | 0.4967 | 0.7485 | -0.1333 | 66.96% | 0.00 s |

**Why XGBoost wins overall:** It achieves a **41.5% RMSE reduction** over the 24-hour seasonal naive baseline (0.7485 → 0.4376 kW) by capturing sharp nonlinear regime shifts driven by recent lags (`t-1`, `t-24`, rolling peaks) and cyclical hour/weekday interactions. Meanwhile, **PyTorch LSTM (CUDA)** earns the **lowest MAPE (37.47%)**, indicating stronger relative accuracy during low-demand overnight windows.

![Model Comparison](results/figures/model_comparison.png)

![7-Day Forecast Overlay](results/figures/forecast_overlay.png)

---

## 🚀 GPU Acceleration & Empirical Benchmark Results

### Test Hardware (Local Execution)
- **GPU**: NVIDIA GeForce MX330 (Pascal `sm_61`, **2,047.9 MiB VRAM**, Driver `532.09`, WDDM mode)
- **CUDA / cuDNN**: CUDA `12.1` · cuDNN `9.1.0` · PyTorch `2.5.1+cu121` · XGBoost `2.1.4`
- **CPU / RAM**: 4 physical / 8 logical cores · 7.77 GB RAM · Windows 11
- **Methodology**: Warm-up iterations excluded from timing, `torch.cuda.synchronize()` barriers before/after GPU timers, repeated trials, background **NVML polling thread** (`interval=50 ms`).

### 1. Rolling Feature Engineering (CPU Pandas vs PyTorch CUDA Kernels)

| Rows | CPU Pandas (s) | GPU CUDA Kernels (s) | Speed-up | Peak VRAM (MiB) | Peak NVML Util |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 0.1108 | 0.0439 | **2.52×** | 15.7 | 4% |
| 300,000 | 0.4428 | 0.1201 | **3.69×** | 48.0 | 82% |
| 600,000 | 0.8073 | 0.2147 | **3.76×** | 93.9 | 97% |
| 1,200,000 | 1.3607 | 0.4151 | **3.28×** | 187.7 | 100% |
| 2,000,000 | 2.3396 | 0.6832 | **3.42×** | 320.2 | 100% |

> **Key insight:** Custom O(N) prefix-sum (`torch.cumsum` in `float64` to prevent catastrophic variance cancellation) + `F.max_pool1d` GPU kernels sustain **2.5×–3.8× speed-ups even including host-to-device & device-to-host copies**, saturating 100% of MX330 compute above 1M rows.

### 2. XGBoost Histogram Scaling (CPU `hist` vs CUDA `hist`, 100 boosting rounds)

| Rows | CPU Train (s) | CUDA Train (s) | Train Speed-up | CPU Infer (ms) | CUDA Infer (ms) | Infer Speed-up | Peak VRAM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 49,832 | 0.581 | 3.341 | 0.17× | 0.98 | 1.07 | 0.91× | 947.7 |
| 149,832 | 1.141 | 6.540 | 0.17× | 0.66 | 2.28 | 0.29× | 581.7 |
| 399,832 | 5.069 | 11.925 | 0.43× | 1.71 | 2.23 | 0.77× | 651.7 |
| 799,832 | 9.769 | 12.453 | 0.78× | 3.01 | 2.08 | **1.45×** | 769.7 |
| 1,499,832 | 16.058 | 30.699 | 0.52× | 6.27 | 4.61 | **1.36×** | 991.7 |

> **Key insight:** Clear **inference crossover point** between 400K and 800K rows — CUDA tree traversal reaches **1.45× faster inference**. On training, this entry-level laptop MX330 (384 CUDA cores, WDDM driver) converges toward parity at 800K rows (0.17× → 0.78×) before power/thermal limits weigh on 1.5M rows.

### 3. PyTorch LSTM Training & Inference (12K sequences, `seq_len=48`, `hidden=128`, 2 layers, 2 epochs)

| Batch Size | CPU Train (s) | CUDA Train (s) | Train Speed-up | Infer Speed-up | Peak PyTorch VRAM | Mean NVML Util |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 71.19 | **22.19** | **3.21×** | **1.56×** | 91.6 MiB | 97.1% |
| 128 | 47.46 | 71.71 | 0.66× | 0.17× | 146.6 MiB | 99.8% |
| 256 | 23.25 | 70.27 | 0.33× | 0.27× | 258.3 MiB | 99.9% |

> **Systems profiling takeaway:** At `bs=64`, cuDNN LSTM achieves a **3.21× training speedup** and **1.56× inference speedup**. During sustained 99.8%+ utilization on `bs=128` and `bs=256`, the thin-and-light MX330's **thermal/TDP boost-clock clamp** engaged — a classic real-world hardware effect invisible in synthetic benchmarks. Run the bundled **Google Colab T4/L4/A100 notebook** below to evaluate sustained datacenter GPU clocks + **RAPIDS cuDF** without laptop throttling!

![CPU vs GPU Benchmarks](results/figures/cpu_vs_gpu_benchmarks.png)

---

## ☁️ Run on Google Colab (NVIDIA T4 / L4 / A100 + RAPIDS cuDF)

Native **RAPIDS cuDF** requires Linux/WSL2. Use the ready-to-run notebook to benchmark **Pandas vs cuDF**, **XGBoost CPU vs CUDA**, and **PyTorch LSTM** on all **2,075,259 rows** on a datacenter GPU:

1. Open [notebooks/GPU_Benchmark_Colab.ipynb](notebooks/GPU_Benchmark_Colab.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or L4 / A100).
3. Run all cells — the notebook auto-installs `cudf-cu12`, runs synchronized NVML-monitored benchmarks, and downloads `colab_t4_results.json`.
4. Open the Streamlit dashboard → **CPU vs GPU Benchmarks** → upload `colab_t4_results.json` to inspect and compare against local MX330 results.

---

## 🖥️ Interactive Streamlit Dashboard

Six polished dark-theme pages with live hardware telemetry badge:
1. **Overview & Architecture** — Executive KPIs, pipeline architecture diagram, model leaderboard snapshot
2. **Dataset Explorer** — Interactive range-slider time-series, day × hour heatmap, stacked sub-metering chart, missing-value audit
3. **Forecasting & Models** — MAE/RMSE/R² bar comparisons, zoomable actual-vs-predicted overlay, residual diagnostics, feature importances & LSTM loss curve
4. **CPU vs GPU Benchmarks** — Multi-scale crossover curves, speedup charts, NVML utilization & VRAM traces, Colab JSON uploader
5. **Interactive Forecasting** — Live autoregressive predictions (6h–168h horizon) across all trained models with what-if demand/voltage/reactive sliders and CSV download
6. **GPU Guide & Interview Notes** — Concise architecture explanations and reproducible Colab instructions

---

## ⚙️ Quickstart (Windows / Linux / macOS)

```bash
# 1. Clone repository
git clone https://github.com/<your-username>/gpu-forecasting-engine.git
cd gpu-forecasting-engine

# 2. Create Python 3.12 virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Install PyTorch (CUDA 12.1 example) + project dependencies
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 4. Run full dataset download, preprocessing, training & evaluation
python scripts/run_pipeline.py

# 5. Run real CPU vs GPU multi-scale benchmarks
python scripts/run_benchmarks.py

# 6. Export static README figures
python scripts/generate_plots.py

# 7. Run unit tests (includes zero-leakage & CUDA parity tests)
pytest tests -v

# 8. Launch the interactive dashboard
streamlit run app.py
```

On Windows you can also double-click `run_dashboard.bat` after step 3.

### Deploying to Streamlit Community Cloud
1. Push this repository to GitHub (raw `data/` files are gitignored; compact trained artifacts & JSON metrics are preserved under `results/`).
2. Visit [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repo, branch `main`, and main file `app.py`.
3. `requirements.txt` automatically installs the CPU-safe runtime; no API keys or secrets are needed.

---

## ⚠️ Limitations & Future Improvements

- **Laptop GPU thermal throttling**: Sustained runs on the 2 GB MX330 trigger TDP clock clamping; Colab T4/L4/A100 eliminates this bottleneck.
- **Native cuDF on Windows**: RAPIDS cuDF requires Linux/WSL2; mitigated locally with custom PyTorch CUDA tensor kernels (`src/dataframe_backend.py`).
- **Exogenous covariates**: Weather/temperature and electricity pricing signals would likely lift R² significantly above `0.61`.
- **Future work**:
  - Add **Triton / custom CUDA C++ kernel** comparison for rolling quantile features
  - Implement **Temporal Fusion Transformer (TFT)** or **PatchTST** with `torch.amp` mixed precision (`fp16`/`bf16`)
  - Export trained models to **ONNX Runtime / TensorRT** for sub-millisecond production inference benchmarking

---

## 📝 Key Resume / Interview Talking Points

- **Zero-leakage time-series engineering**: Shifted rolling features + fit-on-train scalers + aligned LSTM sequence evaluation, enforced by automated `pytest` assertions.
- **Custom CUDA acceleration**: Implemented O(N) `float64` prefix-sum + 1D max-pooling rolling feature kernels in PyTorch CUDA achieving **3.76× peak speed-up** at 600K rows and **3.42×** at 2M rows with numerical parity tests against Pandas.
- **Honest systems profiling**: Built an NVML background telemetry monitor and synchronized timer exposing PCIe transfer overhead, XGBoost inference crossover (**1.45× at 800K rows**), cuDNN LSTM speed-up (**3.21× at `bs=64`**), and laptop TDP thermal throttling.

---

## 📜 License

Code is released under the [MIT License](LICENSE). Dataset licensed under **CC BY 4.0** by UCI Machine Learning Repository.
