# PIMST-AQ 2.0

Source code for **Physics-Informed Multi-Scale Temporal Attention Network (PIMST-AQ 2.0) for Urban Air Quality Forecasting, Uncertainty Quantification and Pollution Early Warning**.

## Authors
- **Caroline Priyanka Evelyne P.** (Research Scholar) — `carolinepriyankaevelyne.p.ece@sathyabama.ac.in`  
  Department of Electronics and Communication Engineering, Sathyabama Institute of Science and Technology, Chennai, Tamil Nadu 600119, India
- **Dr. Bethanney Janney J.** (Corresponding Author) — `Bethanneyjanney.biomed@sathyabama.ac.in`  
  Department of Biomedical Engineering, School of Bio and Chemical Engineering, Sathyabama Institute of Science and Technology, Chennai, Tamil Nadu 600119, India

## Repository Contents (Source Code Only)
```text
.
├── 01_DATA_ENGINEERING/
│   ├── leakage_free_preprocessor.py     # Forward-only imputation, causal features, purged splits, CPCB NAQI
│   └── audit_leakage_verifier.py        # Automated zero-leakage & breakpoint checks
├── 02_PHYSICS_ENGINE/
│   └── atmospheric_physics.py           # Kappa-Kohler / Leighton proxies & differentiable physics loss
├── 03_SPATIOTEMPORAL_GRAPH/
│   └── station_graph.py                 # Geodesic / wind-advection station adjacency builder
├── 04_TEMPORAL_MODELS/
│   └── causal_tcn_attention.py          # Multi-scale causal dilated TCN + BiLSTM + multi-head attention
├── 05_REGIME_ADAPTATION/
│   └── regime_classifier.py             # Atmospheric regime classification module
├── 06_UNCERTAINTY/
│   └── temporal_conformal.py            # Static, causally delayed rolling, and ACI conformal calibration
├── 07_EXPERIMENT_RUNNERS/
│   ├── run_master_benchmark.py          # 11 models x 6 horizons (1, 6, 12, 24, 48, 168 h)
│   ├── run_ablation_study.py            # 12 variants (5 seeds each for neural variants, H = 24 h)
│   ├── run_generalization_transfer.py   # Delhi NCT -> Bengaluru zero-shot & few-shot transfer (H = 24 h)
│   ├── run_statistical_validation.py    # Diebold-Mariano (Newey-West HAC) & block bootstrap (H = 24 h)
│   ├── run_feature_importance.py        # Permutation feature importance (H = 24 h, 5 repeats)
│   └── measure_compute_cost.py          # GPU (CUDA) & CPU wall-clock training/inference cost benchmark
├── 09_VISUALIZATIONS/
│   └── generate_publication_figures.py  # 300 DPI matplotlib figure generator
├── run_pipeline.py                      # End-to-end pipeline runner
├── requirements.txt
├── environment.yml
└── .gitignore
```

## Setup
```bash
conda env create -f environment.yml
conda activate pimst_aq_v2
# or with pip:
pip install -r requirements.txt
```

## Running the Pipeline
Place `delhi_hourly_clean.parquet` and `bengaluru_hourly_clean.parquet` in a directory and point `PIMST_DATA_DIR` to it:

```bash
# Windows PowerShell
$env:PIMST_DATA_DIR="path\to\processed_data"
python run_pipeline.py

# Linux / macOS
PIMST_DATA_DIR=/path/to/processed_data python run_pipeline.py
```

Optional environment variables:
- `PIMST_BASE_DIR`: Repository root (defaults to the directory of `run_pipeline.py`).
- `PIMST_RESULTS_DIR`: Output folder for CSV/JSON/model artifacts (defaults to `08_EXPERIMENT_RESULTS`).
- `PIMST_FIG_DIR`: Output folder for figures (defaults to `<PIMST_RESULTS_DIR>/figures`).
- `PIMST_EPOCHS`: Neural training epochs (default: `12`).
- `PIMST_SEEDS`: Comma-separated seeds for the ablation study (default: `42,101,2024,7,999`).
- `PIMST_PERM_REPEATS`: Repeats for permutation importance (default: `5`).
- `PIMST_HORIZONS`: Comma-separated horizons for `run_master_benchmark.py` (default: `1,6,12,24,48,168`).

## Note on GPU Execution
PyTorch scripts automatically select CUDA when available (`torch.cuda.is_available()`). On NVIDIA GPUs, `cudnn.benchmark = True` (`deterministic = False`) is enabled to avoid slow deterministic fallback kernels for dilated convolutions and LSTMs, and inference uses batched forward passes (`batch_size = 1024`).
