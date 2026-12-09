# Transfer Learning for Phishing and Malicious Website Screenshot Classification

A PyTorch benchmark comparing **Transfer Learning** (`MobileNetV2` and `ResNet-18` pretrained on ImageNet) against a **CNN trained from scratch** (`ScratchCNN`) for classifying website screenshots as **legitimate** or **phishing**.

## Dataset

- **Source**: [`shresthsamyak/phishing-website-screenshots`](https://huggingface.co/datasets/shresthsamyak/phishing-website-screenshots) (Hugging Face Datasets)
- **Labels**: `0` = legitimate, `1` = phishing
- **Preparation (`src/prepare_data.py`)**:
  - Filters out any flagged blank/error/captcha captures
  - Deduplicates by `image_hash` to prevent split leakage
  - Pairs all available phishing screenshots with a brand-stratified subset of legitimate screenshots
  - Resizes RGB images to `256x256` and creates deterministic `70% / 15% / 15%` stratified `train / val / test` splits in `data/dataset_manifest.csv`

## Project Structure

```text
.
├── app.py                      # Direct Web UI launcher
├── run.bat                     # 1-command Windows runner (setup + launch)
├── run_project.py              # Unified pipeline / CLI / Web UI runner
├── requirements.txt
├── README.md
├── web/
│   └── index.html              # PhishVision sidebar UI (auth, scanners, vault, benchmarks)
├── src/
│   ├── __init__.py
│   ├── prepare_data.py         # Download, filter, deduplicate, resize, and split dataset
│   ├── dataset.py              # PyTorch Dataset, transforms, and balanced class weights
│   ├── models.py               # ScratchCNN, MobileNetV2, ResNet-18, and size helpers
│   ├── metrics.py              # Classification metrics, latency benchmark, and plots
│   ├── train_and_benchmark.py  # End-to-end vision training, evaluation, and plotting
│   ├── url_detector.py         # TF-IDF + lexical URL phishing classifier
│   ├── db.py                   # SQLite users, sessions, and scan history vault
│   ├── webapp.py               # Local HTTP server & REST/inference APIs
│   ├── demo.py                 # Fast CLI test-set evaluation & sample predictions
│   └── predict.py              # Single-screenshot inference CLI
├── data/
│   ├── dataset_manifest.csv    # 856 deduplicated screenshots split 70/15/15
│   ├── phishvision.db          # SQLite users, sessions, and scan audit log
│   ├── processed/              # Resized 256x256 legitimate & phishing PNGs
│   └── uploads/                # User-uploaded screenshots organized by user_<id>
└── outputs/
    ├── checkpoints/            # Saved .pt vision models & url_detector.joblib
    ├── plots/                  # Evaluation comparison PNG charts
    └── results/                # Benchmark CSV & JSON reports
```

## Setup & Usage

### 1-Command Execution (Launches Interactive Web App)

From PowerShell or Command Prompt inside the project folder:

```powershell
.\run.bat
```

This opens **PhishVision** at `http://127.0.0.1:8000` with:
- **User Login & SQLite Vault (`data/phishvision.db`)**: PBKDF2-SHA256 user accounts (`admin` & `analyst`), persistent sessions, saved screenshot uploads (`data/uploads/`), and full screenshot + URL scan audit history.
- **Dual Threat Scanner**: upload/select webpage screenshots (`MobileNetV2`, `ResNet-18`, `ScratchCNN`) OR analyze suspicious URLs (`src/url_detector.py` — Char N-Gram TF-IDF + 16 lexical features).
- **Scan History & User Management**: inspect/filter past screenshots and verdicts; admins can manage users and view scans across all accounts.
- **Benchmark & Visual Plots**: interactive comparison table, KPI cards, and all 4 evaluation charts.
- **How It Works**: visual pipeline breakdown for project presentations.

Optional flags:
- `.\run.bat --cli` — run terminal-only evaluation & sample predictions
- `.\run.bat --retrain` — re-train all three models and regenerate plots
- `.\run.bat --fresh` — re-download/prepare dataset and re-train from scratch
- `.\run.bat --predict path\to\screenshot.png` — classify a single screenshot via CLI

### Individual Stage Commands

```powershell
# 1. Activate environment (created with uv + Python 3.12)
.venv\Scripts\activate

# 2. Download and prepare dataset
python -m src.prepare_data --max-legitimate 450

# 3. Train and benchmark all three models
python -m src.train_and_benchmark --epochs 6 --freeze-epochs 2 --batch-size 32

# 4. Run live evaluation & sample predictions
python -m src.demo

# 5. Run inference on a single screenshot
python -m src.predict path\to\screenshot.png --checkpoint outputs\checkpoints\mobilenet_v2_best.pt
```

## Observed Benchmark Results (CPU: Intel Core i3-6006U, 6 epochs)

Dataset splits after deduplication (`856` images): `train = 599` (`315` legit / `284` phishing), `val = 128` (`67` / `61`), `test = 129` (`68` / `61`).

| Model | Paradigm | Accuracy | Precision | Recall | F1 (Phish) | ROC-AUC | PR-AUC | Train Time (s) | Disk Size (MB) | Mean Latency (ms) | Throughput (img/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | From Scratch | 0.7984 | 0.8431 | 0.7049 | 0.7679 | 0.8795 | 0.8989 | 605.54 | 1.624 | 59.15 | 16.91 |
| `mobilenet_v2` | Transfer Learning | **0.8217** | 0.8393 | **0.7705** | **0.8034** | **0.9072** | **0.9234** | **603.19** | 8.726 | **47.51** | **21.05** |
| `resnet18` | Transfer Learning | 0.8140 | 0.8364 | 0.7541 | 0.7931 | 0.8942 | 0.9109 | 734.45 | 42.714 | 91.77 | 10.90 |

### Key Takeaways

- **Transfer learning wins on detection performance**: `MobileNetV2` improves phishing F1 from `0.7679` to `0.8034` (`+3.55%`), Recall from `0.7049` to `0.7705` (`+6.56%`), and ROC-AUC from `0.8795` to `0.9072`.
- **Efficiency**: `MobileNetV2` is both the **most accurate** model and the **fastest at inference** (`47.51 ms/image`, `21.05 img/s`), while taking `8.73 MB` on disk (`~4.9x` smaller than `ResNet-18`).
- **From-scratch baseline**: `ScratchCNN` has the smallest disk footprint (`1.62 MB`, `422,050` parameters) but lags in recall (`18` false negatives vs. `14` for `MobileNetV2`) and takes nearly the same training time as `MobileNetV2` (`605.54 s` vs. `603.19 s`).

Generated artifacts are saved in `outputs/results/` (`benchmark_summary.csv`, `benchmark_details.json`, `training_history.csv`) and `outputs/plots/` (`training_curves.png`, `roc_pr_curves.png`, `confusion_matrices.png`, `efficiency_tradeoffs.png`).
