# Heart ML Dashboard (Dash + PyTorch)

Interactive Dash app that trains a simple MLP on a public heart-disease dataset and visualizes metrics (loss, accuracy) read from TensorBoard logs.

## Features
- Train a PyTorch MLP with configurable epochs/lr/batch sizes
- Logs to TensorBoard under `runs/heart/<run-id>`
 - Logs to TensorBoard under `runs/<dataset-name>/<run-id>` (e.g., `runs/heart`, `runs/cancer`)
- View train/val/test metrics directly in the Dash UI
- Multi-page app (`/` and `/about`)

## Prerequisites
- Python 3.10+ recommended
- Windows PowerShell

## Setup

```pwsh
# Create/activate a virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install deps
pip install -r requirements.txt
```

## Run the app

```pwsh
python app.py
```

Then open http://127.0.0.1:8050 in your browser.

## Choose your own dataset (CSV)
- On the Home page, paste a CSV URL into "Dataset URL (CSV)" and set the target column name.
- GitHub file links work too — paste either the raw link or a normal `github.com/.../blob/...` link (the app will convert it to raw).
- Only numeric feature columns are used automatically. Non-numeric target labels are supported (they're encoded internally).
 - Runs are grouped by dataset filename: training on `heart.csv` goes to `runs/heart`, on `cancer.csv` to `runs/cancer`.

## Optional: Open TensorBoard
Logs are written to `runs/heart`. You can also open TensorBoard:

```pwsh
python -m tensorboard.main --logdir runs
```

## Notes
- First run will download the CSV dataset from GitHub.
- Training runs on GPU if CUDA is available, otherwise CPU.
- If you change dependencies, re-install with `pip install -r requirements.txt`.
