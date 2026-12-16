# Notebooks

1. In VS Code, open `notebooks/02_eda_hi_small.ipynb` (GitHub also shows it with the charts already drawn).
2. Click **Select Kernel** (top right) and choose **MuleWatch (.venv)**, or the interpreter in `.venv`.
3. Run **Restart** then **Run All**. It takes about 20 seconds and only reads the data.
4. It needs the loaded database `data/mulewatch.duckdb` and `data/raw/HI-Small_Patterns.txt`, which are not in the repo (see `scripts/validate_hi_small.py`).
5. `notebooks/03_labels.ipynb` (Day 3: what we predict) works the same way, but first run `.venv/Scripts/python scripts/build_labels.py`; it reads the label files in `data/labels/` (not in the repo).
6. `notebooks/04_split.ipynb` (Day 4: which rows are used for what) needs the split files too: run `.venv/Scripts/python scripts/build_splits.py` first. It only reads, and it refuses to open the locked test rows.
7. `notebooks/05_metrics_and_floor.ipynb` (Day 5: how we score, and the simple rules to beat) needs the database and the split files. It scores validation only.
8. `notebooks/06_features.ipynb` (Day 6: the first features) needs the feature files: run `.venv/Scripts/python scripts/build_features.py` first.
9. `notebooks/07_features.ipynb` (Day 7: speed, bursts and bank size) needs the same feature files, built by `scripts/build_features.py`. It builds a small made-up database in a temporary folder to show the code on a toy example.
10. First time only: `pip install -e ".[notebook]"` adds the notebook packages (ipykernel, matplotlib, nbclient).
