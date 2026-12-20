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
10. `notebooks/08_network_shape.ipynb` (Day 8: fan-in, two-way partners, shared middles and cycles) needs the same feature files, built by `scripts/build_features.py`. It also builds a small made-up database in a temporary folder and checks the code against an independent count. It takes about 2.5 minutes to run.
11. `notebooks/09_tree_model.ipynb` (Day 9: the first tree model) needs the feature files and `pip install -e .` (it adds lightgbm). It re-reads the saved results and fits the final model again on a toy table and on the real rows (about 2 minutes).
12. `notebooks/10_evaluation.ipynb` (Day 10: which laundering the tree finds, what it relies on, and the leak checks) needs the same files plus the saved model `models/tree_day9.txt`, made by `scripts/train_tree.py final`. It reads the saved Day 10 results and re-runs the quick checks (about 2 minutes).
13. `notebooks/12_graph.ipynb` (Day 12: the graph the GNN will see) needs the feature files and the graph files: run `.venv/Scripts/python scripts/build_graph.py` first. Its memory section reads the saved results in `docs/results/gnn_memory_real.csv`; it draws with networkx (in the `notebook` extra).
14. `notebooks/11_gpu_memory.ipynb` (Day 11, written on Day 13b: does a GNN fit on the 8 GB card) reads only saved files: `docs/gpu_check.md`, `docs/results/gnn_memory.csv` and `docs/results/gnn_memory_real.csv`. No data and no GPU are needed.
15. `notebooks/13_sampling.ipynb` (Day 13: neighbour sampling and the midnight guard) reads `docs/results/sampling_checks.csv` and `docs/gnn_neighbour_budget.json`, and runs the sampler on small made-up graphs. It needs the `gnn` extra (torch, torch_geometric, pyg_lib); no data files.
16. `notebooks/14_gnn_training.ipynb` (Day 14: the first GNN runs, on the training days only) reads only saved files: `docs/results/gnn_runs.csv`, `docs/results/holdout.csv` and `configs/gnn.toml`. No data and no GPU are needed.
17. `notebooks/15_gnn_validation.ipynb` (Day 15: the GNN on the validation days, next to the tree) reads only saved files: the Day 15 result tables in `docs/results/`, `docs/gnn_manifest.json` and `docs/model_plan_v2_gnn_tries.json`. No data and no GPU are needed.
18. `notebooks/16_gnn_ablations.ipynb` (Day 16: the GNN with one part removed or changed) reads only `docs/results/gnn_ablations.csv` and `docs/results/gnn_shuffle_diagnosis.csv`. No data and no GPU are needed.
19. `notebooks/17_gnn_profile.ipynb` (Day 17: how long the GNN takes and how much GPU memory it needs) reads only `docs/results/gnn_profile.csv`. No data and no GPU are needed.
20. `notebooks/18_tree_v2.ipynb` (Day 17b: the second tree and the three models side by side) reads only saved result files and manifests. No data and no GPU are needed.

First time only: `pip install -e ".[notebook]"` adds the notebook packages (ipykernel, matplotlib, nbclient).
