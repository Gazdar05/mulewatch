# Day 23: MLflow records, the model registry, and tree v2 in ONNX

> **2026-12-24: the ONNX code and its three packages were removed, with Zayyan's yes.** The export failed the check written before it (32 of 1.19 million account-days differ by more than allowed), and nothing used it. The failed result stays: `docs/onnx_check_rule.json`, `docs/onnx_check.json`, `docs/onnx_diagnosis.json`. The code is in the git history up to commit 902ed92. The text below is the original record.

Written 2026-12-22. Evaluated on a public synthetic benchmark (IBM AMLworld HI-Small). Nothing here is a
new result: no model was trained, tuned or changed, no label was read, and test and stress stay closed
(the unlock log still has exactly 2 lines).

## What was done

| Part | Files | Result |
|---|---|---|
| MLflow copy of the run logs | src/mulewatch/tracking.py, scripts/track_runs.py, docs/mlflow_manifest.json | 9 run logs, 290 runs, every cell read back identical: PASS |
| Model registry by sha256 | same | 3 frozen models registered, each hash recomputed from the file: PASS |
| Telemetry off | tracking.mlflow_module(), tests/test_tracking.py | switched off before mlflow is imported; tested in a clean child process |
| Tree v2 in ONNX | src/mulewatch/onnx_export.py, scripts/export_onnx.py, docs/onnx_check.json | **FAIL** under the rule committed first (docs/onnx_check_rule.json) |
| Why it failed | scripts/diagnose_onnx.py, docs/onnx_diagnosis.json | the converter is faithful; rounding the inputs to float32 moves a few account-days across a split |

How to rebuild and look: `python scripts/track_runs.py --rebuild`, then `python scripts/mlflow_ui.py`
(serves the UI on 127.0.0.1 only, telemetry off). The store is `mlruns/store/mlflow.db` (gitignored).

## Decisions and reasons

**D23-1. The CSV files stay the official record; MLflow holds a checked copy.** The results table
(docs/results/results.csv) and the run logs are committed and reviewed line by line. MLflow's store is a
binary database that git cannot review. So MLflow is a view for browsing and charts, and every build
proves the copy is exact. If the two ever differ, the CSV wins.

**D23-2. One run per CSV row, every cell as a parameter, numeric cells also as metrics.** A parameter
is stored as text, so `0.123456789012345` comes back exactly as written; a metric is a float, which
would round long decimals. Numeric columns are logged as metrics as well, so the UI can draw them. Each
run carries the file's sha256 and its row number, so any run can be traced to its line.

**D23-3. A column counts as numeric only if every non-empty cell is a number.** Found while building:
a commit hash such as `7552e57` reads as the number 7.552 × 10^57 and `14e4dc1` does not, so cell-by-cell
guessing stored half of a commit column as metrics (one as infinity). The column-level rule keeps such
columns as text. A test with these two hashes guards it.

**D23-4. The registry lists the frozen models by reference, not by copy.** Each registered version
points at the model file on this laptop and carries its frozen sha256 as a tag. No model file is
duplicated, and the check recomputes the hash from the file every time, so a changed file is caught
even if its tag still looks right. Registered: mulewatch-gnn (models/gnn_day15.pt), mulewatch-tree-v1
(models/tree_day9.txt), mulewatch-tree-v2 (models/tree_v2.txt), each version 1. Registering a file whose
hash differs from its manifest is refused.

**D23-5. A local SQLite file, no MLflow server.** One file under mlruns/, read and written in-process.
Nothing listens on a port during a build; a test fails any connection beyond 127.0.0.1 while a whole
store is built. The UI, when opened, binds 127.0.0.1 only.

**D23-6. Telemetry is switched off before mlflow is ever imported.** MLflow 3.19 sends usage data
unless `MLFLOW_DISABLE_TELEMETRY` or `DO_NOT_TRACK` is set (mlflow/telemetry/utils.py). Project code
imports mlflow only through `tracking.mlflow_module()`, which sets both and then asks MLflow whether
telemetry is off. It refuses if mlflow was already imported without the switch. MLflow also turns
telemetry off by itself under pytest and in CI, so the tests remove those markers in a child process.
Without this, the test would pass even with the switch removed. A second test proves the child really
has telemetry on without our switch.

**D23-7. ONNX opset 15.** The converter (onnxmltools 1.17.0) refuses opset 17 and converts to at most 15;
ONNX Runtime 1.32.0 runs 15. Nothing in a tree model needs a newer opset.

**D23-8. The tolerance was set before the comparison and is not changed after it.** The rule
(docs/onnx_check_rule.json, commit e55c157) was committed before any real comparison; the validation-use
log row 33 was written before the read. The rule: the probability from ONNX Runtime must be within 1e-4
of LightGBM's on every saved account-day of Sep 3-8. The ONNX input is float32, as a browser would use.

## The ONNX result: FAIL, and why

On 1,194,134 account-days, 32 differ by more than 1e-4 (34 by more than 1e-6); the largest difference
is 0.064. No row is empty in one and not the other. Each day's top 100 is the same in both: 100 of 100
on all 6 days (reported, not part of the rule). Under the rule the verdict is **FAIL**.

The diagnosis compared ONNX with LightGBM fed the same float32-rounded inputs. Over all rows the largest
difference is 0.00000038 (3.8e-07): the converter reproduces the trees. On the 32 rows, LightGBM itself
moves by 0.00018 to 0.064 when its inputs are rounded to float32. A value such as a dollar amount, once
rounded, falls on the other side of a split threshold, and that tree adds a different leaf. The columns
that change on those rows are mostly dollar amounts (`usd_in` on 26 of them, `max_usd_in` 25,
`prev_usd_in` 25, `usd_out` 10). The rows are spread over all six days (5, 4, 6, 6, 6, 5).

**What the rule's reasoning missed.** It expected only float32 rounding in the sum of the 448 trees,
which stays far below 1e-4. It did not consider rounding the inputs themselves, which can change which
leaf a tree picks. The tolerance is not loosened after seeing this: the rule says the file is not used.

**Consequence, as the rule says.** `models/tree_v2.onnx` (sha256 3a84b87e..., gitignored) is **not** used
for the browser demo and is **not** registered. Tree v2, its scores and the rule are unchanged. This is
a finding, not a hard stop: the rule could be applied as written and no frozen file needs a change.

**Options for Zayyan before Phase 6 (nothing done):** (a) the demo shows saved LightGBM scores as a
static file and runs no model in the browser, the way the service serves saved scores (recommended:
nothing new to check); (b) a float64 path in the browser, with a new rule committed before a new
comparison; (c) accept float32 differences under a new rule written before any new comparison. Any of
them is Zayyan's call.

**Decided by Zayyan, 2026-12-22: option (a).** The demo shows saved scores and runs no model in the
browser (docs/phase4_plan.md, "Decision: the Phase 6 demo shows saved scores").

## Tests and planted bugs

tests/test_tracking.py (14 tests) and tests/test_onnx_export.py (6 tests). Thirteen bugs were planted, one
at a time, and the file restored after each:

| Planted bug | Caught |
|---|---|
| telemetry switch removed | yes |
| refusal of an mlflow imported earlier removed | yes |
| round trip ignores changed cells | yes, after the test was strengthened (see below) |
| numeric rule uses "any cell" instead of "every cell" | yes |
| registry skips the registered sha256 tag | yes, after a new test (see below) |
| register accepts a changed file | yes |
| results.csv left out of the run logs | yes |
| a run's source hash written wrong | yes |
| ONNX input columns reversed | yes |
| tolerance never checked | yes |
| an edited rule not flagged | yes |
| rows empty in both counted as different | yes |
| one-sided empty ignored in the verdict | not catchable: a one-sided empty already counts as infinitely far, so this change does nothing |

First run: 10 of 13. The changed-cell test also triggered the file-hash check, so it passed with the
cell check removed; it now asserts both messages. The registry test always changed the file too; a new
test changes only the registered tag. Rerun: 12 of 12 real bugs caught. While writing the tests,
compare() was fixed so a row empty in both counts as equal. No saved row is empty, so the result is
unchanged.

## CI

Until 2026-12-22, CI did not install the `tracking` extra, so the MLflow and ONNX tests skipped there and
ran only in the local gate. Since Zayyan's approval of 2026-12-22, the test job installs the `tracking`
and `investigator` extras inside GitHub's runner (pip only), with the torch check kept and a step that
fails if an extra is missing (docs/investigator.md, D30-7). MLflow turns its telemetry off by itself in
CI as well, and the project sets the off switch before import anyway.

**2026-12-24:** MLflow still holds release 1's run logs only, on purpose. Release 2 and 3 runs are in `docs/results/*.csv`, which stay the official record.
