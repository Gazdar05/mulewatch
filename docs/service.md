# The local scoring service (Day 21)

Code: `src/mulewatch/service.py`, started with `scripts/serve.py --port 8000`. Tests: `tests/test_service.py`. Notebook: `notebooks/22_service.ipynb`. Plan: `docs/phase4_plan.md` (approved 2026-12-21). Packages: the `service` extra in `pyproject.toml` (fastapi 0.168.3, uvicorn 0.58.0, httpx 0.29.0 and 11 dependencies, licences in CLAUDE.md).

Models evaluated on a public synthetic benchmark (IBM AMLworld HI-Small). This is not a real bank system and is not production-ready.

## Release 2 is served since 2026-12-24
`scripts/serve.py` now serves the release 2 models. `--release 1` still gives everything described below, unchanged.

| | Release 2 (default) | Release 1 |
|---|---|---|
| Data and days | HI-Medium, Sep 3-8 | HI-Small, Sep 3-8 |
| Sets the place | partner tree, because it won the final test ([model card](model_card_v3.md)) | GNN |
| Second opinion | GNN | tree v2 |
| Reasons | partner tree, 86 columns: the same model that sets the place | tree v2, 40 columns |
| Fields in answers | `score_partner`, `rank_partner`, `score_gnn`, `rank_gnn` | `score_gnn`, `rank_gnn`, `score_tree_v2`, `rank_tree_v2` |
| Days marked in-sample | **all six** | Sep 3-6 |

- **Every release 2 score shown is in-sample.** The models learned from exactly these six days, and the service may not serve any other. So it shows how the tool works, not how good the models are. Every answer says so.
- **One of three trained versions is served** (seed 0). The published numbers are averages of three.
- `/health` says which release runs, which model sets the place and which gives the reasons, so a frontend needs no fixed names.
- **Why the old sentence is gone:** release 1 ranked by the GNN "because it was clearly higher". Its trees had a setup fault, and on the fair test the tree is higher.
- **Checks at the start:** all 20 data files and both model files against `docs/service_r2_manifest.json`, and the tree scores 2,000 accounts of each day again and must give the saved scores. `scripts/build_service_r2.py` writes the files; before that, both models must give their saved scores of Sep 9 again, exactly.
- **Memory:** scores and places stay in memory. An account's columns and transfers are read from disk when asked for, because a day has about 900,000 active accounts.

## What it serves
The names in this table and in the notes under it are those of release 1.

| Route | Answer |
|---|---|
| `/health` | The model sha256s and the score-store checksum it serves, the days it serves, and the in-sample warning |
| `/alerts?day=&k=` | Every account-day that the GNN ranks at place K or better on that day, with the GNN's and tree v2's score and place. K runs from 1 to 1,000 |
| `/score?node_id=&day=` | One account-day: the GNN's and tree v2's score and place |
| `/explain?node_id=&day=&top=` | Tree v2's reasons (TreeSHAP contributions of its 40 inputs, the largest `top`, from 1 to 40, default 5). These add up exactly to its raw score: base value + contributions = score. Also totals of the account's transfers in the 3-day window D-2 to D: count, distinct partners, US dollar total and count per payment format, sent and received, plus self-transfers |
| `/ask?q=` | Added 2026-12-23. Investigator v2 answers a question of at most 300 characters (docs/investigator_v2.md). Keyword rules read the question and code writes the answer: no language model, no GPU. A refusal is a normal answer with `status: refused`. The question is not stored |
| `/metrics` | Added 2026-12-23. Since the start: number of answers per route and status, the slowest answer per route, and the last failure (route, kind of error, time). Never an account, a query or an error text |

- **Places.** Places follow the Day 5 rule. Tied scores share the best place, and a tie is never broken by node_id. So an alert list can hold more than K account-days when a tie sits at place K. `tied_at_boundary` says how many extra there are. Within a tie the list shows node_id order, but every tied account-day has the same place.
- **The models.** The GNN ranks, because it was clearly higher on PR-AUC on the test days. Tree v2 is the second opinion and supplies the reasons, because it was better on F1 at its frozen cut-off and is the steadier of the two (docs/model_card_v2.md). Tree v1's scores are in the store but are not served.
- **Accounts.** Accounts appear only as `node_id`, the project's own number. No real account id, bank id or single transfer is ever in an answer.
- **Labels.** No answer has a label-like key; the tests check every key against `score_store.LABEL_LIKE`.

## What it cannot do

- **Closed days.** It cannot serve any day outside Sep 3-8, for two independent reasons. First, the web layer accepts only one of the six day strings, written exactly as `YYYY-MM-DD`; anything else is refused with error 422 before the store is asked. Second, the store refuses any day outside Sep 3-8 (`score_store.sample_label`). The test and stress days (Sep 9-18) were never loaded into it: there is no score, feature or transfer for them in any file it reads.
- **Ground truth.** It cannot give ground truth. The source never touches the split, the truth tables or the raw database, and a test fails if it ever does.
- **Network.** It cannot listen beyond this computer. The only host accepted is `127.0.0.1`; `0.0.0.0`, other addresses and empty strings are refused, and `scripts/serve.py` has no host option. A test starts it live and checks the listening address.
- **Other names (added 2026-12-23).** A hostile web page can point its own name at `127.0.0.1` and let your browser ask the service (DNS rebinding). The service answers only requests addressed to `127.0.0.1` or `localhost`; any other name gets error 400. (`testserver`, the name used by the tests and the assistant inside the program, is also allowed.)
- **Start-up checks.** It cannot start on changed files. Before it answers anything, it checks:
  - the three model files against their frozen sha256;
  - the store manifest against the same sha256s;
  - the score file against its checksum;
  - the saved features of train and validation against docs/feature_manifest.json;
  - both edge files against docs/graph_manifest.json;
  - that no transfer is later than Sep 8.

  It also scores tree v2 again on the saved features and stops unless it gets exactly the saved scores. Any difference stops it.

Sep 3-6 answers carry `sample: in-sample` and the warning: the models were fitted on those days, so these scores are never a result. Sep 7-8 answers carry `sample: validation`.

## Measured on Day 21 (notebooks/22_service.ipynb, validation-use log row 32)

- **Start-up:** the checks took about 18 s on this laptop.
- **Closed days:** Sep 2, 9, 10, 11 and 18, and a loosely written Sep 7, were all refused (422), and so were K = 0 and K = 1,001.
- **Alerts:** 100 alerts on each validation day, the same list as ranking the saved scores directly; no tie at place 100. Tree v2's own top 100 holds 74 of the GNN's 100 on Sep 7 and 67 on Sep 8. These are scores only; no labels were read.
- **Ties:** the GNN gives only 12,066 different scores among the 225,074 account-days of Sep 7 (12,084 among 225,170 on Sep 8). The first shared place is place 4 on Sep 7 and place 10 on Sep 8. Every GNN score is exactly a 16-bit (float16) value: the frozen GNN scores in mixed precision (`src/mulewatch/gnn.py`, the autocast in the scoring function). Every reported GNN number was measured on these same scores with shared places, so nothing changes; it is recorded as a finding.
- **Reasons:**
  - Tree v2's reasons add up to its raw score for all 100 Sep 7 alerts; the largest gap is 2.0e-14, which is rounding.
  - The strongest reason is about ACH payments for every one of the 100: ACH share 53 times, the largest ACH amount 45 times, ACH payments sent 2 times.
  - This repeats the ACH reliance found on Days 10 and 15. The reasons say why the tree scored an account-day; they are not proof of laundering.

## What came after (this list was titled "Not yet" until 2026-12-24)

- **Docker and CI:** done, green in CI ([docker.md](docker.md)).
- **MLflow:** done for release 1's run logs only ([mlflow_onnx.md](mlflow_onnx.md)). ONNX failed its check and was removed.
- **Drift:** done ([drift.md](drift.md)).
- **Investigator:** done ([investigator_v2.md](investigator_v2.md)). It reads these routes and nothing else.

The test client prints a `StarletteDeprecationWarning` that suggests installing `httpx2`. Nothing was installed for it: the warning does not change any result, and any new package needs Zayyan's yes.
