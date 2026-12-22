# HI-Medium: the recipe for the final test

**FROZEN 2026-12-22, approved by Zayyan, committed before the download.** Nothing here changes any more. If something turns out to be wrong, a dated note goes into `docs/DECISIONS.md` before the test days are opened, and the report names it.

## Data

- IBM AMLworld **HI-Medium**, a public synthetic benchmark. Kaggle describes the datasets as independent of each other. Same simulator as HI-Small, so this says nothing about real banks.
- Expected (Kaggle, read 2026-12-22): 32M transfers, 2,077K accounts, 35K laundering transfers, Sep 1-16, 3,031,783,420 bytes plus 2,279,574 bytes of patterns, licence CDLA-Sharing-1.0.
- Allowed before the opening: file sizes, column names, transfers per day, empty values, and the total number of laundering transfers in the whole file. **Not allowed:** laundering counts for single test days.

| Days | Use |
|---|---|
| Sep 1-2 (Thu-Fri) | history only |
| Sep 3-8 (Sat-Thu) | learning |
| Sep 9-11 (Fri-Sun) | set-up: training length and F1 cut-off |
| **Sep 12-16 (Mon-Fri)** | **test, opened once** |
| after Sep 16 | left out, only counted (Kaggle: all laundering) |

The models learn on Sep 3-8 and are **not** fitted again before the test. Rows, labels and columns mean the same as on HI-Small.

## Learned from Sep 1-8 only

- **Currency rates:** Sep 1-8. **Bank sizes:** Sep 1-2, as before.
- **Hubs:** accounts that sent more than 200 transfers to others on any one day of Sep 1-8. The list then stays fixed. Hubs are scored but not learned from. The limit of 200 is not changed; if other accounts lie between 40 and 200, that is reported.
- **Scaling and class weight:** the learning rows of Sep 3-8.

## Three recipes

| | Repaired tree | Partner tree | GNN |
|---|---|---|---|
| Setting | T2 | T2 + P1 | G4, last layer in 32-bit |
| Columns | 40 | 86 | 40 (it reads the transfers itself) |
| Settings tried on HI-Small | 6 | 6 | 6 |
| Training lengths to choose from | 150, 300, 600 rounds | 150, 300, 600 rounds | 10, 20, 40 epochs |
| Seeds | 0, 1, 2 | 0, 1, 2 | 0, 1, 2 |

- Exact settings are in `configs/release2.toml`:
  - **T2:** LightGBM, 15 leaves, at least 200 rows per leaf, learning rate 0.05, 80% of rows and 60% of columns per tree, square-root class weight, `boost_from_average` off.
  - **P1:** the 66 partner columns without the 20 "activity" ones, so 46.
  - **G4:** 2 GINE layers, width 64, mean, learning rate 0.0005, 25 neighbours per direction and step, batches of 2,048, square-root class weight.
- G4 was chosen by the committed rule, partly because of one odd day (Sep 5). G6 was second. It is **not** added, because the plan allows three recipes.
- **Training length:** highest mean daily PR-AUC on Sep 9-11, **averaged over the 3 seeds**, because one GNN seed is too noisy (up to 0.09 apart on HI-Small). Lengths within 0.005 count as equal, and then the shortest wins. All seeds of a recipe use the same length.
- **F1 cut-off:** best F1 on Sep 9-11 together, one per recipe and seed.
- Nothing else is chosen on Sep 9-11, and recipes are not dropped because of them.

## What is reported

For each recipe, each of the five days and each seed:

1. **Main:** PR-AUC, and precision and recall at 100 alerts, 5 per 10,000 and 50 per 10,000 active accounts.
2. **Second:** F1. Its cut-off comes from a Friday to Sunday and is used on Monday to Friday, so it may fit badly.
3. Also: without hubs, listed and unlisted cases, and rings already under way against new rings.

**Ranges:** 200 re-draws of whole rings. A ring active on several days counts as one. Code: `compare.daily_difference`.

## Headline rule

"Clearly beats" means both: the range of the average daily difference (3 seeds averaged) is above 0, **and** it wins on at least 4 of 5 days.

1. The partner tree is the tree candidate if it clearly beats the repaired tree. If not, the simpler repaired tree is.
2. The GNN is the headline only if it clearly beats the partner tree, and also the tree candidate if that is the repaired tree.
3. Otherwise the tree candidate is the headline. The wording is **"no clear difference"**, unless the whole range is below 0. Then it is "the tree is clearly higher".

All three recipes are published, whatever comes out.

## If memory runs out

**Allowed**, because the model stays the same:
- one day at a time, temporary files on disk, smaller SQL steps, fewer threads or programs at once
- training one seed at a time, and pausing between epochs and continuing from a saved state

**Condition:** on the HI-Small development days the change must give the same scores (trees: identical; GNN: identical batches).

**Not allowed:** fewer rows, days, seeds or columns, or another batch size, neighbour limit, width, depth or number format. If the GNN still does not fit in 6.5 GB, I stop and ask.

**Time (my estimate):** if HI-Medium has about 4 times as many active accounts a day, one GNN seed of 40 epochs takes about 1.5 hours. With 3 seeds and 3 shuffled runs that is most of a night.

## Order of work

1. This recipe is frozen in a commit.
2. Zayyan says yes to the download. Then size, licence, columns and counts are checked.
3. The loading code is tested on HI-Small first: it must give the same columns there.
4. Learning, set-up days and leak tests. Shuffled labels on Sep 11: 20 tree runs and 3 GNN runs.
5. Models, cut-offs and file checksums are committed.
6. Zayyan gives a **separate yes** for the opening. One line goes into `docs/hi_medium_opening_log.md`. The HI-Small log keeps its 2 lines.
7. One scoring run for all recipes together. If it crashes before any score is shown, the same code may be run again, and that is logged too.

## Stop and ask

- Counts differ from the description by more than 1% beyond Kaggle's own rounding ("35K" can be 34,500 to 35,499), or a column is missing or renamed.
- A leak test fails, or one column alone scores above 0.10 on Sep 3-11.
- The GNN does not fit, or the hub rule finds none or more than 1 in 1,000 accounts.
- Any PR-AUC above 0.80.
