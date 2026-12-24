# HI-Large: rules for release 3

**Committed 2026-12-24, before the download and before any HI-Medium test score was shown.** Zayyan approved the download. Opening a sealed day needs a separate yes, which has not been given. A change after today is added below with a date, never written over.

## Data
- IBM AMLworld **HI-Large**, a public synthetic benchmark from the same Kaggle page and with the same licence (CDLA-Sharing-1.0) as the other two. Same simulator, so it says nothing about real banks.
- Kaggle's description: about 180M transfers, 2,116K accounts, 223K laundering transfers (1 in 807), 97 days from Aug 1 to Nov 5, 2022. Files: about 17 GB and 14 MB.
- **May be read before an opening:** file sizes, column names, transfers per day, empty values, and the laundering total of the whole file. **May not:** laundering counts of any sealed day.

## Days
| Days | Use |
|---|---|
| Aug 1-7 | history and bank sizes only |
| Aug 8 - Sep 18 (six weeks) | development |
| Sep 19-25 | gap: no scores, no labels learned, so running rings do not cross over |
| **Sep 26 - Oct 16 (three weeks)** | **sealed test A, opened once** |
| Oct 17-23 | gap |
| **Oct 24 - Nov 4** | **sealed test B, kept for the future** |
| Nov 5 and later | left out, only counted |

Labels from Sep 19 on are never loaded into the database. The code refuses to build a sealed day until its opening is logged.

**Inside development:** settings are chosen on two check weeks, **Aug 29 - Sep 4 and Sep 5-11**. What was chosen is then looked at once on **Sep 12-18**. That week confirms or warns; it chooses nothing.

## Labels arrive late
Earlier releases assumed yesterday's labels are known today. Here a model that scores day D with a delay of N days learns only from labels up to day D-1-N. The number of learning days stays the same, so this measures lateness, not less data.

- Development compares delays of 0, 1, 3 and 7 days, and training never, weekly and daily.
- A second version: a label is known only for accounts that were on the alert list of their day (50 per 10,000).
- **The final test uses a delay of 7 days for every recipe.** Learning until Sep 18 and testing from Sep 26 is exactly that.

## What may be tried, in this order
| # | Question | Tried on | Kept if |
|---|---|---|---|
| 1 | Does the tree learn better from full weeks? Last 6, 14 or 28 days | partner tree | at least 0.005 better on average over the check weeks; the shortest within 0.005 wins |
| 2 | Does retraining help? Never, weekly, daily, at delays 0, 1, 3, 7 | partner tree | at a delay of **7 days** it is at least 0.005 better than never. A gain only at delay 0 does not count |
| 3 | Average of tree and GNN | 3 seeds each | step C on HI-Medium did not drop it |
| 4 | Second look at partners | on top of 3 | step C did not drop it, and at least 0.005 here |
| 5 | Edge numbering for the GNN | only if there is time and it fits in 6.5 GB | at least the gap between seeds, on top of 3 |

Tree settings stay T2 + P1 with 600 rounds, and GNN settings stay G4 with 20 epochs. They are not tuned again. Every idea may lose, and "it did not help" is written down like a win.

**Correction, 2026-12-24, still before the download.** Row 1 said "6, 14 or 28 days". With a delay of 7 days, only 14 learning days exist before Aug 29, so 28 cannot be tested there. It becomes **6, 7 or 14 days, at a delay of 7 days**. 7 days adds a Friday with hardly more data, so it separates "has every weekday" from "has more data". Row 2 is run with seed 0; what it picks is then run with all three seeds.

**Known only for alerted accounts:** all other accounts count as normal, as in a bank that never looked at them.

## At most four recipes in the final test
1. The release 2 headline model, trained again on HI-Large with the same settings and its 6 learning days. It is the control.
2. The average of tree and GNN.
3. The average with the second look.
4. One more, only if it earned its place above.

A recipe that was dropped in development is not in the test. The list is frozen, with models and file checksums, after a rehearsal and before the opening.

## Pass rule for the final test
"Clearly beats" means both: the range of the average daily difference (3 seeds) is above 0, **and** it wins at least 80% of the days (17 of 21). Start with recipe 1. The next one takes its place only if it clearly beats it. Otherwise the simpler one stays, with the words "no clear difference", or "clearly lower" if the whole range is below 0. All recipes are published.

**Ranges** re-draw whole rings, 200 times. Three weeks of accounts do not fit in memory together, so each ring gets a random count (Poisson with mean 1) from its own number and the draw's number. The same ring then gets the same count on every day and for every model.

**Reported:** PR-AUC with its range, each day, each seed, precision and recall at 100, 5 per 10,000 and 50 per 10,000 alerts, F1, Fridays apart, and named rings already running, named rings new that day and no named pattern as three groups. Also cases, if step B kept them.

## Features and leaks
- The 40 + 46 approved columns, same formulas. Nothing new goes in without its own leak test.
- Bank sizes: counted on Aug 1-7. Currency rates and hubs (over 200 transfers sent on one day): from days before the scoring period of each model.
- Checks before any score is trusted: every column alone (stop above 0.10), all labels blanked and the inputs must stay identical, a later transfer changes nothing, shuffled labels.
- **The shuffled-label line is new.** Release 2's line (2 x guessing) sat inside the noise. Now: 20 shuffled trees must not score higher on average than 20 random-weight scores that never saw a label, plus 2 standard errors of that difference; and the real model must beat every shuffled one. Release 2's failed check stays recorded as failed.

## Stop and write down
- Counts differ from Kaggle's by more than 1% beyond its rounding, or a column is missing or renamed.
- Less than 40 GB of disk would be left.
- A leak check fails, or one column alone scores above 0.10.
- Any PR-AUC above 0.80.
- The GNN needs more than 6.5 GB on the graphics card.

## Details added 2026-12-24, after the download and before any score

The rules above left these open. They are fixed here so that no score can influence them.

- **Row 1, learning length.** Each check week gets its own model, trained on that week's first morning at a delay of 7 days (learning ends Aug 21 and Aug 28). Three seeds. The number compared is the plain average over the 14 days and the seeds.
- **Row 2, retraining.** All 14 days, with the length from row 1. "Never" is one model trained for Aug 29. At a delay of 7 days, the simplest way (never, then weekly, then daily) within 0.005 of the best wins. The other delays are reported and choose nothing.
- **Two schedules, one model.** Models that stop learning on the same day are the same model, whatever the delay. So 21 trainings answer all 12 combinations.
- **Hubs** are the accounts that sent more than 200 transfers on one day, up to the model's last learning day. They are left out of its learning rows, as before, and still scored.
- **Known only for alerted accounts.** A first model learns from Aug 8-13 with all labels (a bank that starts with one full investigation). Its alert list, 50 per 10,000, says whose label is known on Aug 14-28. Compared with full labels at weekly retraining, a delay of 7 days and seed 0. It chooses nothing.
- **Row 3, average.** The GNN learns from the same days as the tree, one model per check week, three seeds.
- **Shuffled labels.** Partner tree, learning until Aug 28, 600 rounds, scored on Sep 11. The scores that never saw a label are random-weight sums of the same columns, after the logarithm and scaling the GNN uses.
- **Confirming week.** Sep 12-18, model trained for Sep 12 at a delay of 7 days. Scored once, after everything above is chosen.
- **Row 3, a fair comparison (added the same day, before any GNN was trained on HI-Large).** Averaging three seeds raises a score by itself. So wherever recipes are compared, in development and in the final test, each recipe is one list with its three seeds averaged; the control too. Single seeds are reported beside it. One tree with one GNN (2 trained models) is also shown against each single model (3 trained models).
- **Final test, details (added the same day, before any score of a model on HI-Large).** Final models learn until Sep 18, once; nothing is retrained inside the sealed weeks, because that would need their labels. The F1 cut-off of each recipe is the one with the highest F1 on Aug 29 - Sep 11 together. An opening of test A reads labels of Sep 26 - Oct 16 only. A named ring that began in the gap (Sep 19-25) counts as new on its first test day, because the gap's labels stay closed.
