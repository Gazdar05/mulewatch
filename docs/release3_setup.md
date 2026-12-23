# Release 3, steps A to C: what the set-up days say

Measured 2026-12-24 on HI-Medium Sep 9-11 with the frozen release 2 models (`scripts/release3_setup.py`). **These days already chose settings, so nothing here is a result.** Sep 12-16 were not used. The definitions and drop rules were written before measuring: [ceiling](ceiling_definition.md), [cases](cases_definition.md), [average and second look](blend_definition.md). Evaluated on a public synthetic benchmark.

| Step | Question | Verdict by the written rule |
|---|---|---|
| A | Do missed accounts with no named pattern look normal? | **"a usable difference"**, but see below: hardly usable in practice |
| B | Alerts grouped as cases | **kept for the partner tree**; the GNN and the average fail the size rule on Friday |
| C1 | Average of tree and GNN | **kept**: clearly beats the better single model |
| C2 | Second look on top of the average | **dropped**: more false alerts next to big accounts on 2 of 3 days |

## A. The ceiling
If every account in a *named* ring were ranked perfectly, PR-AUC would be 0.633, 0.729 and 0.735 on the three days (now 0.466, 0.671 and 0.676). About 85% of what is missed has no named pattern.

| Can a small model tell them from look-alike normal accounts? ROC-AUC, 0.5 is a coin flip | Sep 9 | Sep 10 | Sep 11 |
|---|---|---|---|
| Missed, no named pattern | 0.838 (0.828-0.849) | 0.798 (0.787-0.807) | 0.793 (0.782-0.807) |
| Control: named pattern | 0.990 | 0.995 | 0.995 |
| Control: labels shuffled, average of 20 | 0.502 | 0.494 | 0.494 |

- **I expected a coin flip and was wrong.** They do differ from look-alikes, mostly in the size of ACH payments, their own and their partners', and in the share of new partners.
- **It still does not help an investigator.** Given its own list of 50 per 10,000 accounts, the special model finds 8%, 9% and 7% of the missed accounts, and 3% to 9% of its alerts are right. The difference is real but far too small when 500 to 1,100 normal accounts stand next to each missed one.
- The look-alikes match on payment type, on amount within half a power of ten and on the number of transfers, so part of the difference may be finer amounts that the matching lets through.
- The first run had one shuffled control, and it came out at 0.46 to 0.48. Twenty shuffles (added afterwards) average 0.50 and spread from 0.43 to 0.56, so the first one was luck. Both files are kept.
- **Decision:** no special model for this group.

## B. Cases
At 50 alerts per 10,000 accounts, partner tree, average of 3 seeds:

| | Fri Sep 9 | Sat Sep 10 | Sun Sep 11 |
|---|---|---|---|
| Alerts | 6,968 | 2,957 | 2,949 |
| Cases | 4,847 | 1,467 | 1,476 |
| Largest case, accounts | 28 | 30 | 30 |
| Right, alerts in a group | 52% | 80% | 79% |
| Right, lone alerts | 4% | 14% | 12% |
| Work saved by leaving lone alerts out | 51% | 19% | 20% |
| Right alerts kept when lone ones are left out | 94% | 96% | 96% |
| ... when as many lowest scores are left out instead | 85% | 95% | 95% |

- **Kept for the partner tree.** The largest case in any run has 31 accounts, and leaving out lone alerts beats leaving out the lowest scores on all 3 days.
- **Not kept for the GNN and the average.** On Friday their largest cases reach 276 and 181 accounts, past the limit of about 100. Their lone alerts are also no better a choice than their lowest scores at the weekend.
- 96% to 97% of the active named rings have at least one member on the partner tree's list.

## C. The average and the second look
PR-AUC, seeds averaged into one score:

| | Sep 9 | Sep 10 | Sep 11 | average |
|---|---|---|---|---|
| Partner tree | 0.466 | 0.671 | 0.676 | 0.604 |
| GNN | 0.488 | 0.691 | 0.704 | 0.628 |
| **Average of both** | 0.534 | 0.698 | 0.708 | 0.646 |
| Partner tree + second look | 0.533 | 0.685 | 0.688 | 0.635 |
| Average + second look | 0.554 | 0.698 | 0.707 | 0.653 |

- **Average minus GNN: +0.018 (+0.016 to +0.021)**, 3 of 3 days. Kept. Most of it comes from Friday (+0.045); at the weekend it is +0.007 and +0.003.
- With one tree and one GNN instead of three of each, the lead over the three-seed GNN is +0.011 and one of three days is lost. So part of the gain is simply "more models".
- **Second look on the average: +0.007 (+0.005 to +0.009)**, all of it on Friday. False alerts next to the biggest accounts: 2,706 against 2,737, then 149 against 144, then 173 against 149. More on 2 of 3 days, so by the rule it is **dropped** and does not enter the HI-Large candidates.
- The second look on the *partner tree alone* looks better: +0.031 (+0.029 to +0.033), 3 of 3 days, and fewer false alerts next to big accounts each day. No graphics card needed. It is not in the committed HI-Large list, so it is not added now. It is noted in [RELEASE_3_IDEAS.md](RELEASE_3_IDEAS.md).
