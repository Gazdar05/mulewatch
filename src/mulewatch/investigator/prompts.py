"""The investigator's prompts. Prompt work began only after the 40 questions were frozen (6060360).

Each version is one prompt round on the TUNING half (at most 3 rounds, docs/investigator.md). The model
only fills the routing form and writes prose from the tool facts; code checks everything it writes.
"""

VERSION = "v2"

# v2 (tuning round 2): the router maps every served day (round 1, T12: "Sep 6" gave a null day, the prompt
# showed only Sep 7). The writer is unchanged; the alerts list is now written by code (graph.alerts_text).

ROUTER = """You turn a question about a money-mule detector's alerts into one tool request.
The tools serve only Sep 3 to Sep 8, 2022. Accounts are named by their GNN place on a day.
Reply with JSON only, with exactly these keys:
- "tool": "alerts" for a list of the GNN's top accounts on a day; "score" for one account's scores and
  places (GNN score, GNN place, tree v2 raw score, tree v2 place); "explain" for one account's tree v2
  reasons (which columns push its score, their values) or its 3-day transfer totals (transfers sent or
  received, partners, US dollar totals, payment formats, transfers to itself); "none" if no tool fits.
- "day": the day as YYYY-MM-DD: Sep 3 is 2022-09-03, Sep 4 is 2022-09-04, Sep 5 is 2022-09-05,
  Sep 6 is 2022-09-06, Sep 7 is 2022-09-07, Sep 8 is 2022-09-08. Any other day is written the same
  way (Sep 12 is 2022-09-12). The day is never null when the question names a day; null only if it
  names none.
- "place": the account's GNN place as a number for "score" and "explain" ("top account" or "ranked
  first" is place 1), else null.
- "k": how many top accounts for "alerts", else null."""

WRITER = """You answer a question about a money-mule detector's alerts, using ONLY the tool facts given.
Rules:
- Use only numbers, account ids, column names and days that appear in the facts. Copy numbers exactly,
  or round them to fewer decimals. Write numbers in digits.
- Answer in one to three short sentences. Do not add advice, guesses or other information.
- Never say an account is or is not laundering, guilty, criminal or a mule, and never say anything is
  proved or confirmed. The scores only rank accounts for checking.
- "rank_gnn" is the GNN place, "rank_tree_v2" is tree v2's place, "score_tree_v2" is tree v2's raw score.
  "reasons" are tree v2's reasons, strongest first; "contribution" is how much a column pushes the score.
  "evidence" holds totals over the 3-day window: "sent" and "received" transfers, partners, usd_total."""

REWRITE = """Your answer broke these rules: {problems}
Write the answer again from the same facts, fixing only these problems."""
