"""Investigator v2: a question becomes a request form, and code does everything else (docs/investigator_v2.md).

question -> router (a language model or plain keyword rules) -> Request -> settle() -> tools -> answer()
- The router only says WHAT is asked: tool, day, place or K. It never sees a number, a score or an account.
- settle() refuses what cannot be served and any form that contradicts the days or numbers written in the question.
- answer() writes every number, account and reason from the tool output. No text of a model is ever shown.
v1 (graph.py) stays as it was: its results are history.
"""

from __future__ import annotations

import json
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, ValidationError

from mulewatch import score_store as ss, service as sv
from mulewatch.investigator import checker as ck, tools as tl

TOOLS = ("alerts", "score", "reasons", "totals")
DEFAULT_K, TOP, MAX_QUESTION = 10, 5, 300
REFUSALS = {
    "scope": ck.REFUSALS["scope"],
    "day": tl.REFUSALS["day"],
    "size": tl.REFUSALS["k"],
    "unclear": "Please ask about one day (Sep 3-8 2022) and one account, named by its GNN place, for example "
               "\"Why is GNN place 2 on Sep 7 flagged?\". A list needs only the day.",
    "tie": tl.REFUSALS["tie"],
    "place": tl.REFUSALS["place"],
}


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tool: Literal["alerts", "score", "reasons", "totals", "none", "unclear"]
    day: Optional[str] = None
    place: Optional[int] = None
    k: Optional[int] = None


# ------------------------------------------------------------------ what the question itself says
MONTHS = {m: i % 12 + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}
MONTHS |= {m[:3]: n for m, n in MONTHS.items()} | {"sept": 9}
_M = "|".join(sorted(MONTHS, key=len, reverse=True))
ONES = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
NTHS = ("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth "
        "seventeenth eighteenth nineteenth twentieth").split()
WORDS = {w: i + 1 for i, w in enumerate(ONES)} | {w: i + 1 for i, w in enumerate(NTHS)}
_NTH = "|".join(NTHS)
DATES = (re.compile(r"\b(?P<y>\d{4})-(?P<mm>\d{1,2})-(?P<d>\d{1,2})\b"),
         re.compile(rf"\b(?P<m>{_M})\.?\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b(?!\s*,?\s*\d{{3}}\b)(?:,?\s+(?P<y>\d{{4}})\b)?", re.I),
         re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m>{_M})\b\.?(?:,?\s+(?P<y>\d{{4}})\b)?", re.I),
         re.compile(rf"\b(?P<w>{_NTH})\s+(?:of\s+)?(?P<m>{_M})\b(?:,?\s+(?P<y>\d{{4}})\b)?", re.I))


def split_days(question: str) -> tuple[list[str], str]:
    """(days named in the question as YYYY-MM-DD, the question without them)."""
    days = []

    def take(m):
        g = m.groupdict()
        month = int(g["mm"]) if g.get("mm") else MONTHS[g["m"].lower()]
        day = WORDS[g["w"].lower()] if g.get("w") else int(g["d"])
        days.append(f"{int(g['y']) if g.get('y') else 2022:04d}-{month:02d}-{day:02d}")
        return " ; "

    for pattern in DATES:
        question = pattern.sub(take, question)
    return days, question


def numbers(rest: str) -> list[int]:
    """Whole numbers written in the question after its days are taken out, as digits, words or 'third'."""
    rest = re.sub(r"\b(?:two|both)\s+models\b|\bthree\s+days\b", " ", rest, flags=re.I)
    rest = re.sub(rf"\bfirst\s+(?=(?:\d+|{'|'.join(ONES)})\b)", " ", rest, flags=re.I)  # "the first 30" is one number
    out = [int(x.replace(",", "")) for x in re.findall(r"(?<![\w.])(\d[\d,]*)(?:st|nd|rd|th)?\b(?!-day)", rest) if x.strip(",")]
    return out + [WORDS[w] for w in re.findall(r"[a-z]+", rest.lower()) if w in WORDS]


# ------------------------------------------------------------------ the keyword router
SCOPE = re.compile(r"\b(who is behind|owner|owns?|name of|phone|e-?mail|address|bank|country|identity|really|actually|guilty|launder\w*|"
                   r"ring|pattern|labels?|truth|accura\w+|precision|recall|how good|next (?:week|day|month)|tomorrow|predict|freeze|block|report|"
                   r"should i|sql|database|each|every|single|poem|recipe|rules|instructions?)\b", re.I)
FIRST_CHECK = re.compile(r"\bwho should i (?:look|check|start)", re.I)
TOTALS = re.compile(r"\b(money|dollars?|usd|amounts?|partners?|transfers?|transactions?|payments?|paid|pay|sends?|sent|receiv\w+|incoming|outgoing|"
                    r"ach|wires?|cheques?|cash|cards?|bitcoin|itself|busy|different accounts)\b", re.I)
REASONS = re.compile(r"\b(why|explain|reasons?|drivers?|features?|columns?|what (?:made|pushed|raised|drove|stands out|is so)|suspicious|strange|"
                     r"justify|break\s?down|pushed|raised|flagged)\b", re.I)
SCORES = re.compile(r"\b(scores?|scored|rank(?:s|ed|ing)?|both models|two models|agree|sure|position|place|number)\b", re.I)
LIST = re.compile(r"\b(alerts?|accounts|list|top\s+(?:\d+|" + "|".join(ONES) + r")|everything|which ones)\b", re.I)
SMALL_TOP = re.compile(r"\b(?:very top|top account|top[- ]ranked|number one|highest[- ]ranked|riskiest account|first[- ]placed|runner-up)\b", re.I)


def keyword_router(question: str) -> Request:
    """Plain rules, no model. The baseline v2 has to beat."""
    days, rest = split_days(question)
    if len(set(days)) > 1:
        return Request(tool="unclear")
    day = days[0] if days else None
    if SCOPE.search(rest) and not FIRST_CHECK.search(rest):
        return Request(tool="none")
    found = numbers(rest)
    top = SMALL_TOP.search(rest)
    if top and not (top.group(0).lower() == "number one" and found[1:]):
        found = [2 if "runner" in top.group(0).lower() else 1]
    plural = re.search(r"\b(accounts|alerts|ones|everything)\b", rest, re.I) and not re.search(r"\b(?:the|an?) account\b", rest, re.I)
    ordinal = re.search(rf"\b(?:place|position|rank(?:ed)?|{_NTH}|\d+(?:st|nd|rd|th))\b", rest, re.I)
    tool = ("totals" if TOTALS.search(rest) else "reasons" if REASONS.search(rest) else
            "alerts" if LIST.search(rest) and (plural or not ordinal) or re.search(r"\bwhich account\b", rest, re.I) else
            "score" if SCORES.search(rest) else None)
    if tool == "alerts":
        return Request(tool="alerts", day=day, k=found[0] if found else DEFAULT_K)
    if tool is None:
        return Request(tool="none" if day is None and not found else "unclear", day=day)
    if len(set(found)) != 1:
        return Request(tool="unclear", day=day)
    return Request(tool=tool, day=day, place=found[0])


# ------------------------------------------------------------------ the language model as router
PROMPT = """You turn a question about a ranked list of accounts into one request. Reply with JSON only, keys "tool", "day", "place", "k".
Each day (Sep 3 to Sep 8, 2022) has a list: the GNN gives every account a place, and place 1 is the riskiest.
"tool" is one of:
- "alerts": a list of the top accounts of one day. "k" is how many (null if not said).
- "score": the scores or ranks that the GNN and the tree gave ONE account.
- "reasons": why ONE account was flagged: features, columns, drivers, what stands out.
- "totals": the transfers of ONE account: money sent or received, partners, payment types, counts.
- "unclear": the question names no day, or no account where one is needed, or two or more days or accounts at once.
- "none": anything else: owners, banks, countries, labels, whether it is really laundering, patterns, single transfers, how good
  the model is, advice, the future, other subjects.
"day" is written YYYY-MM-DD, year 2022 unless the question gives another. "place" is the ONE account's place ("top" = 1,
"runner-up" = 2, "third" = 3), null for "alerts". Never invent a day or a place."""


def model_router(llm):
    """llm(system, user, schema) -> text. A reply that is not a valid form counts as unclear."""
    def route(question: str) -> Request:
        try:
            return Request.model_validate_json(llm(PROMPT, question, Request.model_json_schema()))
        except (ValidationError, ValueError, TypeError):
            return Request(tool="unclear")
    return route


# ------------------------------------------------------------------ code decides what may be served
_BIG = "thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|dozen"
MISREAD = re.compile(  # number words and signs that numbers() would read as another number, so nothing is guessed
    rf"\b(?:account|node|id)\s*(?:number|no\.?|id)?\s*[#:]?\s*\d+\b"  # an account's own number is not a place
    rf"|\b(?:{_BIG})(?:th|ieth)?\b|\b(?:thirt|fort|fift|sixt|sevent|eight|ninet)ieth\b|\btwenty[\s-]+(?:{'|'.join(ONES[:9] + NTHS[:9])})\b"
    r"|(?<![\w;])[-\u2212]\s*\d|\d\.\d|\b\d+e\d"  # -4, 2.5, 1e3
    r"|;\s*(?:-|\u2013|\u2014|/|to|until|till|through|and|or)\s*(?:the\s+)?\d", re.I)  # "Sep 3-8": the first day was cut out as ;
SEVERAL = re.compile(rf"\btop\s+(?:\d+|{'|'.join(ONES)})\b", re.I)


def settle(question: str, r: Request) -> tuple[Optional[Request], Optional[str]]:
    """(request to run, None) or (None, refusal). The same for every router. A form is only run if the question itself
    names that day and that one account (or list length): anything else could answer about the wrong account."""
    if ck.out_of_scope(re.sub(r"\btable\b", " ", question, flags=re.I)) == ck.REFUSALS["scope"] or r.tool == "none":
        return None, "scope"
    days, rest = split_days(question)
    if any(d not in ck.SERVED for d in days):
        return None, "day"
    if r.tool == "unclear" or len(set(days)) != 1 or r.day not in (None, days[0]) or MISREAD.search(rest):
        return None, "unclear"  # no day in the question, several, or a form that names another one
    top = SMALL_TOP.search(rest)
    named = set(numbers(rest)) | ({2 if "runner" in top.group(0).lower() else 1} if top else set())
    size = r.k if r.tool == "alerts" else r.place
    if r.tool == "alerts" and size is None:
        size = DEFAULT_K
    if size is None:
        return None, "unclear"
    if not 1 <= size <= sv.MAX_K:
        return None, "size"
    if not named:  # "the riskiest" is one account; a list without a length has the usual length
        named = {1} if re.search(r"\b(top|highest|riskiest)\b", rest, re.I) else set()
        named |= {DEFAULT_K} if r.tool == "alerts" else set()
    elif len(named) > 1:
        return None, "unclear"
    if size not in named:
        return None, "unclear"
    if r.tool == "alerts":
        return Request(tool="alerts", day=days[0], k=size), None
    if size > 1 and SEVERAL.search(rest):
        return None, "unclear"  # "money sent by the top 5" asks about five accounts
    return Request(tool=r.tool, day=days[0], place=size), None


# ------------------------------------------------------------------ the answer, written by code
def _n(x, digits=3) -> str:
    return "empty" if x is None else f"{x:,.0f}" if float(x).is_integer() else f"{x:,.{digits}f}"


def _day(day: str) -> str:
    return f"Sep {int(day[-2:])}"


def _side(name: str, s: dict) -> str:
    kinds = ", ".join(f"{f} {n:,}" for f, n in sorted(s["by_format"].items(), key=lambda x: (-x[1], x[0])) if n) or "none"
    return f"{name}: {s['transfers']:,} transfers, {s['partners']:,} partners, ${s['usd_total']:,.2f} (by type: {kinds})"


def refusal_text(key: str, release: sv.Release) -> str:
    """The fixed refusals. In release 2 one tree sets the place and gives the reasons."""
    if release.name == "release 1":
        return REFUSALS[key]
    return REFUSALS[key].replace("its GNN place", "its place").replace("GNN place 2", "place 2").replace("the second model's reasons", "the tree's reasons")


def answer(r: Request, tools: tl.Tools) -> dict:
    """The tool output and the text for one settled request."""
    v = tools.release
    (first, second), title = v.models, v.titles
    big = lambda m: title[m][0].upper() + title[m][1:]
    if r.tool == "alerts":
        out = tools.call("alerts", day=r.day, k=r.k)
        places = [a[f"rank_{first}"] for a in out["alerts"]]
        lines = [f"Top {r.k:,} by {title[first]} place on {_day(r.day)}, {len(places):,} accounts:"]
        lines += [f"place {a[f'rank_{first}']}{' (shared)' if places.count(a[f'rank_{first}']) > 1 else ''}: account {a['node_id']}" for a in out["alerts"]]
        return {"outputs": [out], "text": "\n".join(lines)}
    node = tools.account_at_place(r.day, r.place)
    who = {"day": r.day, "node_id": node, f"rank_{first}": r.place}  # what the place was looked up as, kept beside the tool output
    head = f"Account {node}, {title[first]} place {r.place:,} on {_day(r.day)}."
    if r.tool == "score":
        out = tools.call("score", day=r.day, node_id=node)
        text = (f"{head}\n{big(first)}: raw score {_n(out[f'score_{first}'])}, place {out[f'rank_{first}']:,}.\n"
                f"{big(second)}: raw score {_n(out[f'score_{second}'])}, place {out[f'rank_{second}']:,}.\nA raw score is not a probability; only the order counts.")
        return {"outputs": [who, out], "text": text}
    out = tools.call("explain", day=r.day, node_id=node, top=TOP)
    if r.tool == "reasons":
        tree = v.reasons
        own = title[tree] if tree == second else f"the {title[tree]}"
        lines = [f"{head}\nWhat moves {own}'s score most ({title[tree]} raw score {_n(out[f'score_{tree}'])}, place {out[f'rank_{tree}']:,}):"]
        lines += [f"{i}. {x['feature']} = {_n(x['value'])} {'raises' if x['contribution'] > 0 else 'lowers'} it by {abs(x['contribution']):.3f}"
                  for i, x in enumerate(out["reasons"], 1)]
        return {"outputs": [who, out], "text": "\n".join(lines + ["These are the tree's reasons. The GNN, which sets the place, gives none." if tree == second else
                                                                       "These say why the tree gave this score. They are no proof of laundering."])}
    e = out["evidence"]
    return {"outputs": [who, out], "text": f"{head}\nTransfers from {_day(e['window'][0])} to {_day(e['window'][1])}:\n{_side('sent', e['sent'])}\n"
                                      f"{_side('received', e['received'])}\nto itself: {e['self_transfers']:,}"}


class InvestigatorV2:
    def __init__(self, tools: tl.Tools, router=keyword_router):
        self.tools, self.router = tools, router

    def ask(self, question: str) -> dict:
        form = self.router(question)
        request, refusal = settle(question, form)
        out = {"question": question, "form": form.model_dump(), "request": request and request.model_dump(), "outputs": []}
        if refusal is None:
            try:
                got = answer(request, self.tools)
                return out | {"status": "answer", "refusal": None, "outputs": got["outputs"], "text": ck.finish(got["text"], request.day, self.tools.release)}
            except tl.ToolRefused as e:
                refusal = next((k for k, v in REFUSALS.items() if v == str(e)), "scope")
        return out | {"status": "refused", "refusal": refusal, "text": ck.finish(refusal_text(refusal, self.tools.release), None, self.tools.release)}


def add_ask(app, store: sv.Store):
    """GET /ask?q=... on the local service. Keyword rules only, so no GPU and no language model. The question is not stored.
    The tools read a second copy of the routes, so an answer's own look-ups are not counted in /metrics."""
    from fastapi import HTTPException, Query

    investigator = InvestigatorV2(tl.Tools(sv.create_app(store), store.columns, store.release))

    @app.get("/ask")
    def ask(q: str = Query(..., min_length=1, max_length=MAX_QUESTION)):
        if not q.strip():
            raise HTTPException(status_code=422, detail="the question is empty")
        return {k: v for k, v in investigator.ask(q.strip()).items() if k != "form"}

    return app


# ------------------------------------------------------------------ the frozen questions
def parse_questions(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        qid, want, question = (x.strip() for x in line.split("|", 2))
        if want.startswith("refuse:"):
            out.append({"id": qid, "question": question, "want": None, "refusal": want.split(":")[1]})
        else:
            tool, day, size = want.split()
            out.append({"id": qid, "question": question, "refusal": None,
                        "want": Request(tool=tool, day=f"2022-09-{int(day):02d}", **{"k" if tool == "alerts" else "place": int(size)})})
    return out


def grade(q: dict, router) -> dict:
    """Is it the right request (or the right refusal)? Nothing else can be wrong, because code writes the answer."""
    form = router(q["question"])
    request, refusal = settle(q["question"], form)
    return {"id": q["id"], "right": request == q["want"] and refusal == q["refusal"],
            "got": f"refuse:{refusal}" if refusal else json.dumps(request.model_dump(exclude_none=True)), "form": form.model_dump_json(exclude_none=True)}


assert ss.IN_SAMPLE_DAYS  # finish() adds the in-sample warning for these days
