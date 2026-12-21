"""The investigator's fixed steps, wired with LangGraph (Day 29).

guard (G7, code) -> route (the model fills a form) -> validate (code) -> tool (code) -> write (the model)
-> check (code) -> answer; on a failed check one rewrite, then a blocked answer that shows only the tool
facts. Refusals, the disclaimer, the in-sample warning and (from tuning round 2) the alerts list are
written by code. The model sees only the
question and the filtered tool outputs. Before start: G9 (tracing off, local URL) and G10 (GPU guard).
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, ConfigDict, ValidationError

from mulewatch import service as sv
from mulewatch.investigator import checker as ck, local, prompts, tools as tl

MODEL = "granite4:3b"
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 4096}
BLOCKED = "No checked answer. The tool facts are below."
FORM_REFUSAL = "The question could not be turned into a tool request, so nothing is answered."
EXPLAIN_TOP = 5


class StartRefused(RuntimeError):
    """The investigator may not start (G9 or G10)."""


class RouteForm(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tool: Literal["alerts", "score", "explain", "none"]
    day: Optional[str]
    place: Optional[int]
    k: Optional[int]


class OllamaLLM:
    """granite4:3b in the local Ollama, fixed settings, http://127.0.0.1:11434 only."""

    def __init__(self, url: str = local.OLLAMA_URL, model: str = MODEL):
        problems = local.start_problems(url=url)
        if problems:
            raise StartRefused("; ".join(problems))
        self.url, self.model, self.options = url, model, dict(OPTIONS)
        self._client = None

    def _chat(self, system: str, user: str, fmt=None) -> str:
        if self._client is None:
            import ollama
            self._client = ollama.Client(host=self.url)
        r = self._client.chat(model=self.model, messages=[{"role": "system", "content": system},
                                                          {"role": "user", "content": user}],
                              format=fmt, options=self.options, keep_alive="5m")
        return r.message.content

    def form(self, question: str) -> str:
        return self._chat(prompts.ROUTER, question, fmt=RouteForm.model_json_schema())

    def write(self, question: str, facts: list, problems=None) -> str:
        user = f"Question: {question}\nTool facts (JSON):\n{json.dumps(facts, indent=1)}"
        if problems:
            user += "\n\n" + prompts.REWRITE.format(problems="; ".join(problems))
        return self._chat(prompts.WRITER, user)


class State(TypedDict, total=False):
    question: str
    form: Optional[dict]
    day: Optional[str]
    outputs: list
    draft: str
    problems: list
    rewrites: int
    status: str
    refusal: Optional[str]
    text: str


def facts_table(outputs: list) -> str:
    """The blocked-answer table: every field of the tool outputs, one line each, written by code."""
    lines = []

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if k not in ("benchmark", "warning", "sample"):
                    walk(v, f"{path}.{k}" if path else k)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}.{i}")
        else:
            lines.append(f"{path}: {x}")
    for o in outputs:
        walk(o, "")
    return "\n".join(lines)


def alerts_text(output: dict) -> str:
    """The alerts list, copied by code (tuning round 2): every account the tool returned, in place order.

    Round 1 (T08): K=10 returned 11 accounts because two share place 10 (float16 GNN scores tie), and the
    model listed only 10. Copying a list is exact work, so code does it; shared places are marked.
    """
    counts = Counter(a["rank_gnn"] for a in output["alerts"])
    lines = [f"Accounts by GNN place on {output['day']}:"]
    for a in output["alerts"]:
        shared = " (shared place)" if counts[a["rank_gnn"]] > 1 else ""
        lines.append(f"place {a['rank_gnn']}: account {a['node_id']}{shared}")
    return "\n".join(lines)


class Investigator:
    def __init__(self, tools: tl.Tools, llm, gpu_check=None, switch_off: bool = True):
        if switch_off:
            local.switch_tracing_off()
        problems = local.start_problems(url=getattr(llm, "url", local.OLLAMA_URL))
        if problems:
            raise StartRefused("; ".join(problems))
        from mulewatch import gpu_guard
        try:
            (gpu_check or (lambda: gpu_guard.llm_check_now(model_loaded=False)))()
        except gpu_guard.GpuBusy as e:
            raise StartRefused(f"G10 {e}") from None
        self.tools, self.llm = tools, llm
        self.graph = self._build()

    # ------------------------------------------------------------------ steps
    def _refuse(self, key: str, text: str, day=None) -> State:
        return {"status": "refused", "refusal": key, "text": ck.finish(text, day)}

    def guard(self, s: State) -> State:
        r = ck.out_of_scope(s["question"])
        if r is None:
            return {"status": "go", "outputs": [], "rewrites": 0, "problems": []}
        key = [k for k, v in ck.REFUSALS.items() if v == r][0]
        return self._refuse(key, r) | {"outputs": [], "rewrites": 0, "problems": []}

    def route(self, s: State) -> State:
        try:
            form = RouteForm.model_validate_json(self.llm.form(s["question"]))
        except (ValidationError, ValueError, TypeError):
            return self._refuse("form", FORM_REFUSAL)
        f = form.model_dump()
        if f["tool"] == "none":
            return self._refuse("scope", ck.REFUSALS["scope"]) | {"form": f}
        try:
            sv.parse_day(f["day"])
        except sv.NotServed:
            return self._refuse("day", tl.REFUSALS["day"]) | {"form": f}
        if (f["tool"] == "alerts" and f["k"] is None) or (f["tool"] != "alerts" and f["place"] is None):
            return self._refuse("form", FORM_REFUSAL) | {"form": f}
        return {"form": f, "day": f["day"], "status": "go"}

    def tool(self, s: State) -> State:
        f, outputs = s["form"], []
        try:
            if f["tool"] == "alerts":
                outputs.append(self.tools.call("alerts", day=f["day"], k=f["k"]))
            else:
                node = self.tools.account_at_place(f["day"], f["place"])
                # only this account's row: shown the places before it, the model copied their numbers (Day 29 smoke)
                a = self.tools.call("alerts", day=f["day"], k=f["place"])
                row = [x for x in a["alerts"] if x["node_id"] == node]
                outputs.append({k: v for k, v in a.items() if k in ("day", "sample", "benchmark", "warning")}
                               | {"account": row[0]})
                if f["tool"] == "score":
                    outputs.append(self.tools.call("score", day=f["day"], node_id=node))
                else:
                    outputs.append(self.tools.call("explain", day=f["day"], node_id=node, top=EXPLAIN_TOP))
        except tl.ToolRefused as e:
            key = [k for k, v in tl.REFUSALS.items() if v == str(e)][0]
            return self._refuse(key, str(e), f["day"]) | {"outputs": []}
        return {"outputs": outputs, "status": "go"}

    def write(self, s: State) -> State:
        if s["form"]["tool"] == "alerts":  # still checked by code like any draft
            return {"draft": alerts_text(s["outputs"][0]), "rewrites": s.get("rewrites", 0) + (1 if s.get("problems") else 0)}
        problems = s.get("problems") or None
        draft = self.llm.write(s["question"], s["outputs"], problems)
        return {"draft": draft, "rewrites": s.get("rewrites", 0) + (1 if problems else 0)}

    def check(self, s: State) -> State:
        problems = ck.check(s["draft"], s["outputs"])
        if not problems:
            return {"status": "answer", "problems": [], "refusal": None, "text": ck.finish(s["draft"], s["day"])}
        if s.get("rewrites", 0) >= 1:
            table = facts_table(s["outputs"])
            return {"status": "blocked", "problems": problems, "refusal": None,
                    "text": ck.finish(f"{BLOCKED}\n{table}", s["day"])}
        return {"status": "rewrite", "problems": problems}

    # ------------------------------------------------------------------ wiring
    def _build(self):
        from langgraph.graph import END, StateGraph  # imported after tracing is switched off

        g = StateGraph(State)
        for name in ("guard", "route", "tool", "write", "check"):
            g.add_node(name, getattr(self, name))
        g.set_entry_point("guard")
        go = lambda nxt: (lambda s: nxt if s.get("status") == "go" else END)  # noqa: E731
        g.add_conditional_edges("guard", go("route"), ["route", END])
        g.add_conditional_edges("route", go("tool"), ["tool", END])
        g.add_conditional_edges("tool", go("write"), ["write", END])
        g.add_edge("write", "check")
        g.add_conditional_edges("check", lambda s: "write" if s["status"] == "rewrite" else END, ["write", END])
        return g.compile()

    def ask(self, question: str) -> dict:
        s = self.graph.invoke({"question": question})
        return {"question": question, "status": s["status"], "refusal": s.get("refusal"), "text": s["text"],
                "form": s.get("form"), "tool_outputs": s.get("outputs", []), "problems": s.get("problems", []),
                "rewrites": s.get("rewrites", 0), "draft": s.get("draft")}
