"""The investigator's tools (Day 27): the four Day 21 service routes, called in-process, nothing else.

- No database and no SQL: the routes are called through FastAPI's TestClient on the app object, so no
  socket is opened and no query text exists (G5).
- Day lock: the day is checked here first with the service's own strict rule, before any route is
  called; the routes and the score store check again (G4).
- No label-like key may appear anywhere in a route's answer; if one does, the answer is rejected (G3).
- Field filter: each answer is rebuilt from the fields the routes promise. Unknown fields are dropped,
  and text is kept only where it is one of a few fixed values (a served day, a tree column, a payment
  format, the benchmark and in-sample texts). So no free text from a tool can reach the model (G8).
- Refusals are fixed texts written here, never by the model.
"""

from __future__ import annotations

import math
import re

from mulewatch import graph, score_store as ss, service as sv

TOOLS = ("health", "alerts", "score", "explain")
PARAMS = {"health": set(), "alerts": {"day", "k"}, "score": {"day", "node_id"}, "explain": {"day", "node_id", "top"}}
REFUSALS = {
    "day": "That day is not served: the investigator answers for Sep 3-8 2022 only.",
    "k": "The alert budget or place must be between 1 and 1,000.",
    "top": "The number of reasons must be between one and forty.",
    "missing": "There is no such account-day in the saved scores.",
    "tie": "Several accounts share that place, so it does not name one account.",
    "place": "No account holds that place: the places before it are shared.",
    "tool": "That is not a tool the investigator has.",
    "params": "That request has a part the tool does not take.",
    "fault": "A tool returned something it should not, so nothing from it is shown.",
}
DATE = re.compile(r"2022-09-0[1-8]")  # evidence windows start up to 2 days before Sep 3


class ToolRefused(Exception):
    """A request the tools will not answer; str() is one of REFUSALS."""


class _Fault(ValueError):
    pass


def _int(x, lo=None, hi=None) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and (lo is None or x >= lo) and (hi is None or x <= hi)


def _num(x, empty_ok=False):
    if x is None and empty_ok:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise _Fault(f"not a number: {x!r}")
    return x


def _count(x):
    if not _int(x, 0):
        raise _Fault(f"not a count: {x!r}")
    return x


def _labels(obj) -> list[str]:
    if isinstance(obj, dict):
        return [k for k in obj if ss.LABEL_LIKE.search(str(k))] + [x for v in obj.values() for x in _labels(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _labels(v)]
    return []


class Tools:
    def __init__(self, app, columns, release: sv.Release = sv.RELEASE_1):
        from fastapi.testclient import TestClient  # in-process: no socket, no URL

        self.client = TestClient(app)
        self.columns, self.release = tuple(columns), release

    def _get(self, path: str, params: dict) -> tuple[int, dict]:
        r = self.client.get(path, params=params)
        return r.status_code, r.json()

    # ------------------------------------------------------------------ the one entry point
    def call(self, name: str, **params) -> dict:
        if name not in TOOLS:
            raise ToolRefused(REFUSALS["tool"])
        if set(params) - PARAMS[name] or (PARAMS[name] - {"top"}) - set(params):
            raise ToolRefused(REFUSALS["params"])
        if "day" in params:
            try:
                sv.parse_day(params["day"])
            except sv.NotServed:
                raise ToolRefused(REFUSALS["day"]) from None
        if "k" in params and not _int(params["k"], 1, sv.MAX_K):
            raise ToolRefused(REFUSALS["k"])
        if "top" in params and not _int(params["top"], 1, sv.MAX_TOP):
            raise ToolRefused(REFUSALS["top"])
        if "node_id" in params and not _int(params["node_id"], 0):
            raise ToolRefused(REFUSALS["missing"])
        status, body = self._get("/" + name, params)
        if status == 404:
            raise ToolRefused(REFUSALS["missing"])
        if status == 422:
            raise ToolRefused(REFUSALS["day"])
        if status != 200 or not isinstance(body, dict) or _labels(body):
            raise ToolRefused(REFUSALS["fault"])
        try:
            return getattr(self, "_clean_" + name)(body, params)
        except (_Fault, KeyError, TypeError, IndexError):
            raise ToolRefused(REFUSALS["fault"]) from None

    def account_at_place(self, day: str, place: int) -> int:
        """The one account at place `place` on `day`, found through the alerts route."""
        if not _int(place, 1, sv.MAX_K):
            raise ToolRefused(REFUSALS["k"])
        at = [a["node_id"] for a in self.call("alerts", day=day, k=place)["alerts"] if a[f"rank_{self.release.ranks}"] == place]
        if len(at) > 1:
            raise ToolRefused(REFUSALS["tie"])
        if not at:
            raise ToolRefused(REFUSALS["place"])
        return at[0]

    # ------------------------------------------------------------------ field filter
    def _stamp(self, body: dict, day: str) -> dict:
        if body["day"] != day or body["sample"] != self.release.sample(day) or body["benchmark"] != self.release.benchmark:
            raise _Fault("stamp")
        out = {"day": day, "sample": body["sample"], "benchmark": self.release.benchmark}
        if body["sample"] == "in-sample":
            if body.get("warning") != self.release.warning:
                raise _Fault("warning")
            out["warning"] = self.release.warning
        elif "warning" in body:
            raise _Fault("warning on a validation day")
        return out

    def _item(self, x: dict) -> dict:
        out = {"node_id": _count(x["node_id"])}
        for m in self.release.models:
            out |= {f"score_{m}": _num(x[f"score_{m}"]), f"rank_{m}": _count(x[f"rank_{m}"])}
        return out

    def _clean_health(self, body, params):
        if body["status"] != "ok" or list(body["days"]) != list(sv.SERVED_DAYS):
            raise _Fault("health")
        return {"status": "ok", "days": list(sv.SERVED_DAYS), "in_sample_days": list(self.release.in_sample),
                "benchmark": self.release.benchmark, "warning": self.release.warning}

    def _clean_alerts(self, body, params):
        if body["k"] != params["k"]:
            raise _Fault("k")
        alerts = [self._item(a) for a in body["alerts"]]
        return self._stamp(body, params["day"]) | {"k": params["k"], "returned": _count(body["returned"]),
                                                    "tied_at_boundary": _count(body["tied_at_boundary"]), "alerts": alerts}

    def _clean_score(self, body, params):
        item = self._item(body)
        if item["node_id"] != params["node_id"]:
            raise _Fault("node")
        return self._stamp(body, params["day"]) | item

    def _clean_explain(self, body, params):
        if body["node_id"] != params["node_id"]:
            raise _Fault("node")
        reasons = []
        for r in body["reasons"]:
            if r["feature"] not in self.columns:
                raise _Fault("column")
            reasons.append({"feature": r["feature"], "value": _num(r["value"], empty_ok=True),
                            "contribution": _num(r["contribution"])})
        ev = body["evidence"]
        window = list(ev["window"])
        if len(window) != 2 or not all(isinstance(d, str) and DATE.fullmatch(d) for d in window) or window[1] != params["day"]:
            raise _Fault("window")
        sides = {}
        for side in ("sent", "received"):
            s = ev[side]
            fmts = {}
            for f, n in s["by_format"].items():
                if f not in graph.FORMATS:
                    raise _Fault("format")
                fmts[f] = _count(n)
            sides[side] = {"transfers": _count(s["transfers"]), "partners": _count(s["partners"]),
                           "usd_total": _num(s["usd_total"]), "by_format": fmts}
        return self._stamp(body, params["day"]) | {
            "node_id": params["node_id"], f"score_{self.release.reasons}": _num(body[f"score_{self.release.reasons}"]),
            f"rank_{self.release.reasons}": _count(body[f"rank_{self.release.reasons}"]), "base_value": _num(body["base_value"]),
            "contributions_total": _num(body["contributions_total"]), "reasons": reasons,
            "evidence": {"window": window, **sides, "self_transfers": _count(ev["self_transfers"])}}
