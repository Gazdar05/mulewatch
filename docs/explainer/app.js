// MuleWatch explainer: page code. It holds no result numbers of its own.
// Real numbers come from window.MW_DATA (data.js, each with a source); made-up ones from window.MW_TOY (toy.js).
(function () {
  "use strict";
  const D = window.MW_DATA, T = window.MW_TOY;
  const NS = (() => { const d = document.createElement("div"); d.innerHTML = "<svg></svg>"; return d.firstChild.namespaceURI; })();
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));

  // ---------------- facts and formatting ----------------
  function fact(k) {
    const f = D.facts[k];
    if (!f) throw new Error("missing fact " + k);
    return f;
  }
  const comma = v => Math.round(v).toLocaleString("en-US");
  const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  function fmt(v, code) {
    if (v === null || v === undefined) return "n/a";
    const m = /^(pct|dec|x)(\d)$/.exec(code || "");
    if (m) {
      const n = +m[2];
      if (m[1] === "pct") return (v * 100).toFixed(n) + "%";
      if (m[1] === "dec") return v.toFixed(n);
      return v.toFixed(n) + "×";
    }
    if (code === "int") return comma(v);
    if (code === "mib") return comma(v) + " MiB";
    if (code === "date") { const p = String(v).split("-"); return MONTH[+p[1] - 1] + " " + (+p[2]); }
    if (code === "yesno") return v ? "yes" : "no";
    if (typeof v === "number") return Number.isInteger(v) ? comma(v) : v.toPrecision(4);
    return String(v);
  }
  const fileOf = src => (src.match(/docs\/[\w./-]+\.(?:csv|json|md)/g) || []).join(", ");

  function fillFacts() {
    $$("[data-f]").forEach(el => {
      const f = fact(el.dataset.f);
      el.textContent = fmt(f.v, el.dataset.fmt);
      el.classList.add("fact");
      el.tabIndex = 0;
      el.title = "Source: " + f.src;
      el.addEventListener("click", () => showSource(f.src));
      el.addEventListener("keydown", e => { if (e.key === "Enter") showSource(f.src); });
    });
    // each result box lists the files its numbers came from
    $$(".result").forEach(box => {
      const files = new Set();
      $$("[data-f]", box).forEach(el => fileOf(fact(el.dataset.f).src).split(", ").forEach(x => x && files.add(x)));
      $$("[data-table]", box).forEach(el => files.add(D.tables[el.dataset.table].src.split(" ")[0]));
      if (box.dataset.extraSrc) box.dataset.extraSrc.split(" ").forEach(x => files.add(x));
      if (files.size) {
        const p = document.createElement("p");
        p.className = "srcline";
        p.textContent = "Sources: " + Array.from(files).sort().join(" · ") + " (hover or tap any number for its exact row)";
        box.appendChild(p);
      }
    });
  }
  function showSource(src) {
    const bar = $("#sourcebar");
    bar.textContent = "Source: " + src;
    bar.classList.add("show");
    clearTimeout(showSource.t);
    showSource.t = setTimeout(() => bar.classList.remove("show"), 6e3);
  }

  // ---------------- tiny SVG and tooltip helpers ----------------
  function svg(parent, w, h, label) {
    const s = document.createElementNS(NS, "svg");
    s.setAttribute("viewBox", `0 0 ${w} ${h}`);
    s.setAttribute("role", "img");
    if (label) s.setAttribute("aria-label", label);
    parent.appendChild(s);
    return s;
  }
  function el(parent, tag, attrs, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    parent.appendChild(e);
    return e;
  }
  function h(parent, tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  const tip = h(null, "div", "tip");
  document.body.appendChild(tip);
  function showTip(evt, lines) {
    tip.innerHTML = "";
    lines.forEach((l, i) => h(tip, "div", i ? "" : "tip-h", l));
    tip.style.display = "block";
    const x = Math.min(evt.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = x + "px";
    tip.style.top = (evt.clientY + 14) + "px";
  }
  const hideTip = () => { tip.style.display = "none"; };

  // Horizontal bars. rows: {label, value, lo, hi, cls, tip:[...]}. refs: [{value, label}]
  function hbars(box, rows, o) {
    o = Object.assign({ w: 640, bar: 22, gap: 10, left: 210, right: 90, max: null, fmt: "dec3" }, o || {});
    box.innerHTML = "";
    const top = o.refs ? 26 : 8;
    const H = top + rows.length * (o.bar + o.gap) + 24;
    const s = svg(box, o.w, H, o.label);
    const max = o.max || Math.max(...rows.map(r => Math.max(r.value, r.hi || 0)), ...(o.refs || []).map(r => r.value)) * 1.05;
    const X = v => o.left + (o.w - o.left - o.right) * v / max;
    el(s, "line", { x1: X(0), x2: X(0), y1: top - 4, y2: H - 20, class: "axis" });
    (o.refs || []).forEach((r, i) => {
      el(s, "line", { x1: X(r.value), x2: X(r.value), y1: top - 6, y2: H - 20, class: "ref" + (r.cls ? " " + r.cls : "") });
      el(s, "text", { x: X(r.value) + (r.anchor === "end" ? -4 : r.anchor === "start" ? 4 : 0), y: 12 + (i % 2) * 11, class: "reflabel", "text-anchor": r.anchor || "middle" }, r.label);
    });
    rows.forEach((r, i) => {
      const y = top + i * (o.bar + o.gap);
      el(s, "text", { x: o.left - 8, y: y + o.bar / 2 + 4, class: "lab", "text-anchor": "end" }, r.label);
      const w = Math.max(X(r.value) - X(0), 1.5);
      const rect = el(s, "rect", { x: X(0), y, width: w, height: o.bar, rx: 4, class: "bar " + (r.cls || "s1") });
      if (r.lo !== undefined && r.lo !== null) {
        el(s, "line", { x1: X(r.lo), x2: X(r.hi), y1: y + o.bar / 2, y2: y + o.bar / 2, class: "whisk" });
        el(s, "line", { x1: X(r.lo), x2: X(r.lo), y1: y + 5, y2: y + o.bar - 5, class: "whisk" });
        el(s, "line", { x1: X(r.hi), x2: X(r.hi), y1: y + 5, y2: y + o.bar - 5, class: "whisk" });
      }
      const vx = Math.max(X(r.value), r.hi ? X(r.hi) : 0) + 6;
      el(s, "text", { x: vx, y: y + o.bar / 2 + 4, class: "val" }, r.text || fmt(r.value, o.fmt));
      const hit = el(s, "rect", { x: 0, y: y - o.gap / 2, width: o.w, height: o.bar + o.gap, class: "hit" });
      hit.addEventListener("mousemove", e => showTip(e, r.tip || [r.label, fmt(r.value, o.fmt)]));
      hit.addEventListener("mouseleave", hideTip);
      rect.dataset.i = i;
    });
    return s;
  }

  // A data table for screen readers and for anyone who prefers rows (the "table view").
  function tableView(box, headers, rows, caption) {
    const d = h(box, "details", "tableview");
    h(d, "summary", "", "Show as a table");
    const t = h(d, "table");
    if (caption) h(t, "caption", "", caption);
    const tr = h(h(t, "thead"), "tr");
    headers.forEach(x => h(tr, "th", "", x));
    const tb = h(t, "tbody");
    rows.forEach(r => { const row = h(tb, "tr"); r.forEach(c => h(row, "td", "", c)); });
  }

  function segmented(box, options, onPick, start) {
    const g = h(box, "div", "seg");
    g.setAttribute("role", "group");
    options.forEach(([val, label]) => {
      const b = h(g, "button", "", label);
      b.type = "button";
      b.dataset.v = val;
      b.addEventListener("click", () => { $$("button", g).forEach(x => x.setAttribute("aria-pressed", x === b)); onPick(val); });
      b.setAttribute("aria-pressed", val === start);
    });
    return g;
  }

  const rowsOf = name => D.tables[name].rows;

  // ---------------- section 1: the data ----------------
  function demoParts() {
    const box = $("#demo-parts");
    const chart = h(box, "div");
    const parts = [["train", "Train"], ["validation", "Validation"], ["test", "Test (locked)"], ["stress", "Stress (locked)"]];
    const draw = m => {
      const rows = parts.map(([p, name], i) => {
        const keys = ["transfers", "active_account_days", "positive_account_days"];
        const v = fact(`split.${p}.${m}`).v;
        return {
          label: `${name}: ${fmt(fact(`split.${p}.first_day`).v, "date")} to ${fmt(fact(`split.${p}.last_day`).v, "date")}`,
          value: v, text: comma(v), cls: i < 2 ? "s1" : "s0",
          tip: [name].concat(keys.map(k => `${k.replace(/_/g, " ")}: ${comma(fact(`split.${p}.${k}`).v)}`),
            ["source: docs/split_manifest.json parts." + p])
        };
      });
      hbars(chart, rows, { fmt: "int", label: "Counts per part of the split" });
    };
    segmented(box, [["transfers", "Transfers"], ["active_account_days", "Active account-days"],
      ["positive_account_days", "Positive account-days"]], draw, "transfers");
    box.appendChild(chart);
    draw("transfers");
    tableView(box, ["part", "transfers", "active account-days", "positive account-days"],
      parts.map(([p, n]) => [n, comma(fact(`split.${p}.transfers`).v), comma(fact(`split.${p}.active_account_days`).v),
        comma(fact(`split.${p}.positive_account_days`).v)]), "Source: docs/split_manifest.json");
  }

  // ---------------- section 2: rare positives ----------------
  function demoRare() {
    const box = $("#demo-rare");
    const n = fact("val.one_in").v;
    const s = svg(box, 640, 210, "One dot is an account-day; one in this many is a mule");
    const cols = 23;
    for (let i = 0; i < n; i++) {
      const x = 14 + (i % cols) * 27, y = 14 + Math.floor(i / cols) * 16;
      el(s, "circle", { cx: x, cy: y, r: 5, class: i === Math.floor(n / 2) ? "dot pos" : "dot" });
    }
    const out = h(box, "div", "readout");
    const row = h(box, "div", "btnrow");
    const b1 = h(row, "button", "", "Model A: always say “not a mule”");
    const b2 = h(row, "button", "", "Model B: flag the red dot only");
    b1.type = b2.type = "button";
    b1.onclick = () => {
      out.innerHTML = "";
      h(out, "div", "", `Accuracy: ${fmt(fact("val.accuracy_say_no").v, "pct2")} (looks excellent)`);
      h(out, "div", "", "Mules found: none. Every real mule is missed.");
      h(out, "div", "muted", "Accuracy rewards saying “no” to everyone, because almost everyone is a “no”.");
    };
    b2.onclick = () => {
      out.innerHTML = "";
      h(out, "div", "", `Accuracy: also close to ${fmt(fact("val.accuracy_say_no").v, "pct2")} (barely higher)`);
      h(out, "div", "", "Mules found: all of them, with no false alarm.");
      h(out, "div", "muted", "Two very different models, almost the same accuracy. That is why this project never reports accuracy.");
    };
  }

  // ---------------- section 3: labels on Account M (toy) ----------------
  function demoLabels() {
    const box = $("#demo-labels");
    const row = h(box, "div", "btnrow");
    const out = h(box, "div", "readout");
    for (let d = 1; d <= 5; d++) {
      const b = h(row, "button", "", "Day " + d);
      b.type = "button";
      b.onclick = () => {
        $$("button", row).forEach(x => x.setAttribute("aria-pressed", x === b));
        const tr = T.m_transfers.filter(t => t.day === d);
        const bad = tr.some(t => t.bad);
        out.innerHTML = "";
        h(out, "div", bad ? "lab-pos" : "lab-neg", `Account M, day ${d}: label = ${bad ? "1 (mule today)" : "0"}`);
        const ul = h(out, "ul");
        if (!tr.length) h(ul, "li", "", "No transfers: M is not active, so there is no row for this day at all.");
        tr.forEach(t => h(ul, "li", t.bad ? "bad" : "", `${t.from} → ${t.to}, $${t.usd} by ${t.fmt}${t.bad ? " (flagged as laundering)" : ""}`));
        h(out, "div", "muted", bad ? "One flagged transfer, sent or received, makes the whole account-day positive."
          : "No flagged transfer today, so the label is 0, even though M was a mule on another day.");
      };
    }
    row.firstChild.click();
  }

  // ---------------- section 4: date split vs shuffle (toy) ----------------
  function demoSplit() {
    const box = $("#demo-split");
    const s = svg(box, 640, 150, "Twenty made-up rows placed by day; colour shows learn or check");
    const out = h(box, "div", "readout");
    const rows = T.split_rows;
    const X = d => 30 + (d - 1) * 62;
    for (let d = 1; d <= 10; d++) el(s, "text", { x: X(d) + 10, y: 140, class: "lab", "text-anchor": "middle" }, "day " + d);
    const marks = rows.map((r, i) => {
      const y = 30 + (i % 2) * 40;
      const c = el(s, "rect", { x: X(r.day), y, width: 22, height: 22, rx: 4, class: "cell" });
      el(s, "text", { x: X(r.day) + 11, y: y + 15, class: "celltext", "text-anchor": "middle" }, r.pos ? "M" : "·");
      return c;
    });
    const draw = mode => {
      let seed = 3;
      const rnd = () => { seed = (seed * 37 + 11) % 101; return seed / 101; };
      let leak = 0;
      const test = new Set();
      rows.forEach((r, i) => {
        const isTest = mode === "date" ? r.day > T.split_cut : rnd() < 0.3;
        if (isTest) test.add(i);
      });
      const lastTrain = Math.max(...rows.filter((r, i) => !test.has(i)).map(r => r.day));
      const firstTest = Math.min(...rows.filter((r, i) => test.has(i)).map(r => r.day));
      rows.forEach((r, i) => {
        marks[i].setAttribute("class", "cell " + (test.has(i) ? "check" : "learn"));
        if (!test.has(i) && r.day > firstTest) leak++;
      });
      out.innerHTML = "";
      h(out, "div", "", mode === "date"
        ? `Learn on days 1-${T.split_cut}, check on days ${T.split_cut + 1}-10. The model never sees a day after the ones it is checked on.`
        : `Shuffled: the learning set reaches day ${lastTrain}, but checking starts on day ${firstTest}. ${leak} learning rows come from AFTER a checked day.`);
      h(out, "div", "muted", mode === "date"
        ? "This matches real use: a bank trains on the past and scores tomorrow."
        : "The model can learn from the future of the rows it is checked on. Scores look better than they will be in real use.");
    };
    const seg = segmented(box, [["date", "Split by date (MuleWatch)"], ["shuffle", "Shuffle randomly"]], draw, "date");
    box.insertBefore(seg, s);
    draw("date");
  }

  // ---------------- section 5: spot the leak (toy) ----------------
  function demoLeak() {
    const box = $("#demo-leak");
    h(box, "p", "muted", "We score Account M for day 3, at the end of day 3. Click each input you think is a leak, then check.");
    const list = h(box, "div", "leaklist");
    const picks = new Set();
    T.leak_options.forEach((o, i) => {
      const b = h(list, "button", "leakopt", o.name);
      b.type = "button";
      b.onclick = () => { picks.has(i) ? picks.delete(i) : picks.add(i); b.setAttribute("aria-pressed", picks.has(i)); };
    });
    const go = h(box, "button", "primary", "Check my answers");
    go.type = "button";
    const out = h(box, "div", "readout");
    go.onclick = () => {
      out.innerHTML = "";
      let right = 0;
      T.leak_options.forEach((o, i) => {
        const ok = picks.has(i) === o.leak;
        right += ok;
        h(out, "div", ok ? "ok" : "wrong", `${ok ? "✔" : "✘"} ${o.name}: ${o.leak ? "LEAK" : "fine"}. ${o.why}`);
      });
      h(out, "div", "muted", `${right} of ${T.leak_options.length} right.`);
    };
  }

  // ---------------- section 6: cut-off on a ranked list (toy) + floors (real) ----------------
  function demoCutoff() {
    const box = $("#demo-cutoff");
    const rows = T.ranked;
    const P = rows.reduce((a, r) => a + r.pos, 0);
    const lab = h(box, "label", "slider");
    lab.textContent = "Flag the top ";
    const inp = h(lab, "input");
    Object.assign(inp, { type: "range", min: 1, max: rows.length, value: 5 });
    const k = h(lab, "b");
    h(lab, "span", "", " accounts");
    const list = h(box, "div", "ranked");
    const out = h(box, "div", "readout");
    const draw = () => {
      const n = +inp.value;
      k.textContent = n;
      list.innerHTML = "";
      rows.forEach((r, i) => {
        const c = h(list, "div", "rk " + (i < n ? "flag " : "") + (r.pos ? "pos" : ""));
        c.textContent = `${r.id} ${r.score.toFixed(2)}`;
        c.title = r.pos ? "a real mule (made up)" : "not a mule (made up)";
      });
      const hits = rows.slice(0, n).reduce((a, r) => a + r.pos, 0);
      const prec = hits / n, rec = hits / P, f1 = prec + rec ? 2 * prec * rec / (prec + rec) : 0;
      out.innerHTML = "";
      h(out, "div", "", `Precision ${hits}/${n} = ${(prec * 100).toFixed(0)}%: of the accounts we flag, how many are mules.`);
      h(out, "div", "", `Recall ${hits}/${P} = ${(rec * 100).toFixed(0)}%: of all mules, how many we flag.`);
      h(out, "div", "", `F1 = ${f1.toFixed(2)}: one number that is high only when both are high.`);
    };
    inp.oninput = draw;
    draw();
  }

  function demoFloors() {
    const box = $("#demo-floors");
    const chart = h(box, "div");
    const draw = view => {
      const rows = rowsOf("floors").filter(r => r.view === view && r.kind === "floor").concat(rowsOf("model").filter(r => r.view === view));
      const bar = view === "all" ? fact("bar.all") : fact("bar.no_hubs");
      hbars(chart, rows.map(r => ({
        label: r.run, value: r.pr_auc, lo: r.pr_auc_low, hi: r.pr_auc_high, cls: r.kind === "model" ? "s1" : "s0",
        tip: [r.run + (r.kind === "model" ? " (the model)" : " (a simple rule)"), `PR-AUC ${fmt(r.pr_auc, "dec4")}`,
          `95% range ${fmt(r.pr_auc_low, "dec4")} to ${fmt(r.pr_auc_high, "dec4")}`, "source: docs/results/results.csv"]
      })), { fmt: "dec4", refs: [{ value: bar.v, label: "bar " + fmt(bar.v, "dec4"), cls: "barline" }], label: "PR-AUC of the simple rules and the tree" });
    };
    segmented(box, [["all", "All accounts"], ["no hubs", "Without the hubs"]], draw, "all");
    box.appendChild(chart);
    draw("all");
    tableView(box, ["rule or model", "view", "PR-AUC", "95% range"],
      rowsOf("floors").concat(rowsOf("model")).map(r => [r.run, r.view, fmt(r.pr_auc, "dec4"),
        `${fmt(r.pr_auc_low, "dec4")} to ${fmt(r.pr_auc_high, "dec4")}`]), "Source: docs/results/results.csv");
  }

  // ---------------- section 7: feature builder (toy) + single features (real) ----------------
  function demoFeatures() {
    const box = $("#demo-features");
    const lab = h(box, "label", "slider");
    lab.textContent = "Score Account M on day ";
    const inp = h(lab, "input");
    Object.assign(inp, { type: "range", min: 3, max: 5, value: 3 });
    const k = h(lab, "b");
    const tbl = h(box, "div", "ftable");
    const out = h(box, "div", "readout");
    const draw = () => {
      const d = +inp.value;
      k.textContent = d;
      const win = T.m_transfers.filter(t => t.day >= d - 2 && t.day <= d);
      const today = win.filter(t => t.day === d);
      tbl.innerHTML = "";
      T.m_transfers.forEach(t => {
        const where = t.day === d ? "today" : (t.day >= d - 2 && t.day < d ? "look-back" : (t.day > d ? "future: not allowed" : "too old"));
        h(tbl, "div", "ft " + where.split(":")[0].replace(" ", "-"), `day ${t.day} · ${t.from} → ${t.to} · $${t.usd} · ${t.fmt} · ${where}`);
      });
      const sends = today.filter(t => t.from === "M"), gets = win.filter(t => t.to === "M");
      const partnersToday = new Set(today.map(t => (t.from === "M" ? t.to : t.from)));
      const before = new Set(T.m_transfers.filter(t => t.day < d).map(t => (t.from === "M" ? t.to : t.from)));
      const fresh = [...partnersToday].filter(p => !before.has(p)).length;
      const achOut = Math.max(0, ...today.filter(t => t.fmt === "ACH").map(t => t.usd));
      let best = 0;
      sends.forEach(s => gets.forEach(g => {
        if (g.day * 24 * 60 + g.min < s.day * 24 * 60 + s.min) best = Math.max(best, Math.min(s.usd, g.usd) / Math.max(s.usd, g.usd));
      }));
      out.innerHTML = "";
      h(out, "div", "", `transfers sent today: ${sends.length}`);
      h(out, "div", "", `partners today: ${partnersToday.size}, of which new (never seen before today): ${fresh}`);
      h(out, "div", "", `largest ACH amount today: $${achOut}`);
      h(out, "div", "", `best match (a receipt in the last 3 days, then a similar send today): ${best ? best.toFixed(2) : "none"}`);
      h(out, "div", "muted", "Rows marked “future” are never used. Rows marked “too old” fall outside the 3-day window.");
    };
    inp.oninput = draw;
    draw();
  }

  function demoSingle() {
    const box = $("#demo-single");
    const rows = rowsOf("single_features");
    const base = rows[0].base_rate;
    hbars(box, rows.map(r => ({ label: r.feature, value: r.high_first, cls: "s0",
      tip: [r.feature, `PR-AUC alone: ${fmt(r.high_first, "dec4")}`, `guessing: ${fmt(r.base_rate, "dec4")}`, "source: docs/results/feature_scores.csv"] })),
    { fmt: "dec4", refs: [{ value: base, label: "guessing " + fmt(base, "dec4"), cls: "baseline" }], label: "Best single columns on validation" });
  }

  // ---------------- section 8: tree splits (toy) + tuning (real) ----------------
  function demoTree() {
    const box = $("#demo-tree");
    const S = 300, pad = 30, U = (S - 2 * pad) / 10;
    const ctr = h(box, "div", "row2");
    const s = svg(ctr, S + 20, S, "Made-up account-days on two inputs, split by two thresholds");
    const side = h(ctr, "div", "side");
    const l1 = h(side, "label", "slider");
    l1.textContent = "Split 1: ACH amount ≥ ";
    const a = h(l1, "input"); Object.assign(a, { type: "range", min: 0, max: 10, step: 0.5, value: 5 });
    const av = h(l1, "b");
    const l2 = h(side, "label", "slider");
    l2.textContent = "Split 2 (inside the right side): new partners ≥ ";
    const b = h(l2, "input"); Object.assign(b, { type: "range", min: 0, max: 10, step: 0.5, value: 5 });
    const bv = h(l2, "b");
    const out = h(side, "div", "readout");
    const X = v => pad + v * U, Y = v => S - pad - v * U;
    el(s, "text", { x: S / 2, y: S - 4, class: "lab", "text-anchor": "middle" }, "biggest ACH amount (toy units)");
    el(s, "text", { x: 10, y: S / 2, class: "lab", transform: `rotate(-90 10 ${S / 2})`, "text-anchor": "middle" }, "new partners");
    const v1 = el(s, "line", { class: "split" }), v2 = el(s, "line", { class: "split" });
    T.tree_points.forEach(p => el(s, "circle", { cx: X(p[0] + 0.3), cy: Y(p[1] + 0.3), r: 5, class: p[2] ? "dot pos" : "dot" }));
    const draw = () => {
      const ta = +a.value, tb = +b.value;
      av.textContent = ta; bv.textContent = tb;
      v1.setAttribute("x1", X(ta)); v1.setAttribute("x2", X(ta)); v1.setAttribute("y1", pad); v1.setAttribute("y2", S - pad);
      v2.setAttribute("x1", X(ta)); v2.setAttribute("x2", S - pad); v2.setAttribute("y1", Y(tb)); v2.setAttribute("y2", Y(tb));
      const leaves = { left: [], low: [], high: [] };
      T.tree_points.forEach(p => {
        const x = p[0] + 0.3, y = p[1] + 0.3;
        leaves[x < ta ? "left" : (y < tb ? "low" : "high")].push(p[2]);
      });
      out.innerHTML = "";
      [["left", "Left leaf (small ACH)"], ["low", "Right, few new partners"], ["high", "Right, many new partners"]].forEach(([k2, name]) => {
        const L = leaves[k2], m = L.reduce((x, y) => x + y, 0);
        h(out, "div", "", `${name}: ${m} mules of ${L.length}` + (L.length ? ` → leaf score ${(m / L.length).toFixed(2)}` : ""));
      });
      h(out, "div", "muted", "A good split makes one leaf nearly all mules and the others nearly none. The real tree learns hundreds of small trees like this, each fixing the last one's mistakes.");
    };
    a.oninput = b.oninput = draw;
    draw();
  }

  function demoTuning() {
    const box = $("#demo-tuning");
    hbars(box, rowsOf("tuning").map(r => ({ label: `try ${r.try} (leaves/min leaf)`, value: r.pr_auc, lo: r.pr_auc_low, hi: r.pr_auc_high,
      cls: r.try === `${fact("model.num_leaves").v}/${fact("model.min_leaf").v}` ? "s1" : "s0",
      tip: [`try ${r.try}`, `PR-AUC ${fmt(r.pr_auc, "dec4")}`, `95% range ${fmt(r.pr_auc_low, "dec4")} to ${fmt(r.pr_auc_high, "dec4")}`,
        `rounds ${r.rounds}`, "source: docs/results/tuning_log.csv"] })), { fmt: "dec4", label: "The validation tries" });
  }

  // ---------------- section 9: the tree's score in each view (real) ----------------
  function demoViews() {
    const box = $("#demo-views");
    const opt = k => (D.facts[k] ? D.facts[k].v : null);
    const views = [["all", "All accounts"], ["no_hubs", "Without the hubs"], ["new", "New accounts (never positive on Sep 3-6)"],
      ["sep7", "Sep 7 only"], ["sep8", "Sep 8 only"]];
    hbars(box, views.map(([k, name]) => {
      const v = fact("tree.pr_auc." + k).v, lo = opt("tree.pr_auc_low." + k), hi = opt("tree.pr_auc_high." + k);
      return { label: name, value: v, lo, hi, cls: k === "all" ? "s1" : "s0",
        tip: [name, `PR-AUC ${fmt(v, "dec4")}`, lo === null ? "no 95% range saved for a single day" : `95% range ${fmt(lo, "dec4")} to ${fmt(hi, "dec4")}`,
          `positives: ${comma(fact("tree.positives." + k).v)}`, "source: " + fact("tree.pr_auc." + k).src] };
    }), { fmt: "dec4", left: 280, refs: [{ value: fact("bar.all").v, label: "bar", cls: "barline" }], label: "The tree's PR-AUC in each view" });
  }

  // ---------------- section 10: alert budget (real) ----------------
  function demoBudget() {
    const box = $("#demo-budget");
    const C = D.curve, ks = C.k;
    let view = "all";
    const seg = segmented(box, [["all", "All accounts"], ["no hubs", "Without the hubs"], ["new accounts", "New accounts only"]], v => { view = v; draw(); }, "all");
    const lab = h(box, "label", "slider");
    lab.textContent = "Alerts per day: ";
    const inp = h(lab, "input");
    Object.assign(inp, { type: "range", min: 0, max: ks.length - 1, value: ks.indexOf(100) });
    const kb = h(lab, "b");
    const W = 640, H = 300, L = 50, R = 20, Tp = 16, B = 40;
    const s = svg(box, W, H, "Precision, recall and the best possible recall against alerts per day");
    const out = h(box, "div", "readout");
    const lx = v => L + (W - L - R) * Math.log10(v) / Math.log10(ks[ks.length - 1]);
    const Y = v => Tp + (H - Tp - B) * (1 - v);
    [0, 0.25, 0.5, 0.75, 1].forEach(v => { el(s, "line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "grid" }); el(s, "text", { x: L - 6, y: Y(v) + 4, class: "tick", "text-anchor": "end" }, (v * 100) + "%"); });
    [1, 10, 100, 1e3].concat([ks[ks.length - 1]]).forEach(v => { el(s, "text", { x: lx(v), y: H - B + 16, class: "tick", "text-anchor": "middle" }, comma(v)); });
    el(s, "text", { x: (W + L) / 2, y: H - 6, class: "lab", "text-anchor": "middle" }, "alerts per day (log scale)");
    const paths = { ceiling: el(s, "path", { class: "ln ceil" }), recall: el(s, "path", { class: "ln s1l" }), precision: el(s, "path", { class: "ln s2l" }) };
    const lbl = { recall: el(s, "text", { class: "endlab" }, "recall"), precision: el(s, "text", { class: "endlab" }, "precision"), ceiling: el(s, "text", { class: "endlab" }, "best possible recall") };
    const cross = el(s, "line", { y1: Tp, y2: H - B, class: "cross" });
    const dots = { recall: el(s, "circle", { r: 4, class: "pt s1" }), precision: el(s, "circle", { r: 4, class: "pt s2" }) };
    const hit = el(s, "rect", { x: L, y: Tp, width: W - L - R, height: H - Tp - B, class: "hit" });
    hit.addEventListener("mousemove", e => {
      const r = s.getBoundingClientRect(), x = (e.clientX - r.left) * W / r.width;
      const kv = Math.pow(10, (x - L) / (W - L - R) * Math.log10(ks[ks.length - 1]));
      let best = 0;
      ks.forEach((k, i) => { if (Math.abs(Math.log(k) - Math.log(kv)) < Math.abs(Math.log(ks[best]) - Math.log(kv))) best = i; });
      inp.value = best; draw();
    });
    const draw = () => {
      const v = C.views[view], i = +inp.value, k = ks[i];
      kb.textContent = comma(k);
      ["ceiling", "recall", "precision"].forEach(m => {
        paths[m].setAttribute("d", ks.map((kk, j) => (j ? "L" : "M") + lx(kk).toFixed(1) + "," + Y(v[m][j]).toFixed(1)).join(""));
        const yEnd = Y(v[m][ks.length - 1]);
        lbl[m].setAttribute("x", W - R - 4); lbl[m].setAttribute("y", yEnd + (m === "ceiling" ? -8 : m === "recall" ? 14 : -8));
        lbl[m].setAttribute("text-anchor", "end");
      });
      cross.setAttribute("x1", lx(k)); cross.setAttribute("x2", lx(k));
      ["recall", "precision"].forEach(m => { dots[m].setAttribute("cx", lx(k)); dots[m].setAttribute("cy", Y(v[m][i])); });
      out.innerHTML = "";
      h(out, "div", "", `${comma(k)} alerts a day for 2 days = ${comma(2 * k)} alerts (${view}).`);
      h(out, "div", "", `Mules found: ${comma(v.hits[i])} of ${comma(v.positives)}. Precision ${fmt(v.precision[i], "pct1")}, recall ${fmt(v.recall[i], "pct1")}.`);
      h(out, "div", "", `Best possible recall with this many alerts: ${fmt(v.ceiling[i], "pct1")}, so the tree reaches ${fmt(v.recall[i] / v.ceiling[i], "pct0")} of what is possible.`);
      h(out, "div", "muted", "Source: docs/results/explainer_curve.csv, row view = " + view + ", k = " + k);
    };
    inp.oninput = draw;
    box.insertBefore(seg, lab);
    draw();
  }

  // ---------------- section 11: PR curve (real) ----------------
  function demoPR() {
    const box = $("#demo-pr");
    const P = D.pr, W = 640, H = 360, L = 50, R = 20, Tp = 16, B = 42;
    const s = svg(box, W, H, "Precision against recall for the tree on validation");
    const X = v => L + (W - L - R) * v, Y = v => Tp + (H - Tp - B) * (1 - v);
    [0, 0.25, 0.5, 0.75, 1].forEach(v => {
      el(s, "line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "grid" });
      el(s, "text", { x: L - 6, y: Y(v) + 4, class: "tick", "text-anchor": "end" }, (v * 100) + "%");
      el(s, "text", { x: X(v), y: H - B + 16, class: "tick", "text-anchor": "middle" }, (v * 100) + "%");
    });
    el(s, "text", { x: (W + L) / 2, y: H - 6, class: "lab", "text-anchor": "middle" }, "recall: share of all mules found");
    el(s, "text", { x: 12, y: (H - B) / 2, class: "lab", transform: `rotate(-90 12 ${(H - B) / 2})`, "text-anchor": "middle" }, "precision");
    let d = `M${X(0)},${Y(P.precision[0])}`, area = `M${X(0)},${Y(0)}`;
    let prevR = 0;
    P.recall.forEach((r, i) => { d += `L${X(r).toFixed(1)},${Y(P.precision[i]).toFixed(1)}`; area += `L${X(prevR).toFixed(1)},${Y(P.precision[i]).toFixed(1)}L${X(r).toFixed(1)},${Y(P.precision[i]).toFixed(1)}`; prevR = r; });
    area += `L${X(prevR)},${Y(0)}Z`;
    el(s, "path", { d: area, class: "area" });
    const base = fact("val.base_rate").v;
    el(s, "line", { x1: X(0), x2: X(1), y1: Y(base), y2: Y(base), class: "ref baseline" });
    el(s, "text", { x: X(1) - 4, y: Y(base) - 6, class: "reflabel", "text-anchor": "end" }, "guessing");
    el(s, "path", { d, class: "ln s1l" });
    const flagged = fact("tree.flagged_at_cutoff.all").v;
    let ci = 0;
    P.rank.forEach((r, i) => { if (r <= flagged) ci = i; });
    el(s, "circle", { cx: X(P.recall[ci]), cy: Y(P.precision[ci]), r: 6, class: "pt mark" });
    el(s, "text", { x: X(P.recall[ci]) + 9, y: Y(P.precision[ci]) - 8, class: "endlab" }, "the frozen F1 cut-off");
    const cross = el(s, "circle", { r: 4, class: "pt s1", visibility: "hidden" });
    const hit = el(s, "rect", { x: L, y: Tp, width: W - L - R, height: H - Tp - B, class: "hit" });
    hit.addEventListener("mousemove", e => {
      const r = s.getBoundingClientRect(), x = ((e.clientX - r.left) * W / r.width - L) / (W - L - R);
      let i = P.recall.findIndex(v => v >= x);
      if (i < 0) i = P.recall.length - 1;
      cross.setAttribute("cx", X(P.recall[i])); cross.setAttribute("cy", Y(P.precision[i])); cross.setAttribute("visibility", "visible");
      showTip(e, [`top ${comma(P.rank[i])} account-days flagged`, `precision ${fmt(P.precision[i], "pct1")}`, `recall ${fmt(P.recall[i], "pct1")}`, "source: docs/results/explainer_pr.csv"]);
    });
    hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); });
  }

  // ---------------- section 12: what it relies on (real) ----------------
  function demoReliance() {
    const imp = $("#demo-importance");
    hbars(imp, rowsOf("importance").map(r => ({ label: r.column, value: r.gain_share, cls: "s1",
      tip: [r.column, `share of the tree's gain: ${fmt(r.gain_share, "pct1")}`, `share of contributions on validation: ${fmt(r.contrib_share_validation, "pct1")}`, "source: docs/results/importance.csv"] })),
    { fmt: "pct1", label: "Top 10 columns by gain" });
    const box = $("#demo-patterns");
    const chart = h(box, "div");
    const draw = col => {
      const rows = rowsOf("patterns").concat(rowsOf("formats").map(r => Object.assign({ typology: "format: " + r.payment_format }, r)));
      hbars(chart, rows.map(r => ({ label: `${r.typology} (${comma(r.positives)})`, value: r[col], cls: r.typology.startsWith("format") ? "s2" : "s1",
        tip: [r.typology, `positives: ${comma(r.positives)}`, `found at 100 a day: ${fmt(r.share_100, "pct1")}`, `found at 1,000 a day: ${fmt(r.share_1000, "pct1")}`, "source: docs/results/pattern_breakdown.csv, format_breakdown.csv"] })),
      { fmt: "pct1", max: 1, label: "Share of each pattern's positives found" });
    };
    const seg = segmented(box, [["share_100", "100 alerts a day"], ["share_1000", "1,000 alerts a day"]], draw, "share_100");
    box.insertBefore(seg, chart);
    draw("share_100");
  }

  // ---------------- section 13: checks and the ablation surprise (real) ----------------
  function demoChecks() {
    const box = $("#demo-shuffled");
    hbars(box, rowsOf("shuffled").map(r => ({ label: r.check.replace("11 ", ""), value: r.times_base, cls: "s0",
      tip: [r.check, `PR-AUC ${fmt(r.pr_auc_all, "dec4")}`, `${fmt(r.times_base, "dec2")} × guessing`, "source: docs/results/day10_checks.csv"] })),
    { fmt: "x2", refs: [{ value: 1, label: "guessing = 1×", cls: "baseline" }], label: "Shuffled labels: times better than guessing" });

    const ab = $("#demo-ablation");
    const rows = rowsOf("ablations");
    const W = 640, H = 330, L = 60, R = 20, Tp = 20, B = 44;
    const s = svg(ab, W, H, "Each ablation: score on the TRAIN holdout against score on validation");
    const X = v => L + (W - L - R) * v / 0.5, Y = v => Tp + (H - Tp - B) * (1 - v / 0.5);
    [0, 0.1, 0.2, 0.3, 0.4, 0.5].forEach(v => {
      el(s, "line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "grid" });
      el(s, "text", { x: L - 6, y: Y(v) + 4, class: "tick", "text-anchor": "end" }, v.toFixed(1));
      el(s, "text", { x: X(v), y: H - B + 16, class: "tick", "text-anchor": "middle" }, v.toFixed(1));
    });
    el(s, "text", { x: (W + L) / 2, y: H - 6, class: "lab", "text-anchor": "middle" }, "PR-AUC on the TRAIN holdout (learn Sep 3-5, check Sep 6)");
    el(s, "text", { x: 14, y: (H - B) / 2, class: "lab", transform: `rotate(-90 14 ${(H - B) / 2})`, "text-anchor": "middle" }, "PR-AUC on validation");
    const out = h(ab, "div", "readout");
    const pick = r => {
      out.innerHTML = "";
      h(out, "div", "tip-h", r.ablation + ` (${r.columns} columns)`);
      h(out, "div", "", `TRAIN holdout: ${fmt(r.holdout_pr_auc_all, "dec4")}. Validation: ${fmt(r.validation_pr_auc, "dec4")} (95% range ${fmt(r.validation_pr_auc_low, "dec4")} to ${fmt(r.validation_pr_auc_high, "dec4")}).`);
      h(out, "div", "muted", "Source: docs/results/ablations.csv");
    };
    rows.forEach(r => {
      const c = el(s, "circle", { cx: X(r.holdout_pr_auc_all), cy: Y(r.validation_pr_auc), r: 7, class: "pt " + (r.ablation.startsWith("A ") ? "s1" : "s2"), tabindex: 0 });
      const isA = r.ablation.startsWith("A ");
      el(s, "text", { x: X(r.holdout_pr_auc_all) + (isA ? -10 : 10), y: Y(r.validation_pr_auc) + (isA ? 16 : 4), class: "endlab", "text-anchor": isA ? "end" : "start" }, isA ? "A (all forty)" : r.ablation.split(" ")[0]);
      c.addEventListener("click", () => pick(r));
      c.addEventListener("focus", () => pick(r));
      c.addEventListener("mousemove", e => showTip(e, [r.ablation, `holdout ${fmt(r.holdout_pr_auc_all, "dec4")}`, `validation ${fmt(r.validation_pr_auc, "dec4")}`]));
      c.addEventListener("mouseleave", hideTip);
    });
    pick(rows[0]);
    tableView(ab, ["ablation", "columns", "TRAIN holdout", "validation"], rows.map(r => [r.ablation, r.columns, fmt(r.holdout_pr_auc_all, "dec4"), fmt(r.validation_pr_auc, "dec4")]), "Source: docs/results/ablations.csv");
  }

  // ---------------- section 14: the window at midnight (toy) + message passing (toy) ----------------
  function demoWindow() {
    const box = $("#demo-window");
    const W = 640, H = 170, L = 20, R = 20;
    const s = svg(box, W, H, "Made-up transfers on a time line and the 3-day window that ends at midnight");
    const X = t => L + (W - L - R) * (t + 24) / 120;
    const win = el(s, "rect", { y: 20, height: 100, class: "window" });
    for (let t = -24; t <= 96; t += 24) el(s, "line", { x1: X(t), x2: X(t), y1: 16, y2: 126, class: "grid" });
    ["D-3", "D-2", "D-1", "D", "D+1"].forEach((name, i) => el(s, "text", { x: X(-12 + 24 * i), y: 142, class: "tick", "text-anchor": "middle" }, "day " + name));
    el(s, "text", { x: W / 2, y: 162, class: "lab", "text-anchor": "middle" }, "grey lines are midnights; the shaded box is the window");
    const lab = h(box, "label", "slider");
    lab.textContent = "Score day: ";
    const inp = h(lab, "select");
    [["0", "D-1"], ["24", "D"], ["48", "D+1"]].forEach(([v, t]) => { const o = h(inp, "option", "", t); o.value = v; });
    inp.value = "24";
    const bugL = h(box, "label", "check");
    const bug = h(bugL, "input"); bug.type = "checkbox";
    bugL.appendChild(document.createTextNode(" Plant the bug: use “at or before midnight” instead of “before midnight”"));
    const out = h(box, "div", "readout");
    const marks = T.graph_edges.map((e, i) => {
      const y = 34 + (i % 4) * 22;
      const c = el(s, "circle", { cx: X(e.t), cy: y, r: 6, class: "pt" });
      el(s, "text", { x: X(e.t) + 8, y: y + 4, class: "tick" }, `${e.from}→${e.to}`);
      return c;
    });
    const draw = () => {
      const end = +inp.value + 48, start = end - 72;
      win.setAttribute("x", X(start)); win.setAttribute("width", X(end) - X(start));
      let n = 0, bad = 0;
      T.graph_edges.forEach((e, i) => {
        const inside = e.t >= start && (bug.checked ? e.t <= end : e.t < end);
        marks[i].setAttribute("class", "pt " + (inside ? (e.t >= end ? "bad" : "s1") : "out"));
        n += inside; bad += inside && e.t >= end;
      });
      out.innerHTML = "";
      h(out, "div", "", `${n} transfers inside the window.` + (bad ? ` ${bad} of them happen at midnight AFTER the scored day: a leak from the future.` : " None is from after the scored day."));
      h(out, "div", "muted", "The real tests plant exactly this bug (and others) and check that it is caught.");
    };
    inp.onchange = bug.onchange = draw;
    draw();
  }

  function demoMP() {
    const box = $("#demo-mp");
    const N = T.graph_nodes, E = T.graph_edges.filter(e => e.t >= 0 && e.t < 72);
    const s = svg(box, 640, 310, "A small made-up graph around Account M");
    const pos = {}; N.forEach(n => { pos[n.id] = n; });
    E.forEach(e => el(s, "line", { x1: pos[e.from].x, y1: pos[e.from].y, x2: pos[e.to].x, y2: pos[e.to].y, class: "edge" }));
    const circles = {}, vals = {};
    N.forEach(n => {
      circles[n.id] = el(s, "circle", { cx: n.x, cy: n.y, r: 20, class: "node" });
      el(s, "text", { x: n.x, y: n.y + 4, class: "nodetext", "text-anchor": "middle" }, n.id);
    });
    const out = h(box, "div", "readout");
    const row = h(box, "div", "btnrow");
    let step = 0;
    const reset = () => { step = 0; N.forEach(n => { vals[n.id] = T.mp_start[n.id] || 0; }); paint(); };
    const paint = () => {
      N.forEach(n => { circles[n.id].style.fillOpacity = 0.15 + 0.85 * Math.min(1, vals[n.id]); });
      out.innerHTML = "";
      h(out, "div", "", `After ${step} round${step === 1 ? "" : "s"} of message passing, Account M's signal: ${vals.M.toFixed(2)}.`);
      h(out, "div", "muted", step === 0 ? "Only P2 and Y look suspicious on their own. M looks clean by itself."
        : step === 1 ? "Each account averaged in its direct partners. M now carries some of P2's and Y's signal."
          : "Two rounds: M also hears from partners of partners. The real GNN plans 2 rounds (2 layers).");
    };
    const b1 = h(row, "button", "", "Pass messages one round"); b1.type = "button";
    const b2 = h(row, "button", "", "Reset"); b2.type = "button";
    b1.onclick = () => {
      const nb = {}; N.forEach(n => { nb[n.id] = []; });
      E.forEach(e => { nb[e.to].push(e.from); nb[e.from].push(e.to); });
      const nv = {};
      N.forEach(n => { const m = nb[n.id].length ? nb[n.id].reduce((a, x) => a + vals[x], 0) / nb[n.id].length : 0; nv[n.id] = Math.max(vals[n.id], (vals[n.id] + m) / 2); });
      Object.assign(vals, nv); step++; paint();
    };
    b2.onclick = reset;
    reset();
  }

  function demoWindows() {
    const box = $("#demo-windows");
    const days = Object.keys(D.facts).filter(k => k.startsWith("graph.window_edges.")).map(k => k.split(".").pop());
    hbars(box, days.map((d, i) => ({ label: `scored day ${fmt(d, "date")}${i > 3 ? " (validation)" : " (train)"}`, value: fact("graph.window_edges." + d).v, text: comma(fact("graph.window_edges." + d).v), cls: i > 3 ? "s2" : "s1",
      tip: [`3-day window ending ${fmt(d, "date")}`, `${comma(fact("graph.window_edges." + d).v)} transfers (edges)`, "source: docs/graph_manifest.json real_checks"] })),
    { fmt: "int", label: "Edges in each day's graph" });
  }

  // ---------------- section 15: sampling (toy) + coverage (real) ----------------
  function demoSampling() {
    const box = $("#demo-sampling");
    const S = T.sampling;
    const lab = h(box, "label", "slider");
    lab.textContent = "Neighbour budget: ";
    const inp = h(lab, "input");
    Object.assign(inp, { type: "range", min: 1, max: S.payers, value: 5 });
    const kOut = h(lab, "b");
    const seedLab = h(box, "label", "slider");
    seedLab.textContent = "Random seed: ";
    const sel = h(seedLab, "select");
    Object.keys(S.order).forEach(k => { const o = h(sel, "option", "", k); o.value = k; });
    const grid = h(box, "div", "ranked");
    const out = h(box, "div", "readout");
    const draw = () => {
      const k = +inp.value, picked = new Set(S.order[sel.value].slice(0, k));
      kOut.textContent = k;
      grid.innerHTML = "";
      for (let i = 1; i <= S.payers; i++) h(grid, "div", "rk " + (picked.has(i) ? "flag" : ""), "A" + i);
      out.innerHTML = "";
      h(out, "div", "", `The busy account hears from ${k} of its ${S.payers} payers in this step (highlighted).`);
      h(out, "div", "muted", "Same seed, same picks, every time. Change the seed and the picks change. With a budget of " + S.payers + " it hears from everyone, which is the whole-graph path.");
    };
    inp.oninput = sel.onchange = draw;
    draw();
  }

  function demoCoverage() {
    const box = $("#demo-coverage");
    const chart = h(box, "div");
    const draw = key => {
      const ks = [5, 10, 15, 25];
      hbars(chart, ks.map(k => { const f = fact(`samp.cov.${key}.k${k}`); return { label: `budget ${k}`, value: f.v, text: fmt(f.v, "pct1"),
        cls: k === fact("samp.budget").v ? "s2" : "s1", tip: [`budget ${k}`, `${fmt(f.v, "pct1")} of ordinary accounts hear from all their transfers`, "source: docs/results/sampling_checks.csv"] }; }),
      { fmt: "pct1", max: 1, left: 120, label: "Share of ordinary accounts that hear from all their transfers" });
    };
    segmented(box, [["payers", "Hearing from payers"], ["payees", "Hearing from payees"]], draw, "payers");
    box.appendChild(chart);
    draw("payers");
  }

  // ---------------- section 16: GNN training (real, training days only) ----------------
  function demoShuffle() {
    const box = $("#demo-shuffle");
    const rows = rowsOf("gnn_shuffle");
    const seed = r => r.run_id.match(/-s(\d+)$/)[1];
    const order = { shuffled: 0, "shuffled-fixed": 1, untrained: 2 };
    const label = r => r.kind === "shuffled" ? "scrambled, best round picked on Sep 6" : r.kind === "shuffled-fixed" ? `scrambled, fixed rounds, seed ${seed(r)}` : `never trained, seed ${seed(r)}`;
    const cls = r => r.kind === "shuffled" ? "s3" : r.kind === "shuffled-fixed" ? "s1" : "s2";
    const sorted = rows.slice().sort((a, b) => order[a.kind] - order[b.kind] || +seed(a) - +seed(b));
    hbars(box, sorted.map(r => ({ label: label(r), value: r.pr_auc, text: fmt(r.pr_auc, "dec4"), cls: cls(r),
      tip: [label(r), `Sep 6 score ${fmt(r.pr_auc, "dec4")}`, "source: docs/results/gnn_runs.csv"] })),
    { fmt: "dec4", left: 250, right: 70, bar: 16, gap: 6, max: 0.02,
      refs: [{ value: fact("gnn.base").v, label: "guessing", anchor: "end" }, { value: fact("gnn.shuf.line").v, label: "stop line", cls: "barline", anchor: "start" }],
      label: "Sep 6 score with scrambled answers, against the guessing level and the stop line" });
  }

  function demoGrid() {
    const box = $("#demo-grid");
    const chart = h(box, "div");
    const draw = aggr => {
      const rows = rowsOf("gnn_grid").filter(r => r.aggr === aggr).sort((a, b) => a.hidden - b.hidden || a.layers - b.layers || b.lr - a.lr);
      hbars(chart, rows.map(r => ({ label: `width ${r.hidden} · ${r.layers} layers · step ${r.lr}`, value: r.pr_auc, lo: r.pr_auc_low, hi: r.pr_auc_high,
        text: fmt(r.pr_auc, "dec3"), cls: "s1",
        tip: [r.run_id, `Sep 6 score ${fmt(r.pr_auc, "dec4")}`, `95% range ${fmt(r.pr_auc_low, "dec4")} to ${fmt(r.pr_auc_high, "dec4")}`, `GPU memory ${comma(r.peak_mib)} MiB`, "source: docs/results/gnn_runs.csv"] })),
      { fmt: "dec3", left: 250, right: 70, bar: 18, gap: 8, max: 0.6, refs: [{ value: fact("gnn.tree.pr").v, label: "tree, same check", cls: "baseline", anchor: "end" }],
        label: "Sep 6 score for each setting" });
    };
    segmented(box, [["sum", "Neighbours added up (sum)"], ["mean", "Neighbours averaged (mean)"]], draw, "sum");
    box.appendChild(chart);
    draw("sum");
  }

  // ---------------- section 17: the 8 tries and the GNN next to the tree (real, validation) ----------------
  const tryName = r => `width ${r.hidden} · ${r.layers} layers · ${r.aggr} · step ${r.lr}`;
  function demoTries() {
    const box = $("#demo-tries");
    const rows = rowsOf("gnn_tries");
    const simple = rows.slice().sort((a, b) => a.layers - b.layers || a.hidden - b.hidden || (a.aggr === "mean" ? 0 : 1) - (b.aggr === "mean" ? 0 : 1) || b.lr - a.lr);
    const line = fact("gnnv.best_low").v;
    const chart = h(box, "div");
    const out = h(box, "div", "readout");
    let step = 0;
    const draw = () => {
      const found = simple.findIndex(r => r.pr_auc >= line);
      hbars(chart, simple.map((r, i) => ({ label: `${i + 1}. ${tryName(r)}`, value: r.pr_auc, lo: r.pr_auc_low, hi: r.pr_auc_high, text: fmt(r.pr_auc, "dec3"),
        cls: step && i === found ? "s2" : "s1",
        tip: [tryName(r), `validation score ${fmt(r.pr_auc, "dec4")}`, `95% range ${fmt(r.pr_auc_low, "dec4")} to ${fmt(r.pr_auc_high, "dec4")}`, `new accounts ${fmt(r.pr_auc_new, "dec4")}`, `${comma(r.seconds)} seconds to train`, "source: docs/results/gnn_tuning_log.csv"] })),
      { fmt: "dec3", left: 270, right: 70, bar: 18, gap: 8, max: 0.7, refs: [{ value: fact("tree.pr_auc.all").v, label: "tree v1", cls: "baseline", anchor: "end" }, { value: line, label: "good enough", cls: "barline", anchor: "start" }],
        label: "Validation score of the 8 tries, simplest model first" });
      out.textContent = step ? `The rule stops at number ${found + 1}: ${tryName(simple[found])}. It is the first one past the “good enough” line, so nothing more complex is needed.`
        : "The tries are listed from the simplest model to the most complex one. The “good enough” line is the lower end of the best try's range.";
    };
    const row = h(box, "div", "btnrow");
    const b = h(row, "button", "", "Apply the rule"); b.type = "button";
    b.onclick = () => { step = 1 - step; b.textContent = step ? "Start again" : "Apply the rule"; draw(); };
    draw();
  }

  function demoGnnPatterns() {
    const box = $("#demo-gnn-patterns");
    const chart = h(box, "div");
    const tree = Object.fromEntries(rowsOf("patterns").map(r => [r.typology, r]));
    const draw = col => {
      const rows = rowsOf("gnn_patterns").flatMap(r => [["tree v1", tree[r.typology], "s0"], ["GNN", r, "s1"]].map(([who, d, cls]) => ({
        label: `${r.typology.toLowerCase()} (${comma(r.positives)}) · ${who}`, value: d[col], cls, text: fmt(d[col], "pct1"),
        tip: [`${r.typology}: ${who}`, `found at 100 a day: ${fmt(d.share_100, "pct1")}`, `found at 1,000 a day: ${fmt(d.share_1000, "pct1")}`, "source: docs/results/pattern_breakdown.csv, gnn_pattern_breakdown.csv"] })));
      hbars(chart, rows, { fmt: "pct1", max: 1, left: 270, right: 70, bar: 14, gap: 5, label: "Share of each kind of laundering found, tree v1 and GNN" });
    };
    segmented(box, [["share_100", "100 alerts a day"], ["share_1000", "1,000 alerts a day"]], draw, "share_1000");
    box.appendChild(chart);
    draw("share_1000");
  }

  // ---------------- section 18: one part removed at a time (real, training days only) ----------------
  function demoAblations() {
    const box = $("#demo-ablations");
    const rows = rowsOf("gnn_ablations");
    const base = fact("abg.base").v, spread = fact("abg.spread").v;
    const sorted = rows.filter(r => !r.kind.startsWith("base")).sort((a, b) => a.pr_auc - b.pr_auc);
    hbars(box, [{ label: "base (nothing changed)", value: base, cls: "s0", tip: ["base", `Sep 6 score ${fmt(base, "dec4")}`] }].concat(sorted.map(r => ({
      label: r.kind, value: r.pr_auc, lo: r.pr_auc_low, hi: r.pr_auc_high, text: fmt(r.pr_auc, "dec3"), cls: Math.abs(r.pr_auc - base) > spread ? "s3" : "s1",
      tip: [r.kind, `Sep 6 score ${fmt(r.pr_auc, "dec4")}`, `95% range ${fmt(r.pr_auc_low, "dec4")} to ${fmt(r.pr_auc_high, "dec4")}`, "source: docs/results/gnn_ablations.csv"] }))),
    { fmt: "dec3", left: 230, right: 70, bar: 18, gap: 7, max: 0.65, refs: [{ value: base - spread, label: "luck reaches here", cls: "barline", anchor: "end" }],
      label: "Sep 6 score with one part removed or changed" });
  }

  // ---------------- section 20: the second tree's tries (real, validation) ----------------
  function demoV2() {
    const box = $("#demo-v2");
    hbars(box, rowsOf("v2_tries").map(r => ({ label: r.try, value: r.pr_auc, lo: r.pr_auc_low, hi: r.pr_auc_high, text: fmt(r.pr_auc, "dec3"), cls: "s1",
      tip: [r.try, `validation score ${fmt(r.pr_auc, "dec4")}`, "source: docs/results/tree_v2_tuning_log.csv"] })),
    { fmt: "dec3", left: 250, right: 70, bar: 18, gap: 8, max: 0.65, refs: [{ value: fact("tree.pr_auc.all").v, label: "tree v1", cls: "baseline", anchor: "end" }, { value: fact("gnnv.pr_auc.all").v, label: "GNN", cls: "barline", anchor: "start" }],
      label: "Validation score of the eight tries of the second tree" });
  }

  // ---------------- last section: memory (real) + road ahead ----------------
  function demoMemory() {
    const box = $("#demo-memory");
    const chart = h(box, "div");
    const draw = mode => {
      const rows = rowsOf("gnn_memory").filter(r => r.mode === mode);
      hbars(chart, rows.map(r => ({ label: `${r.graph.replace(/^\d+-\d+-\d+/, m => fmt(m, "date")).replace(" window", ", window")} · w${r.hidden} · ${r.layers}L · ${r.precision}`,
        value: r.peak_mib, text: comma(r.peak_mib) + (r.status === "oom" ? " (out of memory)" : ""), cls: r.peak_mib > fact("mem.fit_line").v ? "s3" : "s1",
        tip: [r.setting, `peak ${comma(r.peak_mib)} MiB`, `status: ${r.status}`, `${comma(r.edges)} edges`, "source: docs/results/gnn_memory_real.csv"] })),
      { fmt: "int", left: 270, right: 130, max: Math.max(...rowsOf("gnn_memory").map(r => r.peak_mib)) * 1.05, refs: [{ value: fact("mem.fit_line").v, label: "fits below this line", cls: "barline", anchor: "end" }, { value: fact("mem.gpu_total").v, label: "whole GPU", cls: "baseline", anchor: "start" }], label: "Peak GPU memory per setting" });
    };
    segmented(box, [["full", "Whole graph at once"], ["sampled", "Sampled neighbours"]], draw, "full");
    box.appendChild(chart);
    draw("full");
  }

  function demoRoad() {
    const box = $("#demo-road");
    const strip = h(box, "div", "road");
    const card = h(box, "div", "roadcard");
    D.road.forEach((r, i) => {
      const b = h(strip, "button", "stop", r.id);
      b.type = "button";
      b.onclick = () => {
        $$("button", strip).forEach(x => x.setAttribute("aria-pressed", x === b));
        card.innerHTML = "";
        h(card, "div", "tip-h", r.title);
        if (r.text) h(card, "p", "", r.text);
        (r.items || []).forEach(t => h(card, "p", "item", "• " + t));
        h(card, "p", "muted", "Source: " + r.src);
      };
      if (!i) b.click();
    });
  }

  // ---------------- questions, self-rating, gaps, download ----------------
  const KEY = "mulewatch-explainer-answers";
  const store = (() => { try { return JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { return {}; } })();
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(store)); } catch (e) { /* private mode */ } renderGaps(); };

  function setupQuestions() {
    $$(".q").forEach(q => {
      const id = q.dataset.id, model = $(".model", q);
      model.hidden = true;
      const ta = h(null, "textarea");
      ta.rows = 3; ta.placeholder = "Type your answer first, then reveal the model answer.";
      ta.value = (store[id] || {}).text || "";
      ta.oninput = () => { store[id] = Object.assign(store[id] || {}, { text: ta.value }); save(); };
      q.insertBefore(ta, model);
      const row = h(null, "div", "btnrow");
      q.insertBefore(row, model);
      const rev = h(row, "button", "", "Reveal model answer"); rev.type = "button";
      rev.onclick = () => { model.hidden = !model.hidden; rev.textContent = model.hidden ? "Reveal model answer" : "Hide model answer"; };
      const rate = h(q, "div", "rate");
      h(rate, "span", "muted", "How did you do? ");
      [["got", "Got it"], ["shaky", "Partly"], ["no", "Not yet"]].forEach(([v, t]) => {
        const b = h(rate, "button", "", t); b.type = "button";
        b.setAttribute("aria-pressed", (store[id] || {}).rate === v);
        b.onclick = () => { store[id] = Object.assign(store[id] || {}, { rate: v }); $$("button", rate).forEach(x => x.setAttribute("aria-pressed", x === b)); save(); };
      });
    });
    $$(".mcq").forEach(q => {
      const id = q.dataset.id, ans = q.dataset.answer, why = $(".why", q);
      why.hidden = true;
      $$("[data-opt]", q).forEach(o => {
        o.tabIndex = 0; o.setAttribute("role", "button");
        const choose = () => {
          store[id] = { pick: o.dataset.opt, right: o.dataset.opt === ans };
          $$("[data-opt]", q).forEach(x => x.classList.remove("right", "wrongpick"));
          o.classList.add(o.dataset.opt === ans ? "right" : "wrongpick");
          if (o.dataset.opt !== ans) $(`[data-opt="${ans}"]`, q).classList.add("right");
          why.hidden = false; save();
        };
        o.onclick = choose;
        o.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose(); } };
        if ((store[id] || {}).pick === o.dataset.opt) setTimeout(choose, 0);
      });
    });
  }

  function questionText(id) {
    const q = $(`[data-id="${id}"]`);
    if (!q) return id;
    const p = $(".qtext", q) || $("p", q);
    const sec = q.closest("section");
    return (sec ? $("h2", sec).textContent + ": " : "") + (p ? p.textContent : id);
  }

  function renderGaps() {
    const box = $("#gaps");
    if (!box) return;
    box.innerHTML = "";
    const gaps = Object.keys(store).filter(id => store[id].rate === "no" || store[id].rate === "shaky" || store[id].right === false);
    const done = Object.keys(store).filter(id => store[id].rate || store[id].pick).length;
    const total = $$(".q").length + $$(".mcq").length;
    h(box, "p", "", `You have rated or answered ${done} of ${total} questions.`);
    if (!gaps.length) { h(box, "p", "muted", "No gaps marked yet. Questions you rate “Partly” or “Not yet”, and multiple-choice misses, appear here."); return; }
    const ul = h(box, "ul");
    gaps.forEach(id => {
      const li = h(ul, "li");
      const a = h(li, "a", "", questionText(id));
      a.href = "#" + ($(`[data-id="${id}"]`).closest("section") || {}).id;
      h(li, "span", "muted", store[id].right === false ? " (multiple choice missed)" : ` (${store[id].rate === "no" ? "not yet" : "partly"})`);
    });
  }

  function setupDownload() {
    $("#download").onclick = () => {
      const lines = ["MuleWatch explainer: my answers", ""];
      $$(".q, .mcq").forEach(q => {
        const id = q.dataset.id, a = store[id] || {};
        lines.push("Q: " + questionText(id));
        if (q.classList.contains("q")) { lines.push("My answer: " + (a.text || "(none)")); lines.push("Self-rating: " + (a.rate || "(none)")); }
        else lines.push("Picked: " + (a.pick || "(none)") + (a.pick ? (a.right ? " (right)" : " (wrong)") : ""));
        lines.push("");
      });
      const blob = new Blob([lines.join("\n")], { type: "text/plain" });
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = "mulewatch-explainer-answers.txt";
      link.click();
      URL.revokeObjectURL(link.href);
    };
    $("#clear").onclick = () => { if (confirm("Clear all your saved answers on this device?")) { Object.keys(store).forEach(k => delete store[k]); save(); location.reload(); } };
  }

  // ---------------- tour: progress bar and pipeline map ----------------
  function setupTour() {
    const secs = $$("main > section");
    const map = $("#map");
    const seen = new Set();
    const chips = secs.map(sec => {
      const a = h(map, "a", "chip", sec.dataset.short || sec.id);
      a.href = "#" + sec.id;
      a.title = $("h2", sec).textContent;
      return a;
    });
    const bar = $("#progress span");
    const update = () => {
      const max = document.documentElement.scrollHeight - innerHeight;
      bar.style.width = (max > 0 ? 100 * scrollY / max : 0) + "%";
      let cur = 0;
      secs.forEach((s, i) => { if (s.getBoundingClientRect().top < innerHeight * 0.4) cur = i; });
      seen.add(cur);
      chips.forEach((c, i) => { c.classList.toggle("now", i === cur); c.classList.toggle("seen", seen.has(i)); });
    };
    addEventListener("scroll", update, { passive: true });
    update();
  }

  function run() {
    fillFacts();
    [demoParts, demoRare, demoLabels, demoSplit, demoLeak, demoCutoff, demoFloors, demoFeatures, demoSingle, demoTree,
      demoTuning, demoViews, demoBudget, demoPR, demoReliance, demoChecks, demoWindow, demoMP, demoWindows, demoSampling, demoCoverage, demoShuffle, demoGrid, demoTries, demoGnnPatterns, demoAblations, demoV2, demoMemory, demoRoad]
      .forEach(f => { try { f(); } catch (e) { console.error(f.name, e); } });
    setupQuestions();
    setupDownload();
    renderGaps();
    setupTour();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", run); else run();
})();
