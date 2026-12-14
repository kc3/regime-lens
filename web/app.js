"use strict";
(() => {
  const { dates, beliefs, episodes } = window.REGIME_DATA;
  const SOURCES = [
    { id: "sim_real", name: "Transformer", shown: true, dash: "" },
    { id: "hmm", name: "HMM", shown: true, dash: "5 3" },
    { id: "untrained", name: "Untrained network", shown: false, dash: "1.5 3" },
  ];
  const TRAIL = 30;
  const $ = (id) => document.getElementById(id);
  const colour = (s) => `var(--${s.id})`;
  const visible = () => SOURCES.filter((s) => s.shown);
  const indexOf = (date) => {
    const i = dates.findIndex((d) => d >= date);
    return i < 0 ? dates.length - 1 : i;
  };
  const longDate = (iso) =>
    new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB", {
      day: "numeric", month: "short", year: "numeric", timeZone: "UTC",
    });
  const percent = (x) => `${Math.round(100 * x)}%`;

  // Belief as fractions [calm, volatile, crisis].
  function at(source, i) {
    const b = beliefs[source.id];
    const volatile = b.volatile[i] / 1000, crisis = b.crisis[i] / 1000;
    return [Math.max(0, 1 - volatile - crisis), volatile, crisis];
  }

  function svg(tag, attributes, parent, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    if (parent) parent.append(node);
    return node;
  }

  // --- periods -----------------------------------------------------------------------------
  const years = (e) => {
    const [a, b] = [e.peak.slice(0, 4), e.trough.slice(0, 4)];
    return a === b ? a : `${a}–${b.slice(2)}`;
  };
  const periods = episodes.map((e) => {
    const peak = indexOf(e.peak), trough = indexOf(e.trough), length = trough - peak;
    return {
      label: years(e),
      episode: e,
      from: Math.max(0, peak - Math.max(Math.floor(length / 6), 15)),
      to: Math.min(dates.length - 1, trough + Math.max(Math.floor(length / 2), 120)),
      start: peak,
    };
  });
  periods.push({ label: "2000–2026", episode: null, from: 0, to: dates.length - 1, start: 0 });

  const state = { period: periods[1], day: indexOf("2008-10-15"), timer: 0 };

  // --- triangle ----------------------------------------------------------------------------
  const V = { calm: [40, 326], volatile: [360, 326], crisis: [200, 49] };
  const place = ([c, v, x]) => [
    c * V.calm[0] + v * V.volatile[0] + x * V.crisis[0],
    c * V.calm[1] + v * V.volatile[1] + x * V.crisis[1],
  ];
  const simplex = $("simplex");
  svg("path", { d: `M${V.calm}L${V.volatile}L${V.crisis}Z`, fill: "none", stroke: "var(--line)", "stroke-width": 1.5 }, simplex);
  // Above this line the crisis belief exceeds 50%.
  svg("path", { d: `M${place([0.5, 0, 0.5])}L${place([0, 0.5, 0.5])}`, stroke: "var(--line)", "stroke-dasharray": "4 4" }, simplex);
  svg("text", { x: 290, y: 181 }, simplex, "crisis 50%");
  svg("text", { x: 40, y: 352, "text-anchor": "middle", class: "corner" }, simplex, "Calm");
  svg("text", { x: 360, y: 352, "text-anchor": "middle", class: "corner" }, simplex, "Volatile");
  svg("text", { x: 200, y: 32, "text-anchor": "middle", class: "corner" }, simplex, "Crisis");
  const trails = svg("g", {}, simplex);

  function drawSimplex() {
    trails.replaceChildren();
    const first = Math.max(0, state.day - TRAIL);
    for (const s of visible()) {
      let previous = place(at(s, first));
      for (let i = first + 1; i <= state.day; i++) {
        const next = place(at(s, i));
        svg("line", {
          x1: previous[0], y1: previous[1], x2: next[0], y2: next[1], stroke: colour(s),
          "stroke-width": 1.5, "stroke-linecap": "round",
          opacity: (0.06 + 0.6 * ((i - first) / TRAIL) ** 2).toFixed(3),
        }, trails);
        previous = next;
      }
    }
    // Largest first, so dots that coincide stay visible as rings.
    visible().forEach((s, k, all) => {
      const [x, y] = place(at(s, state.day));
      svg("circle", { cx: x, cy: y, r: 6 + 3 * (all.length - 1 - k), fill: colour(s), stroke: "var(--bg)", "stroke-width": 1.5 }, trails);
    });
  }

  // --- time chart --------------------------------------------------------------------------
  const chart = $("chart"), tip = $("tip");
  const M = { left: 48, right: 12, top: 10, bottom: 28 };
  let scale = null, cursor = null;

  function ticks(from, to, width) {
    const month = (i) => +dates[i].slice(0, 4) * 12 + +dates[i].slice(5, 7) - 1;
    const steps = [1, 2, 3, 6, 12, 24, 60];
    const room = Math.max(2, Math.floor(width / 80));
    const step = steps.find((s) => (month(to) - month(from)) / s <= room) ?? 120;
    const out = [];
    for (let i = from + 1; i <= to; i++) {
      if (month(i) !== month(i - 1) && month(i) % step === 0) {
        const options = step >= 12 ? { year: "numeric" } : { month: "short", year: "numeric" };
        out.push([i, new Date(`${dates[i]}T00:00:00Z`).toLocaleDateString("en-GB", { ...options, timeZone: "UTC" })]);
      }
    }
    return out;
  }

  function drawChart() {
    const { from, to } = state.period;
    const width = chart.clientWidth, height = chart.clientHeight;
    chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
    chart.replaceChildren();
    const x = (i) => M.left + ((i - from) / (to - from)) * (width - M.left - M.right);
    const y = (p) => M.top + (1 - p) * (height - M.top - M.bottom);
    scale = { x, width, from, to };
    for (const e of episodes) {
      const a = Math.max(from, indexOf(e.peak)), b = Math.min(to, indexOf(e.trough));
      if (a < b) svg("rect", { x: x(a), y: y(1), width: x(b) - x(a), height: y(0) - y(1), fill: "var(--shade)" }, chart);
    }
    for (const p of [0, 0.5, 1]) {
      svg("line", { x1: M.left, x2: width - M.right, y1: y(p), y2: y(p), stroke: "var(--line)" }, chart);
      svg("text", { x: M.left - 8, y: y(p) + 4, "text-anchor": "end" }, chart, percent(p));
    }
    for (const [i, label] of ticks(from, to, width - M.left - M.right)) {
      if (x(i) < M.left + 20 || x(i) > width - 30) continue;
      svg("line", { x1: x(i), x2: x(i), y1: y(0), y2: y(0) + 5, stroke: "var(--line)" }, chart);
      svg("text", { x: x(i), y: height - 6, "text-anchor": "middle" }, chart, label);
    }
    const thin = to - from > 2000;
    for (const s of visible()) {
      let d = "";
      for (let i = from; i <= to; i++) d += `${i === from ? "M" : "L"}${x(i).toFixed(1)},${y(beliefs[s.id].crisis[i] / 1000).toFixed(1)}`;
      svg("path", { d, fill: "none", stroke: colour(s), "stroke-width": thin ? 0.8 : 1.6, "stroke-dasharray": thin ? "" : s.dash, "stroke-linejoin": "round" }, chart);
    }
    cursor = svg("line", { y1: y(1), y2: y(0), stroke: "var(--ink)", "stroke-width": 1.5 }, chart);
    moveCursor();
  }

  function moveCursor() {
    const x = scale.x(state.day);
    cursor.setAttribute("x1", x);
    cursor.setAttribute("x2", x);
  }

  function dayAt(event) {
    const box = chart.getBoundingClientRect();
    const share = (event.clientX - box.left - M.left) / (box.width - M.left - M.right);
    const { from, to } = state.period;
    return Math.round(from + Math.min(1, Math.max(0, share)) * (to - from));
  }

  chart.addEventListener("pointermove", (event) => {
    const i = dayAt(event);
    if (event.buttons) setDay(i, true);
    tip.replaceChildren(Object.assign(document.createElement("strong"), { textContent: longDate(dates[i]) }));
    for (const s of visible()) {
      const row = document.createElement("div");
      row.textContent = `${s.name}: ${percent(at(s, i)[2])}`;
      tip.append(row);
    }
    tip.hidden = false;
    const x = scale.x(i), right = x + 12 + tip.offsetWidth > scale.width;
    tip.style.left = `${Math.max(0, right ? x - 12 - tip.offsetWidth : x + 12)}px`;
  });
  chart.addEventListener("pointerleave", () => { tip.hidden = true; });
  chart.addEventListener("pointerdown", (event) => setDay(dayAt(event), true));

  // --- tables and controls -----------------------------------------------------------------
  function row(body, s, cells) {
    const tr = document.createElement("tr"), th = document.createElement("th"), key = document.createElement("span");
    th.scope = "row";
    key.className = "key";
    key.style.borderColor = colour(s);
    th.append(key, ` ${s.name}`);
    tr.append(th);
    for (const c of cells) tr.append(Object.assign(document.createElement("td"), { textContent: c }));
    body.append(tr);
  }

  function drawValues() {
    $("today").textContent = `Belief on ${longDate(dates[state.day])}`;
    $("values").replaceChildren();
    for (const s of SOURCES) row($("values"), s, at(s, state.day).map(percent));
  }

  function drawTiming() {
    const e = state.period.episode;
    $("timing").hidden = !e;
    if (!e) return;
    const recovered = e.price_recovery ? `; old high regained ${longDate(e.price_recovery)}` : "";
    $("episode").textContent = `Fell ${percent(e.drawdown)} from ${longDate(e.peak)} to ${longDate(e.trough)}${recovered}`;
    $("delays").replaceChildren();
    for (const s of SOURCES) {
      const t = e.timing[s.id];
      row($("delays"), s, [t.entry ?? "never", t.calm ?? "–"]);
    }
  }

  function setDay(i, byHand) {
    if (byHand) stop();
    state.day = i;
    $("slider").value = i;
    $("slider").setAttribute("aria-valuetext", longDate(dates[i]));
    $("date").textContent = longDate(dates[i]);
    drawSimplex();
    drawValues();
    if (cursor) moveCursor();
  }

  function setPeriod(period, day) {
    stop();
    state.period = period;
    for (const b of $("episodes").children) b.setAttribute("aria-pressed", b.textContent === period.label);
    $("slider").min = period.from;
    $("slider").max = period.to;
    state.day = day;
    drawChart();
    drawTiming();
    setDay(day);
  }

  function stop() {
    cancelAnimationFrame(state.timer);
    state.timer = 0;
    $("play").textContent = "Play";
  }

  function play() {
    if (state.day >= state.period.to) setDay(state.period.from);
    $("play").textContent = "Pause";
    let last = performance.now(), due = 0;
    const step = (now) => {
      due += ((now - last) / 1000) * +$("speed").value;
      last = now;
      const days = Math.floor(due);
      if (days > 0) {
        due -= days;
        setDay(Math.min(state.period.to, state.day + days));
      }
      if (state.day >= state.period.to) stop();
      else state.timer = requestAnimationFrame(step);
    };
    state.timer = requestAnimationFrame(step);
  }

  for (const p of periods) {
    const b = Object.assign(document.createElement("button"), { type: "button", textContent: p.label });
    b.addEventListener("click", () => setPeriod(p, p.start));
    $("episodes").append(b);
  }
  for (const s of SOURCES) {
    const label = document.createElement("label"), box = document.createElement("input"), key = document.createElement("span");
    Object.assign(box, { type: "checkbox", checked: s.shown });
    key.className = "key";
    key.style.borderColor = colour(s);
    box.addEventListener("change", () => { s.shown = box.checked; drawChart(); drawSimplex(); });
    label.append(box, key, s.name);
    $("sources").append(label);
  }
  $("slider").addEventListener("input", (event) => setDay(+event.target.value, true));
  $("play").addEventListener("click", () => (state.timer ? stop() : play()));
  new ResizeObserver(drawChart).observe(chart.parentElement);
  setPeriod(state.period, state.day);
})();
