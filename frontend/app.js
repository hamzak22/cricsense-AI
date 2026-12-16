// CricSense web page. No framework and no build step: each section below reads its form,
// calls one or two API endpoints with fetch(), and draws the answer.

// ------------------------------------------------------------------ helpers
const $ = (sel, root = document) => root.querySelector(sel);

/** Build an element. Children are added as text or nodes, never as HTML, so a typed
 *  player name can't inject markup. */
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(node.style, v);
    else if (v === true) node.setAttribute(k, "");
    else if (v !== false && v != null) node.setAttribute(k, v);
  }
  node.append(...children.flat().filter((c) => c != null && c !== false));
  return node;
}
function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const overs = (balls) => `${Math.floor(balls / 6)}.${balls % 6}`;

/** Call the API; on failure throw an Error with a readable message. */
async function api(path, options) {
  let res;
  try {
    res = await fetch(path, options);
  } catch {
    throw new Error("Can’t reach the server. Check that the API is running, then try again.");
  }
  const body = await res.json().catch(() => null);
  if (res.ok) return body;
  const d = body?.detail;
  throw new Error(Array.isArray(d)
    ? d.map((e) => e.msg.replace(/^Value error, /, "")).join(". ")
    : d || `The server returned an error (${res.status}).`);
}
const post = (path, data) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
});

function showError(id, err) {
  const box = $(id);
  box.hidden = !err;
  box.textContent = err ? err.message : "";
}

/** Wait for a pause in the input, and drop answers that arrive after a newer request. */
function live(run, errorId, ms = 150) {
  let timer, latest = 0;
  return () => {
    clearTimeout(timer);
    const mine = ++latest;
    timer = setTimeout(async () => {
      try {
        const draw = await run();
        if (mine === latest) { showError(errorId); draw?.(); }
      } catch (e) {
        if (mine === latest) showError(errorId, e);
      }
    }, ms);
  };
}

/** Redraw a chart whenever its box changes width (also when its tab becomes visible). */
const charts = new Map();
const resizer = new ResizeObserver((entries) => {
  for (const { target, contentRect } of entries) {
    const c = charts.get(target);
    if (c && contentRect.width && contentRect.width !== c.width) {
      c.width = contentRect.width;
      c.draw(target, c.width);
    }
  }
});
function chart(box, draw) {
  const width = box.clientWidth;
  charts.set(box, { draw, width });
  resizer.observe(box);
  if (width) draw(box, width);
}

/** Tooltip + highlight shared by both charts. `bands` are invisible full-height targets. */
function hoverLayer(box, root, bands) {
  const tip = el("div", { class: "tip", hidden: true });
  const line = svg("line", { stroke: "#546461", visibility: "hidden" });
  root.append(line);
  for (const b of bands) {
    const hit = svg("rect", { x: b.x, y: b.top, width: b.w, height: b.h, fill: "transparent" });
    hit.addEventListener("pointerenter", () => {
      tip.textContent = b.text;
      tip.hidden = false;
      const half = tip.offsetWidth / 2;
      tip.style.left = `${Math.min(Math.max(b.cx, half), box.clientWidth - half)}px`;
      tip.style.top = `${b.cy - 10}px`;
      if (b.crosshair) {
        for (const [k, v] of Object.entries({ x1: b.cx, x2: b.cx, y1: b.top, y2: b.top + b.h,
          visibility: "visible" })) line.setAttribute(k, v);
      }
    });
    root.append(hit);
  }
  root.addEventListener("pointerleave", () => {
    tip.hidden = true;
    line.setAttribute("visibility", "hidden");
  });
  box.replaceChildren(root, tip);
}

function table(headers, rows) {       // a header starting with "#" is a number column
  const cls = headers.map((h) => (h.startsWith("#") ? "num" : null));
  return el("table", {},
    el("thead", {}, el("tr", {}, headers.map((h, i) =>
      el("th", { class: cls[i], scope: "col" }, h.replace("#", ""))))),
    el("tbody", {}, rows.map((r) => el("tr", {}, r.map((c, i) =>
      el("td", { class: cls[i] }, c))))));
}
const fill = (select, items, selected) => select.replaceChildren(
  ...items.map((i) => {
    const [value, label] = Array.isArray(i) ? i : [i, i];
    return el("option", { value, selected: value === selected }, label);
  }));

let meta = { venues: [], teams: [], matchup_pairs: {} };

// ------------------------------------------------------------------ live chase
const chase = { target: 181, score: 120, wickets: 4, balls_bowled: 90 };

function tiles(id, text) {
  $(id).replaceChildren(...[...text].map((c) => el(/[0-9]/.test(c) ? "b" : "span", {}, c)));
}

function drawChaseInputs() {
  for (const row of document.querySelectorAll(".slider")) {
    const key = row.dataset.key, input = $("input", row);
    // A winning hit can pass the target by five runs at most.
    if (key === "score") input.max = chase.target + 5;
    chase[key] = Math.min(chase[key], Number(input.max));
    input.value = chase[key];
    const shown = key === "balls_bowled" ? overs(chase[key]) : String(chase[key]);
    $("output", row).textContent = shown;
    input.setAttribute("aria-valuetext", shown);
  }
  tiles("#b-score", `${chase.score}/${chase.wickets}`);
  tiles("#b-overs", overs(chase.balls_bowled));
  tiles("#b-target", String(chase.target));
}

const NEXT_BALL = [["Dot ball", 0, 0], ["Single", 1, 0], ["Four", 4, 0], ["Six", 6, 0],
  ["Wicket", 0, 1]];

const updateChase = live(async () => {
  const state = { ...chase, venue: $("#c-venue").value || undefined };
  const ask = (s) => post("/predict/win-probability", s);
  const now = await ask(state);
  const after = now.decided ? [] : await Promise.all(NEXT_BALL.map(([, runs, wkt]) => ask({
    ...state, score: state.score + runs, wickets: state.wickets + wkt,
    balls_bowled: state.balls_bowled + 1,
  })));

  return () => {
    const p = now.win_probability;
    // Don't round a live match up to certainty.
    const shown = now.decided ? pct(p) : p > 0.99 ? ">99%" : p < 0.01 ? "<1%" : pct(p);
    tiles("#b-win", shown);
    $("#b-split i").style.width = pct(p, 1);
    $("#b-note").textContent = now.decided
      ? (p === 1 ? "Target reached. The chase is won."
        : p === 0 ? "The chase is over. The defending side wins." : "Scores are level. It goes to a tie-break.")
      : `Need ${plural(now.runs_needed, "run")} from ${plural(now.balls_left, "ball")}, `
        + `${now.required_run_rate.toFixed(1)} an over.`;

    const deltas = after.map((a) => (a.win_probability - p) * 100);
    const scale = Math.max(5, ...deltas.map(Math.abs));
    $("#next-ball").replaceChildren(...(now.decided
      ? [el("p", {}, "The result is settled, so there is no next ball. Move the sliders to a live situation.")]
      : NEXT_BALL.map(([name], i) => {
        const d = deltas[i];
        return el("div", { class: "delta" }, el("span", {}, name),
          el("div", { class: "track" }, el("i", { class: d >= 0 ? "up" : "down",
            style: { width: `${Math.abs(d) / scale * 100}%` } })),
          el("span", { class: "num" }, `${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(1)}`));
      })));
  };
}, "#chase-error");

$("#chase-form").addEventListener("input", (e) => {
  const key = e.target.closest(".slider")?.dataset.key;
  if (key) chase[key] = Number(e.target.value);
  drawChaseInputs();
  updateChase();
});
$("#chase-form").addEventListener("submit", (e) => e.preventDefault());

function drawWorm(box, W, points) {
  const H = 260, L = 44, R = 52, T = 12, B = 40;
  const x = (over) => L + (over - 1) / 19 * (W - L - R);
  const y = (p) => T + (1 - p) * (H - T - B);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img",
    "aria-label": "Chasing side’s win probability after each over" });
  for (const p of [0, 0.25, 0.5, 0.75, 1]) {
    root.append(svg("line", { x1: L, x2: W - R, y1: y(p), y2: y(p),
      stroke: p === 0.5 ? "#9babab" : "#d3dcdd" }),
    svg("text", { x: L - 8, y: y(p) + 4, "text-anchor": "end" }, pct(p)));
  }
  for (const o of [1, 5, 10, 15, 20]) {
    root.append(svg("text", { x: x(o), y: H - B + 18, "text-anchor": "middle" }, o));
  }
  root.append(svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, "Over"));
  root.append(svg("path", { d: points.map((q, i) => `${i ? "L" : "M"}${x(q.over)},${y(q.p)}`).join(""),
    fill: "none", stroke: "#1f6fb5", "stroke-width": 2, "stroke-linejoin": "round" }));
  const last = points.at(-1);
  root.append(svg("circle", { cx: x(last.over), cy: y(last.p), r: 5, fill: "#1f6fb5",
    stroke: "#fff", "stroke-width": 2 }),
  svg("text", { x: x(last.over) + 9, y: y(last.p) + 5, class: "strong" }, pct(last.p)));
  const step = (W - L - R) / 19;
  hoverLayer(box, root, points.map((q) => ({ x: x(q.over) - step / 2, w: step, top: T, h: H - T - B,
    cx: x(q.over), cy: y(q.p), crosshair: true,
    text: `Over ${q.over}: ${pct(q.p)}, needed ${q.runs_needed} with ${plural(q.wickets_left, "wicket")} left` })));
}

async function analyseMatch(file) {
  const form = new FormData();
  form.append("file", file, file.name || "match.json");
  $("#match-result").hidden = true;
  try {
    const m = await api("/upload/match", { method: "POST", body: form });
    const points = m.win_prob_by_over;
    showError("#match-error");
    $("#match-title").textContent = `${m.chasing_team} chasing ${m.target}`;
    $("#match-sub").textContent = `${m.teams.join(" v ")}, ${m.venue}, ${m.date}. `
      + `${m.actual_winner ? `${m.actual_winner} won.` : "No winner recorded."} `
      + `The line shows ${m.chasing_team}’s chance of winning late in each over.`;
    $("#match-result").hidden = false;
    chart($("#match-chart"), (box, w) => drawWorm(box, w, points));
    $("#match-table").replaceChildren(table(["#Over", "#Win chance", "#Runs needed", "#Wickets left"],
      points.map((q) => [q.over, pct(q.p), q.runs_needed, q.wickets_left])));
  } catch (e) {
    showError("#match-error", e);
  }
}
$("#match-file").addEventListener("change", (e) => {
  if (e.target.files[0]) analyseMatch(e.target.files[0]);
  e.target.value = "";                 // so the same file can be chosen again
});
$("#match-sample").addEventListener("click", async () => {
  try {
    const res = await fetch("samples/match.json");
    if (!res.ok) throw new Error("The sample match is missing from the server.");
    await analyseMatch(await res.blob());
  } catch (e) {
    showError("#match-error", e);
  }
});

// ------------------------------------------------------------------ innings projection
const START = [8, 6, 11, 4, 9, 12, 6, 8, 7, 12];
$("#overs").append(...Array.from({ length: 20 }, (_, i) => el("label", {}, String(i + 1),
  el("input", { type: "number", min: 0, max: 40, inputmode: "numeric", value: START[i],
    "aria-label": `Runs in over ${i + 1}` }))));

function readInnings() {
  const cells = [...document.querySelectorAll("#overs input")];
  const values = cells.map((c) => c.value.trim());
  const runs = values.slice(0, values.findLastIndex((v) => v !== "") + 1);
  const gap = runs.indexOf("");
  if (gap >= 0) throw new Error(`Over ${gap + 1} is blank. Enter its runs, or clear the overs after it.`);
  const bad = runs.findIndex((v) => !/^\d+$/.test(v) || Number(v) > 40);
  if (bad >= 0) throw new Error(`Over ${bad + 1} needs a whole number from 0 to 40.`);
  const wickets = $("#i-wickets").value, last3 = $("#i-wkts3").value;
  for (const w of [wickets, last3]) {
    if (!/^\d+$/.test(w) || Number(w) > 10) throw new Error("Wickets must be a whole number from 0 to 10.");
  }
  if (Number(last3) > Number(wickets)) {
    throw new Error("Wickets in the last 3 overs can’t be more than the wickets lost.");
  }
  return { runs: runs.map(Number), wickets: Number(wickets), last3: Number(last3) };
}

function drawRange(box, W, r, soFar) {
  const H = 104, L = 8, R = 8, mid = 48;
  const marks = [r.low, r.high, r.projected_total, r.heuristic_total, soFar];
  const lo = Math.max(0, Math.floor((Math.min(...marks) - 10) / 20) * 20);
  const hi = Math.ceil((Math.max(...marks) + 10) / 20) * 20;
  const x = (v) => L + (v - lo) / (hi - lo) * (W - L - R);
  const inside = (v) => Math.min(Math.max(x(v), 70), W - 70);      // keep labels in the box
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img",
    "aria-label": `Likely range ${Math.round(r.low)} to ${Math.round(r.high)}, projection `
      + `${Math.round(r.projected_total)}, current run rate gives ${Math.round(r.heuristic_total)}` });
  root.append(
    svg("line", { x1: L, x2: W - R, y1: mid, y2: mid, stroke: "#d3dcdd" }),
    svg("rect", { x: x(r.low), y: mid - 9, width: x(r.high) - x(r.low), height: 18, rx: 4, fill: "#cfe1f2" }),
    svg("line", { x1: x(r.projected_total), x2: x(r.projected_total), y1: mid - 15, y2: mid + 15,
      stroke: "#1f6fb5", "stroke-width": 4 }),
    svg("circle", { cx: x(r.heuristic_total), cy: mid, r: 6, fill: "#b5304a", stroke: "#fff",
      "stroke-width": 2 }),
    svg("text", { x: inside(r.projected_total), y: 22, "text-anchor": "middle", class: "strong" },
      `Model: ${Math.round(r.projected_total)}`),
    svg("text", { x: inside(r.heuristic_total), y: mid + 34, "text-anchor": "middle" },
      `Current run rate: ${Math.round(r.heuristic_total)}`),
    svg("text", { x: L, y: H - 2 }, lo), svg("text", { x: W - R, y: H - 2, "text-anchor": "end" }, hi));
  box.replaceChildren(root);
}

function drawForecast(box, W, actual, forecast) {
  const H = 250, L = 32, R = 4, T = 22, B = 40;
  const all = [...actual, ...forecast];
  const top = Math.max(12, Math.ceil(Math.max(...all) / 4) * 4);
  const step = (W - L - R) / 20, bw = Math.min(step - 3, 30);
  const y = (v) => T + (1 - v / top) * (H - T - B);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img",
    "aria-label": "Runs in each over: entered overs, then forecast overs" });
  for (let v = 0; v <= top; v += 4) {
    root.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "#d3dcdd" }),
      svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, v));
  }
  const bands = all.map((v, i) => {
    const cx = L + step * (i + 0.5), done = i < actual.length;
    const x0 = cx - bw / 2, x1 = cx + bw / 2, yt = y(v), yb = y(0), r = Math.min(4, yb - yt);
    root.append(svg("path", { d: `M${x0},${yb}V${yt + r}Q${x0},${yt} ${x0 + r},${yt}H${x1 - r}Q${x1},${yt} ${x1},${yt + r}V${yb}Z`,
      fill: done ? "#1f6fb5" : "#cfe1f2", stroke: "#1f6fb5" }));
    if (W > 600 || (i + 1) % 5 === 0 || i === 0) {
      root.append(svg("text", { x: cx, y: H - B + 18, "text-anchor": "middle" }, i + 1));
    }
    return { x: cx - step / 2, w: step, top: T, h: H - T - B, cx, cy: yt,
      text: `Over ${i + 1}: ${done ? v : `${v.toFixed(1)} forecast`}` };
  });
  root.append(svg("text", { x: (L + W) / 2, y: H - 4, "text-anchor": "middle" }, "Over"));
  hoverLayer(box, root, bands);
}

const updateInnings = live(async () => {
  const { runs, wickets, last3 } = readInnings();
  const n = runs.length, total = runs.reduce((a, b) => a + b, 0);
  const score = n ? await post("/predict/final-score", {
    overs_done: n, runs: total, wickets, wkts_last3: last3,
    runs_last3: runs.slice(-3).reduce((a, b) => a + b, 0),
    venue: $("#i-venue").value || undefined,
  }) : null;
  const canForecast = n >= 3 && n <= 19 && wickets < 10;
  const next = canForecast
    ? await post("/predict/next-overs", { runs_per_over: runs, wickets, innings: 1 }) : null;

  return () => {
    const box = $("#projection");
    if (!score) {
      box.replaceChildren(el("p", {}, "Enter at least one over to see a projection."));
    } else if (score.decided || score.low == null) {
      box.replaceChildren(el("p", { class: "headline" }, String(Math.round(score.projected_total))),
        el("p", {}, score.decided ? "The innings is over, so this is the final total." : `${total}/${wickets} after ${plural(n, "over")}.`));
    } else {
      const range = el("div", { class: "chart" });
      box.replaceChildren(el("p", { class: "headline" }, String(Math.round(score.projected_total))),
        el("p", {}, `${total}/${wickets} after ${plural(n, "over")}. The final total should land between `
          + `${Math.round(score.low)} and ${Math.round(score.high)} about 8 times in 10.`), range);
      chart(range, (b, w) => drawRange(b, w, score, total));
    }

    $("#forecast-details").hidden = !next;
    const fc = $("#forecast-chart");
    charts.delete(fc);
    if (!next) {
      fc.replaceChildren();
      $("#forecast-note").textContent = n >= 20 || wickets >= 10
        ? "The innings is over, so there is nothing left to forecast."
        : "Enter at least 3 overs to see a forecast.";
      return;
    }
    $("#forecast-note").textContent = `A separate model forecasts each remaining over, adding up to `
      + `${Math.round(next.projected_total)}. Expect it to differ from the projected total above. `
      + "It shows the average pattern, so real overs will vary much more.";
    const key = (bg, text) => el("span", {}, el("i", { style: { background: bg } }), text);
    const plot = el("div", { class: "chart" });
    fc.replaceChildren(el("div", { class: "legend" }, key("#1f6fb5", "Entered"), key("#cfe1f2", "Forecast")), plot);
    chart(plot, (b, w) => drawForecast(b, w, next.actual, next.forecast));
    $("#forecast-table").replaceChildren(table(["#Over", "Type", "#Runs"], [
      ...next.actual.map((v, i) => [i + 1, "Entered", v]),
      ...next.forecast.map((v, i) => [n + i + 1, "Forecast", v.toFixed(1)])]));
  };
}, "#innings-error", 250);

$("#innings-form").addEventListener("input", updateInnings);
$("#innings-form").addEventListener("submit", (e) => e.preventDefault());
$("#overs-clear").addEventListener("click", () => {
  document.querySelectorAll("#overs input").forEach((c) => { c.value = ""; });
  $("#i-wickets").value = $("#i-wkts3").value = 0;
  updateInnings();
  $("#overs input").focus();
});

// ------------------------------------------------------------------ fantasy XI
const MIN = 11, MAX = 16;
const sides = {};                      // "1" / "2" -> { team, players: [{ name, on }] }

function setTeam(side, name) {
  const squad = meta.teams.find((t) => t.name === name)?.squad ?? [];
  sides[side] = { team: name, players: squad.map((p, i) => ({ name: p, on: i < MIN })) };
}

function drawSquad(side) {
  const s = sides[side], other = sides[side === "1" ? "2" : "1"];
  const box = $(`.squad[data-side="${side}"]`);
  const info = meta.teams.find((t) => t.name === s.team);
  const count = el("p", { role: "status" });
  const drawCount = () => {
    const n = s.players.filter((p) => p.on).length, ok = n >= MIN && n <= MAX;
    count.className = ok ? "count" : "count bad";
    count.textContent = ok ? `${n} selected` : `${n} selected. Choose ${MIN} to ${MAX}.`;
  };
  const select = el("select", { "aria-label": `Team ${side}`,
    onchange: (e) => { setTeam(side, e.target.value); drawSquad("1"); drawSquad("2");
      $(`.squad[data-side="${side}"] select`).focus(); } },
  meta.teams.map((t) => el("option", { value: t.name, selected: t.name === s.team,
    disabled: t.name === other.team }, t.name)));
  const input = el("input", { type: "text", "aria-label": `Add a player to ${s.team}`,
    placeholder: "Add another player", maxlength: 60 });
  const add = () => {
    const name = input.value.trim();
    if (!name) return;
    const found = s.players.find((p) => p.name.toLowerCase() === name.toLowerCase());
    if (found) found.on = true; else s.players.push({ name, on: true });
    drawSquad(side);
    $(`.squad[data-side="${side}"] .add input`).focus();
  };
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); add(); } });

  box.replaceChildren(el("label", { class: "field" }, `Team ${side}`, select), count,
    el("div", { class: "list" }, s.players.map((p) => el("label", {},
      el("input", { type: "checkbox", checked: p.on,
        onchange: (e) => { p.on = e.target.checked; drawCount(); } }), p.name))),
    el("div", { class: "add" }, input, el("button", { type: "button", class: "button quiet", onclick: add }, "Add")),
    info ? el("p", { class: "hint", style: { margin: "12px 0 0" } },
      `Last seen in the ${info.season} season. Most recent players are listed first.`) : null);
  drawCount();
}

$("#fantasy-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!sides[1] || !sides[2]) return;
  const button = $("button[type=submit]", e.target), box = $("#xi");
  const picked = (s) => sides[s].players.filter((p) => p.on).map((p) => p.name);
  button.disabled = true;
  box.hidden = true;
  try {
    for (const s of ["1", "2"]) {
      const n = picked(s).length;
      if (n < MIN || n > MAX) throw new Error(`${sides[s].team} has ${n} players selected. Choose ${MIN} to ${MAX}.`);
    }
    const r = await post("/recommend/fantasy-xi", { venue: $("#f-venue").value,
      team1: sides[1].team, team2: sides[2].team, squad1: picked("1"), squad2: picked("2") });
    showError("#fantasy-error");
    const role = (p) => [p.bat_role, p.bowl_role].filter((x) => x && x !== "None").join(", ") || "No role yet";
    const rows = [...r.xi].sort((a, b) => b.predicted_points - a.predicted_points).map((p) => [
      el("span", {}, p.name, p.captain && el("span", { class: "badge" }, "Captain ×2"),
        p.vice_captain && el("span", { class: "badge" }, "Vice-captain ×1.5"),
        !p.known_player && el("span", { class: "new" }, "No history, so an average score is assumed")),
      p.team, role(p), p.predicted_points.toFixed(1)]);
    box.replaceChildren(el("h2", {}, "Your XI"),
      el("p", {}, `${Math.round(r.predicted_total)} points expected, including the captain and vice-captain bonuses.`),
      el("div", { class: "scroll" }, table(["Player", "Team", "Role", "#Expected points"], rows)));
    box.hidden = false;
    box.scrollIntoView({ block: "nearest" });
  } catch (err) {
    showError("#fantasy-error", err);
  } finally {
    button.disabled = false;
  }
});

// ------------------------------------------------------------------ players
const ROLES = {       // plain descriptions of the clusters (reports/role_centroids.csv)
  "Anchor": "Starts early and scores at a steadier rate than the other groups.",
  "Opener": "Faces the new ball, bats longest and finds the boundary most often.",
  "Middle Order": "Comes in around the ninth over and plays the fewest dot balls.",
  "Lower-order Finisher": "Arrives late, faces few balls and bats mostly in the death overs.",
  "Strike Pacer": "Bowls the powerplay and the death, and takes wickets most often.",
  "Middle-overs Controller": "Bowls the middle overs and concedes the fewest runs.",
  "Support Seamer": "Bowls mostly in the middle and at the death, and goes for more runs.",
  "Change Bowler": "Fills in during the middle overs and takes fewer wickets.",
};
const one = (v) => v.toFixed(1), whole = (v) => v.toFixed(0), share = (v) => pct(v);
const STATS = {
  batting: [["balls", "Balls faced", whole], ["strike_rate", "Strike rate", one], ["average", "Average", one],
    ["boundary_pct", "Balls hit for a boundary", share], ["dot_pct", "Dot balls", share]],
  bowling: [["balls", "Balls bowled", whole], ["economy", "Runs per over", one], ["bowling_sr", "Balls per wicket", one],
    ["dot_pct", "Dot balls", share], ["boundary_pct", "Balls hit for a boundary", share]],
};
const PHASES = [["pp_share", "Share of balls in the powerplay"], ["middle_share", "Share in the middle overs"], ["death_share", "Share in the death overs"]];

let playerRequest = 0;
async function showPlayer(name) {
  const mine = ++playerRequest;
  try {
    const p = await api(`/players/${encodeURIComponent(name)}/role`);
    if (mine !== playerRequest) return;
    showError("#players-error");
    const part = (kind, title) => {
      const s = p[kind];
      if (!s) {
        return el("div", { class: "panel" }, el("h2", {}, title),
          el("p", {}, `Not enough ${kind} in the data to give a role.`));
      }
      const rows = [...STATS[kind], ...PHASES.map(([k, l]) => [k, l, share])].filter(([k]) => s[k] != null);
      return el("div", { class: "panel" }, el("h2", {}, title), el("p", { class: "role" }, s.role),
        el("p", { style: { margin: "4px 0 0" } }, ROLES[s.role] ?? ""),
        el("dl", { class: "stats" }, rows.flatMap(([k, label, f]) => [el("dt", {}, label), el("dd", {}, f(s[k]))])));
    };
    $("#p-card").replaceChildren(el("h2", {}, p.name),
      el("div", { class: "cols" }, part("batting", "Batting"), part("bowling", "Bowling")));
    document.querySelectorAll("#players .chips button").forEach((b) =>
      b.setAttribute("aria-pressed", b.textContent === p.name));
  } catch (e) {
    if (mine === playerRequest) showError("#players-error", e);
  }
}
const chip = (name) => el("button", { type: "button", "aria-pressed": "false", onclick: async () => {
  await showPlayer(name);
  $("#p-card").scrollIntoView({ block: "nearest" });
} }, name);

const searchPlayers = live(async () => {
  const q = $("#p-search").value.trim();
  const hits = q.length < 2 ? [] : await api(`/players/search?limit=8&q=${encodeURIComponent(q)}`);
  return () => {
    $("#p-hits").replaceChildren(...(q.length >= 2 && !hits.length
      ? [el("p", { style: { margin: 0 } }, `No player matches “${q}”. Try a surname.`)] : hits.map(chip)));
    if (hits.length) showPlayer(hits[0]);
  };
}, "#players-error", 250);
$("#p-search").addEventListener("input", searchPlayers);

let byRole = {};
function drawRole() {
  const [kind, role] = $("#p-role").value.split("|");
  const names = (byRole[kind] ?? []).filter((p) => p.role === role).map((p) => p.name).sort();
  $("#p-role-note").textContent = `${ROLES[role] ?? ""} ${plural(names.length, "player")}.`;
  $("#p-role-note").style.margin = "12px 0";
  $("#p-role-list").replaceChildren(...names.map(chip));
}
$("#p-role").addEventListener("change", drawRole);

async function loadRoles() {
  const [bat, bowl] = await Promise.all(["bat", "bowl"].map((k) => api(`/players/roles?kind=${k}`)));
  byRole = { bat: bat.players, bowl: bowl.players };
  const group = (label, kind, r) => el("optgroup", { label },
    Object.keys(r.counts).sort().map((n) => el("option", { value: `${kind}|${n}` }, n)));
  $("#p-role").replaceChildren(group("Batting", "bat", bat), group("Bowling", "bowl", bowl));
  drawRole();
  for (const [id, r] of [["#r-bat", bat], ["#r-bowl", bowl]]) {
    fill($(id), [["", "Any"], ...Object.keys(r.counts).sort()]);
  }
}

// ------------------------------------------------------------------ matchups
const updateH2H = live(async () => {
  const batter = $("#m-batter").value, bowler = $("#m-bowler").value;
  if (!batter || !bowler) return null;
  const h = await api(`/matchups/head-to-head?${new URLSearchParams({ batter, bowler })}`);
  return () => {
    const outs = h.dismissals ? `${h.bowler} has dismissed ${h.batter} ${h.dismissals === 1 ? "once" : `${h.dismissals} times`}`
      : `${h.bowler} has never dismissed ${h.batter}`;
    $("#h2h").replaceChildren(el("p", { style: { marginTop: 0 } }, `${outs} in ${h.balls} balls.`),
      el("dl", { class: "stats" }, [["Runs scored", h.runs], ["Strike rate", one(h.strike_rate)],
        ["Dot balls", h.dots], ["Boundaries", h.boundaries]]
        .filter(([, v]) => v != null).flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, String(v))])));
  };
}, "#matchups-error", 0);
function fillBowlers(selected) {
  fill($("#m-bowler"), meta.matchup_pairs[$("#m-batter").value] ?? [], selected);
  updateH2H();
}
$("#m-batter").addEventListener("change", () => fillBowlers());
$("#m-bowler").addEventListener("change", updateH2H);

const OUTCOME = { wicket: "a wicket", six: "a six", four: "a four", dot: "a dot ball",
  runs_1_3: "1 to 3 runs", extra: "an extra" };
const PHASE = { powerplay: "in the powerplay", middle: "in the middle overs", death: "in the death overs" };
const an = (role) => `${/^[AEIOU]/.test(role) ? "an" : "a"} ${role}${role === "Middle Order" ? " batter" : ""}`;

function ruleSentence(r) {
  const c = Object.fromEntries(r.antecedents.map((a) => a.split("=")));
  const who = c.bat_role && c.bowl_role ? `${an(c.bat_role)} faces ${an(c.bowl_role)}`
    : c.bat_role ? `${an(c.bat_role)} is at the crease` : c.bowl_role ? `${an(c.bowl_role)} is bowling` : "";
  const when = PHASE[c.phase] ?? "";
  const lead = who ? `When ${who}${when && ` ${when}`}` : when.replace(/^i/, "I");
  const outcome = OUTCOME[r.consequents[0].split("=")[1]];
  return `${lead}, ${outcome} is ${r.lift.toFixed(2)} times as likely as usual.`;
}

const updateRules = live(async () => {
  const q = new URLSearchParams({ limit: 8 });
  for (const [k, id] of [["outcome", "#r-outcome"], ["phase", "#r-phase"], ["bat_role", "#r-bat"], ["bowl_role", "#r-bowl"]]) {
    if ($(id).value) q.set(k, $(id).value);
  }
  const { rules } = await api(`/matchups/rules?${q}`);
  return () => {
    const top = Math.max(...rules.map((r) => Math.max(r.confidence, r.confidence / r.lift)));
    const bar = (label, v, cls = "") => el("div", { class: `bar ${cls}` }, el("span", {}, label),
      el("div", {}, el("i", { style: { width: `${v / top * 80}%` } }), el("span", {}, pct(v, 1))));
    $("#rules").replaceChildren(...(rules.length ? rules.map((r) => el("div", { class: "rule" },
      el("p", {}, ruleSentence(r)), bar("This situation", r.confidence),
      bar("All balls", r.confidence / r.lift, "base")))
      : [el("p", {}, "No strong pattern for this combination. Set one of the filters to Any.")]));
  };
}, "#matchups-error", 0);
$("#rule-filters").addEventListener("change", updateRules);

// ------------------------------------------------------------------ models footer
const MODEL_INFO = {
  win_prob: ["Live chase", (m) => `Picks the winner in ${pct(m.accuracy)} of test situations (AUC ${m.roc_auc.toFixed(2)})`],
  final_score: ["Projected total", (m) => `Off by ${m.mae.toFixed(1)} runs on average; run-rate estimate is off by ${m.heuristic_mae.toFixed(1)}`],
  timeseries: ["Over by over forecast", (m) => `Off by ${m.mae.toFixed(1)} runs an over on average`],
  recommender: ["Fantasy XI", (m) => `Captures ${pct(m.points_captured)} of the points available to the best XI`],
  clustering: ["Player roles", (m) => `Silhouette ${m.bat_silhouette.toFixed(2)} batting, ${m.bowl_silhouette.toFixed(2)} bowling`],
  association: ["Matchup patterns", (m) => `${m.n_rules} patterns found`],
};
async function loadModels() {
  const models = await api("/models");
  $("#models").replaceChildren(table(["Used for", "Model", "Test result", "Version"],
    Object.entries(MODEL_INFO).filter(([t]) => models[t]).map(([t, [name, describe]]) => {
      let result = "Not recorded";
      try { result = describe(models[t].metrics); } catch { /* a metric is missing */ }
      return [name, models[t].model_name, result, models[t].version];
    })));
}

// ------------------------------------------------------------------ navigation and start
function route() {
  const views = [...document.querySelectorAll(".view")];
  const current = views.find((v) => `#${v.id}` === location.hash) ?? views[0];
  views.forEach((v) => { v.hidden = v !== current; });
  document.querySelectorAll("nav a").forEach((a) => {
    if (a.hash === `#${current.id}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  document.title = `${$(`nav a[href="#${current.id}"]`).textContent} | CricSense`;
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
route();
drawChaseInputs();

async function start() {
  meta = await api("/meta");
  document.querySelectorAll(".venues").forEach((s) => fill(s, meta.venues, "Gaddafi Stadium, Lahore"));
  updateChase();
  updateInnings();
  if (meta.teams.length >= 2) {
    const names = meta.teams.map((t) => t.name);
    const pick = (want, not) => (names.includes(want) ? want : names.find((n) => n !== not));
    const first = pick("Lahore Qalandars");
    setTeam("1", first);
    setTeam("2", pick("Karachi Kings", first));
    drawSquad("1");
    drawSquad("2");
  } else {
    showError("#fantasy-error", new Error("The fantasy model isn’t loaded, so no squads are available."));
  }
  const batters = Object.keys(meta.matchup_pairs).sort();
  fill($("#m-batter"), batters, "Babar Azam");
  fillBowlers("Hasan Ali");
  updateRules();
  const results = await Promise.allSettled([loadRoles(), loadModels()]);
  if (results[0].status === "rejected") showError("#players-error", results[0].reason);
  if (byRole.bat) showPlayer("Babar Azam");
}
start().catch((e) => showError("#page-error", e));
