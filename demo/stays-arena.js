// Stays Arena: replay agents on the Stays RL environment, or play it yourself. Uses stays-env.js (the same tools,
// prices and verifier as scripts/stays_env.py) on worlds generated in Python (stays-tasks.json).
(function () {
  "use strict";
  const S = window.Stays;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const ICON = { cheapest: "💸", quote: "🧾", rebook: "🔁", budget: "⭐" };
  const TYPE_NAME = { cheapest: "cheapest stay", quote: "price check", rebook: "rebook cheaper", budget: "best under budget" };

  let WORLDS = [], AGENTS = {}, AGENT_ORDER = [];
  const st = { mode: "watch", world: null, agent: "expert", sample: 0, step: 0, timer: null, filter: "", env: null, finished: false };

  // ------------------------------------------------------------------------ data
  function stayOf(w) {
    const m = /(\d+) nights? from (Jun \d+) for (\d+) guests?/.exec(w.goal);
    return m ? { nights: +m[1], day: S.parseDay(m[2]), dayText: m[2], guests: +m[3] } : null;
  }
  function addAgent(key, label, note, episodes) {
    if (!AGENTS[key]) AGENT_ORDER.push(key);
    AGENTS[key] = { label, note, eps: {} };
    for (const e of episodes) (AGENTS[key].eps[e.seed] = AGENTS[key].eps[e.seed] || []).push(e);
  }
  function episodesFromWorlds(field) {
    return WORLDS.map((w) => ({ seed: w.seed, calls: w[field], final: "" }));
  }
  function fromRollouts(list) {               // run_episode() output: trace [{tool, args, result}]
    return (list || []).filter((e) => WORLDS[e.seed]).map((e) => ({ seed: e.seed, calls: e.trace.map((t) => ({ tool: t.tool, args: t.args })), final: e.final || "" }));
  }
  function replay(world, calls, upto) {
    const env = new S.StaysEnv(world);
    for (const c of calls.slice(0, upto)) env.call(c.tool, c.args);
    return env;
  }

  // ------------------------------------------------------------------------ task strip
  function renderTasks() {
    const types = ["", "cheapest", "quote", "rebook", "budget"];
    const filt = `<select class="filter" id="type-filter" aria-label="Task type">${types.map((t) =>
      `<option value="${t}"${t === st.filter ? " selected" : ""}>${t ? ICON[t] + " " + TYPE_NAME[t] : "all task types"}</option>`).join("")}</select>`;
    const chips = WORLDS.filter((w) => !st.filter || w.type === st.filter).map((w) =>
      `<button type="button" class="chip" data-seed="${w.seed}" aria-pressed="${st.world && st.world.seed === w.seed}" title="${esc(w.goal)}">${ICON[w.type]} ${w.seed}</button>`).join("");
    $("tasks").innerHTML = filt + chips + `<button type="button" class="chip" id="b-random">🎲 random</button>`;
    $("type-filter").onchange = (e) => { st.filter = e.target.value; renderTasks(); };
    $("tasks").querySelectorAll("[data-seed]").forEach((b) => (b.onclick = () => selectWorld(+b.dataset.seed)));
    $("b-random").onclick = () => {
      const pool = WORLDS.filter((w) => !st.filter || w.type === st.filter);
      selectWorld(pool[Math.floor(Math.random() * pool.length)].seed);
    };
  }

  function selectWorld(seed) {
    stop();
    st.world = WORLDS.find((w) => w.seed === seed);
    st.step = 0; st.sample = 0; st.finished = false;
    st.env = new S.StaysEnv(st.world);
    const w = st.world, stay = stayOf(w);
    $("goal").textContent = w.goal;
    $("task-meta").textContent = `${ICON[w.type]} ${TYPE_NAME[w.type]} · seed ${w.seed}`;
    $("goal-meta").textContent = `${w.city} · ${w.listings.length} listings · city tax ${w.tax}% · ` +
      (w.bookings.length ? `existing booking ${w.bookings[0].id} at ${w.bookings[0].listing}` : "no bookings yet");
    if (stay) { $("f-city").value = w.city; $("f-day").value = stay.dayText; $("f-nights").value = stay.nights; $("f-guests").value = stay.guests; }
    renderTasks(); renderSamples(); render();
  }

  // ------------------------------------------------------------------------ the board
  function knowledge(env) {
    const seen = new Set(), quoted = {}, detailed = new Set(), errors = {};
    for (const t of env.trace) {
      if (t.tool === "search_stays") t.result.split("\n").forEach((l) => { const m = /^(\w+) \|/.exec(l); if (m) seen.add(m[1]); });
      const id = t.args && t.args.listing_id != null ? String(t.args.listing_id).trim().toLowerCase() : null;
      if (!id) continue;
      seen.add(id);
      if (t.tool === "get_details" && !t.result.startsWith("No listing")) detailed.add(id);
      if ((t.tool === "get_quote" || t.tool === "book_stay") && /\$\d+\.\d\d/.test(t.result) && !t.result.startsWith("No listing")) {
        const d = S.parseDay(t.args.check_in), n = S.parseInt(t.args.nights);
        if (d !== null && n) quoted[id] = env.quote(id, d, n);
      } else if (t.tool === "get_quote" || t.tool === "book_stay") errors[id] = t.result;
    }
    return { seen, quoted, detailed, errors };
  }

  function renderBoard(env, touched) {
    const w = st.world, stay = stayOf(w), k = knowledge(env);
    const all = st.mode === "play" ? k.seen.size === 0 : false;
    let maxTotal = 1;
    if (stay) for (const L of w.listings) maxTotal = Math.max(maxTotal, S.quoteCents(L, stay.day, stay.nights, w.tax).total);
    const best = (w.checks.find((c) => c.kind === "booked") || {}).listing;
    const active = new Set(env.state.bookings.filter((b) => b.status === "active").map((b) => b.listing));
    const order = [...env.state.listings].sort((a, b) => a.nightly - b.nightly || (a.id < b.id ? -1 : 1));
    $("board").innerHTML = order.map((L) => {
      const q = k.quoted[L.id], seen = k.seen.has(L.id) || all;
      const cls = ["card", seen ? "" : "unseen", touched.has(L.id) ? "flash" : "", active.has(L.id) ? "booked" : "",
        st.finished && L.id === best ? "best" : ""].join(" ");
      const bar = q ? `<div class="bar" style="width:${Math.max(18, 100 * q.total / maxTotal)}%" title="rooms ${S.money(q.rooms)} · fees ${S.money(q.resort + q.cleaning + q.service)} · tax ${S.money(q.tax)}">
          <i class="rooms" style="flex:${q.rooms}"></i><i class="fees" style="flex:${q.resort + q.cleaning + q.service}"></i><i class="tax" style="flex:${q.tax}"></i></div>` : "";
      const det = k.detailed.has(L.id) || st.finished ? `<div class="meta">${L.amenities.join(" · ")}<br>${L.free_cancel ? "free cancellation" : "non-refundable"} · min ${L.min_nights} night${L.min_nights > 1 ? "s" : ""} · sleeps ${L.max_guests}</div>` : "";
      const acts = st.mode === "play" ? `<div class="acts"><button type="button" data-act="get_details" data-id="${L.id}">details</button>
          <button type="button" data-act="get_quote" data-id="${L.id}">quote</button><button type="button" data-act="book_stay" data-id="${L.id}">book</button></div>` : "";
      return `<div class="${cls}"><span class="type ${L.type}">${L.type}</span> <span class="id">${L.id}${active.has(L.id) ? " · booked" : ""}${st.finished && L.id === best ? " · ★ correct" : ""}</span>
        <div class="name">${esc(L.name)}</div>
        <div class="meta">${S.tenths(L.km)} km · rated ${S.tenths(L.rating)}</div>
        <div class="nightly">$${L.nightly}<small>/night</small></div>
        ${q ? `<div class="total">total <b>${S.money(q.total)}</b></div>` : ""}${bar}
        ${k.errors[L.id] && !q ? `<div class="why">${esc(k.errors[L.id])}</div>` : ""}${det}${acts}</div>`;
    }).join("");
    $("board").querySelectorAll("[data-act]").forEach((b) => (b.onclick = () => playCall(b.dataset.act, listingArgs(b.dataset.id, b.dataset.act))));
  }

  // ------------------------------------------------------------------------ trace + verifier
  function renderTrace(env, final) {
    if (!env.trace.length) {
      $("trace").innerHTML = `<p class="empty">${st.mode === "play" ? "Your tool calls will appear here. Start with search_stays." : "Press ▶ play to watch the agent work, one tool call at a time."}</p>`;
      return;
    }
    $("trace").innerHTML = env.trace.map((t, i) => `<div class="step${i === env.trace.length - 1 ? " now" : ""}">
        <div class="call">${i + 1}. ${t.tool}<span class="args">(${Object.entries(t.args).map(([k, v]) => `${k}=${esc(JSON.stringify(v))}`).join(", ")})</span></div>
        <pre>${esc(t.result)}</pre></div>`).join("") + (final ? `<div class="step final"><div class="call">agent's final message</div><pre>${esc(final)}</pre></div>` : "");
    $("trace").scrollTop = $("trace").scrollHeight;
  }

  function renderChecks(env, done) {
    const checks = env.checks(), r = S.score(checks);
    $("reward").textContent = `${r.toFixed(2)}${done ? "" : "  (if it stopped now)"}`;
    $("meter").style.width = `${100 * r}%`;
    $("checks").innerHTML = checks.map((c) => `<li class="${c.ok ? "ok" : "bad"}">${c.ok ? "✓" : "✗"} <b>${c.check}</b> · ${esc(c.why)}</li>`).join("");
  }

  function renderGroup() {
    const eps = (AGENTS[st.agent] && AGENTS[st.agent].eps[st.world.seed]) || [];
    if (st.mode !== "watch" || eps.length < 2) { $("group").innerHTML = ""; return; }
    const R = eps.map((e) => replay(st.world, e.calls, e.calls.length).reward());
    const mean = R.reduce((a, b) => a + b, 0) / R.length;
    const sd = Math.sqrt(R.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, R.length - 1));
    const A = R.map((r) => (r - mean) / (sd + 1e-4));
    const W = 300, H = 92, bw = W / R.length, mid = 50;
    const bars = R.map((r, i) => {
      const a = Math.max(-2.5, Math.min(2.5, A[i])), h = 16 * Math.abs(a);
      return `<rect x="${i * bw + 6}" y="${a >= 0 ? mid - h : mid}" width="${bw - 12}" height="${Math.max(1, h)}" fill="${a >= 0 ? "var(--yes)" : "var(--no)"}" opacity="${i === st.sample ? 1 : .55}"/>
        <text x="${i * bw + bw / 2}" y="${H - 4}" text-anchor="middle">r=${r.toFixed(2)}</text>`;
    }).join("");
    $("group").innerHTML = `<h2>This task as a GRPO group <span class="aside">${R.length} samples · advantage = z-score of reward</span></h2>
      <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="GRPO advantages"><line x1="0" x2="${W}" y1="${mid}" y2="${mid}" stroke="var(--line)"/>${bars}</svg>
      <p class="note">${sd === 0 ? "Every sample got the same reward, so all advantages are 0 and this group teaches GRPO nothing." : "Green samples get pushed up, red ones down. Training only learns from groups that disagree."}</p>`;
  }

  function render(touched = new Set()) {
    const w = st.world;
    if (!w) return;
    let env, final = "", done;
    if (st.mode === "play") {
      env = st.env; done = st.finished;
    } else {
      const ep = currentEpisode();
      const calls = ep ? ep.calls : [];
      env = replay(w, calls, st.step);
      done = st.step >= calls.length;
      st.finished = done && calls.length > 0;
      final = done && ep ? ep.final : "";
      if (st.step > 0 && calls[st.step - 1] && calls[st.step - 1].args.listing_id) touched.add(String(calls[st.step - 1].args.listing_id).trim().toLowerCase());
      $("agent-note").textContent = ep ? `step ${st.step} of ${calls.length}` : "no recorded run of this agent on this task";
    }
    renderBoard(env, touched); renderTrace(env, final); renderChecks(env, done); renderGroup(); renderBookings(env);
  }

  // ------------------------------------------------------------------------ watch mode
  function currentEpisode() {
    const a = AGENTS[st.agent]; if (!a) return null;
    const eps = a.eps[st.world.seed] || [];
    return eps[Math.min(st.sample, eps.length - 1)] || null;
  }
  function renderAgents() {
    $("agent").innerHTML = AGENT_ORDER.map((k) => `<option value="${k}"${k === st.agent ? " selected" : ""}>${esc(AGENTS[k].label)}</option>`).join("");
  }
  function renderSamples() {
    const eps = (AGENTS[st.agent] && st.world && AGENTS[st.agent].eps[st.world.seed]) || [];
    $("sample").innerHTML = eps.map((_, i) => `<option value="${i}"${i === st.sample ? " selected" : ""}>sample ${i + 1}</option>`).join("") || `<option>–</option>`;
    $("sample").disabled = eps.length < 2;
  }
  function stop() { clearInterval(st.timer); st.timer = null; $("b-play").textContent = "▶ play"; }
  function play() {
    const ep = currentEpisode(); if (!ep) return;
    if (st.timer) return stop();
    if (st.step >= ep.calls.length) st.step = 0;
    $("b-play").textContent = "❚❚ pause";
    st.timer = setInterval(() => {
      if (st.step >= ep.calls.length) return stop();
      st.step++; render();
    }, +$("speed").value);
  }

  // ------------------------------------------------------------------------ play mode
  function listingArgs(id, act) {
    if (act === "get_details") return { listing_id: id };
    return { listing_id: id, check_in: $("f-day").value, nights: $("f-nights").value, guests: $("f-guests").value };
  }
  function playCall(tool, args) {
    if (st.finished) return;
    st.env.call(tool, args);
    render(new Set(args.listing_id ? [args.listing_id] : []));
  }
  function renderBookings(env) {
    if (st.mode !== "play") return;
    const bs = env.state.bookings;
    $("bookings").innerHTML = bs.length ? bs.map((b) => `<div><span>${b.id} · ${b.listing} · ${S.dayName(b.day)} ×${b.nights} · ${S.money(b.total)} · ${b.status}</span>
        ${b.status === "active" ? `<button type="button" data-cancel="${b.id}">cancel</button>` : ""}</div>`).join("") : `<span class="empty">none yet</span>`;
    $("bookings").querySelectorAll("[data-cancel]").forEach((b) => (b.onclick = () => playCall("cancel_booking", { booking_id: b.dataset.cancel })));
  }

  // ------------------------------------------------------------------------ leaderboard
  function renderLeaderboard() {
    const types = ["cheapest", "quote", "rebook", "budget"];
    const rows = AGENT_ORDER.map((k) => {
      const by = {}; let n = 0;
      for (const w of WORLDS) for (const e of AGENTS[k].eps[w.seed] || []) {
        const r = replay(w, e.calls, e.calls.length).reward();
        (by[w.type] = by[w.type] || []).push(r); n++;
      }
      const mean = (v) => (v && v.length ? v.reduce((a, b) => a + b, 0) / v.length : null);
      const allR = Object.values(by).flat();
      return { k, label: AGENTS[k].label, n, all: mean(allR), by: Object.fromEntries(types.map((t) => [t, mean(by[t])])) };
    });
    const W = 620, rowH = 30, H = rowH * rows.length + 34, x0 = 250, colors = ["var(--accent)", "var(--rooms)", "var(--fees)", "var(--tax)", "var(--ink-3)"];
    const svg = rows.map((r, i) => {
      const y = 22 + i * rowH;
      const segs = types.map((t, j) => r.by[t] === null ? "" :
        `<rect x="${x0 + j * 88}" y="${y}" width="${80 * r.by[t]}" height="${rowH - 12}" fill="${colors[j + 1]}" opacity=".85"><title>${TYPE_NAME[t]}: ${r.by[t].toFixed(2)}</title></rect>
         <text x="${x0 + j * 88 + (r.by[t] < 0.3 ? 80 * r.by[t] + 3 : 2)}" y="${y + rowH - 16}" style="font-size:9.5px;fill:${r.by[t] < 0.3 ? "var(--ink-2)" : "var(--panel)"}">${r.by[t].toFixed(2)}</text>`).join("");
      return `<text x="0" y="${y + 13}">${esc(r.label.length > 30 ? r.label.slice(0, 29) + "…" : r.label)}<title>${esc(r.label)}</title></text><text x="${x0 - 10}" y="${y + 13}" text-anchor="end" style="font-weight:600;fill:var(--ink)">${r.all === null ? "–" : r.all.toFixed(2)}</text>${segs}`;
    }).join("");
    const head = types.map((t, j) => `<text x="${x0 + j * 88}" y="12">${ICON[t]} ${t}</text>`).join("") + `<text x="${x0 - 10}" y="12" text-anchor="end">mean</text>`;
    $("lb-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Leaderboard">${head}${svg}</svg>`;
    $("lb-note").textContent = `${WORLDS.length} tasks · rewards recomputed in your browser`;
  }

  function loadFile(file) {
    const fr = new FileReader();
    fr.onload = () => {
      try {
        const d = JSON.parse(fr.result);
        let n = 0;
        if (d.before) { addAgent("you-before", `yours: ${d.base_model || "base"} (before)`, "", fromRollouts(d.before)); n += d.before.length; }
        if (d.after) { addAgent("you-after", `yours: ${d.model || "trained"}`, "", fromRollouts(d.after)); n += d.after.length; }
        $("load-note").textContent = `Loaded ${n} episodes. Pick them in ▶ Watch, or compare them here.`;
        renderAgents(); renderLeaderboard();
      } catch (e) { $("load-note").textContent = `Couldn't read that file: ${e.message}`; }
    };
    fr.readAsText(file);
  }

  // ------------------------------------------------------------------------ wiring
  function setMode(m) {
    stop(); st.mode = m;
    $("modes").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.mode === m));
    $("leader").classList.toggle("hide", m !== "board");
    $("arena").classList.toggle("hide", m === "board");
    $("task-panel").classList.toggle("hide", m === "board");
    $("tasks").classList.toggle("hide", m === "board");
    $("watch-controls").classList.toggle("hide", m !== "watch");
    $("play-search").classList.toggle("hide", m !== "play");
    $("play-extra").classList.toggle("hide", m !== "play");
    $("board-note").textContent = m === "play" ? "search first; quotes reveal fees" : "faded = the agent hasn't seen it yet";
    if (m === "play") { st.env = new S.StaysEnv(st.world); st.finished = false; $("agent-note").textContent = "you"; }
    if (m === "board") renderLeaderboard(); else render();
  }

  function init(tasks, recorded) {
    WORLDS = tasks.worlds;
    addAgent("expert", "expert (quotes, then books)", "", episodesFromWorlds("expert"));
    addAgent("greedy", "shortcut (lowest nightly rate)", "", episodesFromWorlds("greedy"));
    if (recorded && recorded.before) addAgent("rec-before", recorded.label || recorded.base_model || "small LLM, untrained", "", fromRollouts(recorded.before));
    if (recorded && recorded.after) addAgent("rec-after", recorded.model || "after GRPO", "", fromRollouts(recorded.after));
    renderAgents();
    $("modes").querySelectorAll("button").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
    $("agent").onchange = (e) => { stop(); st.agent = e.target.value; st.sample = 0; st.step = 0; renderSamples(); render(); };
    $("sample").onchange = (e) => { stop(); st.sample = +e.target.value; st.step = 0; render(); };
    $("b-play").onclick = play;
    $("b-next").onclick = () => { stop(); const ep = currentEpisode(); if (ep && st.step < ep.calls.length) { st.step++; render(); } };
    $("b-prev").onclick = () => { stop(); if (st.step > 0) { st.step--; render(); } };
    $("b-end").onclick = () => { stop(); const ep = currentEpisode(); if (ep) { st.step = ep.calls.length; render(); } };
    $("b-search").onclick = () => playCall("search_stays", { city: $("f-city").value, check_in: $("f-day").value, nights: $("f-nights").value, guests: $("f-guests").value });
    $("b-answer").onclick = () => playCall("submit_answer", { answer: $("f-answer").value });
    $("b-verify").onclick = () => { st.finished = true; render(); };
    $("b-reset").onclick = () => { st.env = new S.StaysEnv(st.world); st.finished = false; render(); };
    const drop = $("drop");
    drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
    drop.ondragleave = () => drop.classList.remove("over");
    drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]); };
    $("file").onchange = (e) => e.target.files[0] && loadFile(e.target.files[0]);
    const q = new URLSearchParams(location.search);
    selectWorld(q.has("task") && WORLDS.some((w) => w.seed === +q.get("task")) ? +q.get("task") : 2);   // seed 2: the lowest nightly rate is the wrong pick
    if (q.get("mode")) setMode(q.get("mode"));
  }

  Promise.all([fetch("stays-tasks.json").then((r) => r.json()), fetch("stays-rollouts.json").then((r) => (r.ok ? r.json() : null)).catch(() => null)])
    .then(([t, r]) => init(t, r))
    .catch((e) => { document.querySelector(".page").insertAdjacentHTML("afterbegin", `<p class="panel bad">Couldn't load the tasks: ${esc(e.message)}</p>`); });
})();
