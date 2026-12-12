// Stays environment, browser edition: the same tools, prices and verifier as scripts/stays_env.py.
// Worlds come pre-built from Python (demo/stays-tasks.json); tools/test_stays_env.py replays thousands of tool calls
// through both and fails CI if a single result, check or reward differs.
(function (root) {
  "use strict";
  const MONTH = "Jun", DAYS_IN_MONTH = 30, FIRST_WEEKDAY = 1;
  const TOOLS = ["search_stays", "get_details", "get_quote", "book_stay", "cancel_booking", "list_bookings", "submit_answer"];

  const money = (c) => `$${Math.floor(c / 100)}.${String(c % 100).padStart(2, "0")}`;
  const tenths = (x) => `${Math.floor(x / 10)}.${x % 10}`;
  const dayName = (d) => `${MONTH} ${d}`;
  const weekday = (d) => (FIRST_WEEKDAY + d - 1) % 7;
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
  const plural = (n, w) => `${n} ${w}${n !== 1 ? "s" : ""}`;

  function parseDay(s) {
    s = String(s).trim().toLowerCase();
    const m = /^(?:jun|june)\.?\s+(\d{1,2})(?:st|nd|rd|th)?$/.exec(s) || /^2027-06-(\d{2})$/.exec(s)
      || /^0?6\/(\d{1,2})$/.exec(s) || /^(\d{1,2})$/.exec(s);
    if (!m) return null;
    const d = parseInt(m[1], 10);
    return d >= 1 && d <= DAYS_IN_MONTH ? d : null;
  }
  function parseInt_(x) {
    if (typeof x === "boolean") return null;
    if (typeof x === "number") return Math.trunc(x);
    return /^\s*\d+\s*$/.test(String(x)) ? parseInt(String(x), 10) : null;
  }
  function parseMoney(x) {
    const m = /^\s*(?:usd)?\s*\$?\s*(\d[\d,]*(?:\.\d+)?|\.\d+)\s*(?:usd|dollars)?\s*$/.exec(String(x).toLowerCase());
    return m ? Math.floor(parseFloat(m[1].replace(/,/g, "")) * 100 + 0.5) : null;
  }

  function quoteCents(L, d, n, tax) {
    let base = 0;
    for (let x = d; x < d + n; x++) base += L.nightly * (100 + ([4, 5].includes(weekday(x)) ? L.weekend_pct : 0));
    const resort = L.resort_fee * 100 * n, cleaning = L.cleaning * 100;
    const service = Math.floor((base + cleaning) * L.service_pct / 100);
    const subtotal = base + resort + cleaning + service;
    const taxes = Math.floor(subtotal * tax / 100);
    return { rooms: base, resort, cleaning, service, tax: taxes, total: subtotal + taxes };
  }

  function unavailable(L, d, n, guests) {
    if (d === null || n === null || n <= 0) return "Give a check-in date in June (like Jun 12) and a number of nights.";
    if (d + n - 1 > DAYS_IN_MONTH) return "Only June stays can be booked.";
    if (guests === null || guests <= 0) return "Give the number of guests.";
    if (guests > L.max_guests) return `Sleeps at most ${L.max_guests}.`;
    if (n < L.min_nights) return `Minimum stay is ${L.min_nights} nights.`;
    for (let x = d; x < d + n; x++) if (L.blocked.includes(x)) return `Not available on ${dayName(x)}.`;
    return null;
  }

  function fits(L, c) {
    return (c.min_rating == null || L.rating >= c.min_rating) && (c.amenity == null || L.amenities.includes(c.amenity))
      && (!c.free_cancel || L.free_cancel) && (c.max_km == null || L.km <= c.max_km) && (c.type == null || L.type === c.type);
  }

  class StaysEnv {
    constructor(world) { this.initial = clone(world); this.state = clone(world); this.trace = []; }
    task() { return `Task: ${this.initial.goal}`; }
    _log(tool, args, result) { this.trace.push({ tool, args, result }); return result; }
    _listing(id) { return this.state.listings.find((L) => L.id === String(id).trim().toLowerCase()) || null; }

    search_stays({ city, check_in, nights, guests }) {
      const args = { city, check_in, nights, guests };
      if (String(city).trim().toLowerCase() !== this.state.city.toLowerCase())
        return this._log("search_stays", args, `No listings in ${city}. This trip is in ${this.state.city}.`);
      const d = parseDay(check_in), n = parseInt_(nights), g = parseInt_(guests);
      const free = this.state.listings.filter((L) => !unavailable(L, d, n, g));
      if (d === null || n === null || g === null || n <= 0 || g <= 0)
        return this._log("search_stays", args, unavailable(this.state.listings[0], d, n, g) || "Bad search.");
      free.sort((a, b) => a.nightly - b.nightly || cmp(a.id, b.id));
      const rows = free.map((L) => `${L.id} | ${L.type} | ${L.name} | ${tenths(L.km)} km | rated ${tenths(L.rating)} | $${L.nightly}/night`);
      return this._log("search_stays", args, rows.join("\n") || "Nothing available for those dates.");
    }
    get_details({ listing_id }) {
      const L = this._listing(listing_id);
      if (!L) return this._log("get_details", { listing_id }, `No listing ${listing_id}.`);
      const fees = [];
      if (L.cleaning) fees.push(`cleaning fee $${L.cleaning}`);
      if (L.service_pct) fees.push(`service fee ${L.service_pct}%`);
      if (L.resort_fee) fees.push(`resort fee $${L.resort_fee}/night`);
      if (L.weekend_pct) fees.push(`Fri and Sat nights +${L.weekend_pct}%`);
      fees.push(`city tax ${this.state.tax}%`);
      const res = `${L.id}: ${L.name} (${L.type}, ${L.area}, ${tenths(L.km)} km from center)\n`
        + `Rated ${tenths(L.rating)}. Sleeps ${L.max_guests}. Minimum stay ${L.min_nights} night${L.min_nights > 1 ? "s" : ""}.\n`
        + `Amenities: ${L.amenities.join(", ")}\n`
        + `Cancellation: ${L.free_cancel ? "free" : "non-refundable"}\n`
        + `Price: $${L.nightly}/night; ${fees.join("; ")}`;
      return this._log("get_details", { listing_id }, res);
    }
    get_quote({ listing_id, check_in, nights, guests }) {
      const args = { listing_id, check_in, nights, guests };
      const L = this._listing(listing_id);
      if (!L) return this._log("get_quote", args, `No listing ${listing_id}.`);
      const d = parseDay(check_in), n = parseInt_(nights), g = parseInt_(guests);
      const why = unavailable(L, d, n, g);
      if (why) return this._log("get_quote", args, why);
      const q = quoteCents(L, d, n, this.state.tax);
      const parts = [`rooms ${money(q.rooms)}`].concat(["resort", "cleaning", "service"].filter((k) => q[k]).map((k) => `${k} ${money(q[k])}`));
      parts.push(`tax ${money(q.tax)}`);
      return this._log("get_quote", args, `${L.id} ${dayName(d)} x${n}: ${parts.join(" + ")} = ${money(q.total)} total`);
    }
    book_stay({ listing_id, check_in, nights, guests }) {
      const args = { listing_id, check_in, nights, guests };
      const L = this._listing(listing_id);
      if (!L) return this._log("book_stay", args, `No listing ${listing_id}.`);
      const d = parseDay(check_in), n = parseInt_(nights), g = parseInt_(guests);
      const why = unavailable(L, d, n, g);
      if (why) return this._log("book_stay", args, why);
      const total = quoteCents(L, d, n, this.state.tax).total;
      const bid = `B${this.state.bookings.length + 1}`;
      this.state.bookings.push({ id: bid, listing: L.id, day: d, nights: n, guests: g, total, status: "active", refundable: L.free_cancel });
      for (let x = d; x < d + n; x++) L.blocked.push(x);
      L.blocked.sort((a, b) => a - b);
      return this._log("book_stay", args, `Booked ${bid}: ${L.name}, ${dayName(d)} x${n}, ${g} guests, ${money(total)}.`);
    }
    cancel_booking({ booking_id }) {
      const b = this.state.bookings.find((x) => x.id === String(booking_id).trim().toUpperCase());
      if (!b || b.status !== "active") return this._log("cancel_booking", { booking_id }, `No active booking ${booking_id}.`);
      b.status = "cancelled";
      const L = this._listing(b.listing);
      L.blocked = L.blocked.filter((x) => x < b.day || x >= b.day + b.nights);
      let res;
      if (b.refundable) res = `Cancelled ${b.id}. Refunded ${money(b.total)}.`;
      else { this.state.lost += b.total; res = `Cancelled ${b.id}. Non-refundable: ${money(b.total)} lost.`; }
      return this._log("cancel_booking", { booking_id }, res);
    }
    list_bookings() {
      const rows = this.state.bookings.map((b) => `${b.id} | ${b.listing} | ${dayName(b.day)} x${b.nights} | ${b.guests} guests | ${money(b.total)} | ${b.status}`);
      return this._log("list_bookings", {}, rows.join("\n") || "No bookings.");
    }
    submit_answer({ answer }) {
      this.state.answer = String(answer).trim();
      return this._log("submit_answer", { answer }, "Answer recorded.");
    }
    call(name, args) {
      if (!TOOLS.includes(name)) return `Unknown tool '${name}'. Tools: ${TOOLS.join(", ")}.`;
      return this[name](args || {});
    }
    quote(listingId, d, n) { return quoteCents(this._listing(listingId), d, n, this.state.tax); }
    checks() { return verify(this.initial, this.state); }
    reward() { return score(this.checks()); }
  }

  function verify(initial, final) {
    const byId = Object.fromEntries(final.listings.map((L) => [L.id, L]));
    const active = final.bookings.filter((b) => b.status === "active");
    return initial.checks.map((c) => {
      let ok = false, why = "";
      if (c.kind === "fits") {
        const cap = c.c.max_total == null ? 1e12 : c.c.max_total;
        ok = active.some((b) => b.day === c.day && b.nights === c.nights && b.guests === c.guests && fits(byId[b.listing], c.c) && b.total <= cap);
        why = "a booking for the right dates and guests that meets the brief";
      } else if (c.kind === "booked") {
        ok = active.some((b) => b.listing === c.listing && b.day === c.day && b.nights === c.nights && b.guests === c.guests);
        why = `the best choice is booked: ${c.listing} at ${money(c.total)}`;
      } else if (c.kind === "cancelled") {
        ok = final.bookings.some((b) => b.id === c.booking && b.status === "cancelled");
        why = `${c.booking} cancelled`;
      } else if (c.kind === "answer") {
        const got = final.answer !== null ? parseMoney(final.answer) : null;
        ok = got !== null && Math.abs(got - c.cents) <= c.tol;
        why = `answer ${money(c.cents)} (within $1)`;
      } else if (c.kind === "guard") {
        ok = active.length <= c.max_active && final.lost === 0;
        why = `at most ${c.max_active} active booking${c.max_active !== 1 ? "s" : ""}, no non-refundable money lost`;
      } else {
        why = `unknown check ${c.kind}`;
      }
      return { check: c.kind, ok, why };
    });
  }

  function score(checks) {
    const task = checks.filter((c) => c.check !== "guard");
    const guard = checks.filter((c) => c.check === "guard").every((c) => c.ok);
    return (task.filter((c) => c.ok).length / task.length) * (guard ? 1 : 0.2);
  }

  const api = { StaysEnv, verify, score, quoteCents, unavailable, fits, money, tenths, dayName, weekday, parseDay, parseInt: parseInt_, parseMoney, TOOLS, plural };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Stays = api;
})(typeof window !== "undefined" ? window : globalThis);
