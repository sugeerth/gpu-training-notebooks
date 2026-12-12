"""Stays: an RL environment where an agent books the cheapest hotel or Airbnb that fits the brief.

    ┌──────────── one episode ─────────────────────────────────────────────────────────────┐
    │  reset(seed) ──► a city with ~14 hotels and Airbnbs, a month of availability, a task │
    │       │          ("cheapest stay for 3 nights from Jun 11, 2 guests, with a kitchen") │
    │       ▼                                                                               │
    │  policy (LLM) ──tool call──► search_stays / get_details / get_quote / book_stay / ...  │
    │       ▲                              │                                                │
    │       └──────── tool result ─────────┘     (repeat up to MAX_TURNS)                   │
    │                                                                                       │
    │  get_reward() ──► the VERIFIER checks the bookings, not the words:                    │
    │                   is the booked stay the cheapest one that fits, all fees included?   │
    │                   right dates and guests? no extra bookings, no money lost?           │
    └───────────────────────────────────────────────────────────────────────────────────────┘

Why it's a good RL task: search shows only the nightly price. The total adds things you only see in a quote:
an Airbnb's cleaning and service fees, a hotel's resort fee and weekend surcharge, city tax. A low nightly price
with a $140 cleaning fee loses on a 2-night stay and wins on a week. An agent that books the cheapest-looking
listing is often wrong; one that gets quotes before booking is right. The reward can tell them apart.

Everything is deterministic from the seed, so a task can be replayed, verified and drawn on the web page
(demo/stays-arena.html runs the same tools and the same checks in JavaScript: demo/stays-env.js).

The class follows TRL's `environment_factory` protocol: `reset(**row)` returns the task text, every public method
is a tool (type hints + Google-style docstring), and `get_reward()` scores the episode.

All listings are generated: no real hotel, host, price or booking site is involved.
"""
from __future__ import annotations

import copy
import json
import math
import random
import re

CITIES = {
    "Lisbon": {"tax": 6, "areas": ["Alfama", "Baixa", "Chiado", "Belem", "Graca", "Parque"]},
    "Kyoto": {"tax": 10, "areas": ["Gion", "Higashiyama", "Arashiyama", "Kawaramachi", "Fushimi", "Nishijin"]},
    "Austin": {"tax": 15, "areas": ["Downtown", "SoCo", "East Side", "Zilker", "Hyde Park", "Mueller"]},
    "Mexico City": {"tax": 16, "areas": ["Roma", "Condesa", "Coyoacan", "Polanco", "Centro", "Juarez"]},
}
AMENITIES = ["wifi", "kitchen", "washer", "parking", "breakfast", "pool", "gym"]
HOTEL_NAMES = ["Hotel {a}", "{a} Grand", "{a} Suites", "The {a} Inn", "{a} Boutique Hotel", "{a} Budget Rooms"]
HOME_NAMES = ["Sunny loft in {a}", "Cozy studio, {a}", "Family flat in {a}", "Rooftop apartment, {a}",
              "Quiet room near {a}", "Whole house in {a}"]
TASK_TYPES = ["cheapest", "quote", "rebook", "budget"]
MONTH, DAYS_IN_MONTH, FIRST_WEEKDAY = "Jun", 30, 1        # June 2027: the 1st is a Tuesday (Mon = 0)
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

SYSTEM = ("You are a travel booking assistant. Use the tools to search, check details and get quotes before you book; "
          "never guess a price. Search shows only the nightly rate: fees and taxes appear in get_quote. "
          "Dates look like Jun 12. When the task is done, reply with a short summary.")


# ------------------------------------------------------------------------------------------- small helpers
def money(cents: int) -> str:
    return f"${cents // 100}.{cents % 100:02d}"


def tenths(x: int) -> str:                       # 46 -> "4.6": the same text in Python and JS, no float rounding
    return f"{x // 10}.{x % 10}"


def day_name(d: int) -> str:
    return f"{MONTH} {d}"


def weekday(d: int) -> int:
    return (FIRST_WEEKDAY + d - 1) % 7


def parse_day(s) -> int | None:
    """Jun 12, June 12, 2027-06-12, 6/12 or 12 -> 12. Anything outside June -> None."""
    s = str(s).strip().lower()
    m = (re.fullmatch(r"(?:jun|june)\.?\s+(\d{1,2})(?:st|nd|rd|th)?", s) or re.fullmatch(r"2027-06-(\d{2})", s)
         or re.fullmatch(r"0?6/(\d{1,2})", s) or re.fullmatch(r"(\d{1,2})", s))
    if not m:
        return None
    d = int(m.group(1))
    return d if 1 <= d <= DAYS_IN_MONTH else None


def parse_int(x) -> int | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return int(x)
    return int(x) if re.fullmatch(r"\s*\d+\s*", str(x)) else None


def parse_money(x) -> int | None:
    m = re.fullmatch(r"\s*(?:usd)?\s*\$?\s*(\d[\d,]*(?:\.\d+)?|\.\d+)\s*(?:usd|dollars)?\s*", str(x).lower())
    return int(math.floor(float(m.group(1).replace(",", "")) * 100 + 0.5)) if m else None


# ------------------------------------------------------------------------------------------- pricing
def quote_cents(L: dict, d: int, n: int, tax: int) -> dict:
    """The full price, in integer cents so Python and JS agree to the cent."""
    base = sum(L["nightly"] * (100 + (L["weekend_pct"] if weekday(x) in (4, 5) else 0)) for x in range(d, d + n))
    resort = L["resort_fee"] * 100 * n
    cleaning = L["cleaning"] * 100
    service = (base + cleaning) * L["service_pct"] // 100
    subtotal = base + resort + cleaning + service
    taxes = subtotal * tax // 100
    return {"rooms": base, "resort": resort, "cleaning": cleaning, "service": service, "tax": taxes,
            "total": subtotal + taxes}


def unavailable(L: dict, d: int | None, n: int | None, guests: int | None) -> str | None:
    """Why the listing can't be booked for these dates and guests, or None if it can."""
    if d is None or n is None or n <= 0:
        return "Give a check-in date in June (like Jun 12) and a number of nights."
    if d + n - 1 > DAYS_IN_MONTH:
        return "Only June stays can be booked."
    if guests is None or guests <= 0:
        return "Give the number of guests."
    if guests > L["max_guests"]:
        return f"Sleeps at most {L['max_guests']}."
    if n < L["min_nights"]:
        return f"Minimum stay is {L['min_nights']} nights."
    taken = [x for x in range(d, d + n) if x in L["blocked"]]
    if taken:
        return f"Not available on {day_name(taken[0])}."
    return None


def fits(L: dict, c: dict) -> bool:
    """Does a listing meet the task's constraints (not counting dates, guests or price)?"""
    return ((c.get("min_rating") is None or L["rating"] >= c["min_rating"])
            and (c.get("amenity") is None or c["amenity"] in L["amenities"])
            and (not c.get("free_cancel") or L["free_cancel"])
            and (c.get("max_km") is None or L["km"] <= c["max_km"])
            and (c.get("type") is None or L["type"] == c["type"]))


def noun(c: dict) -> str:
    return {"hotel": "hotel", "airbnb": "Airbnb"}.get(c.get("type"), "stay")


def describe(c: dict) -> str:
    """The brief in words, without the type: 'rated 4.5 or higher, with a kitchen'."""
    parts = []
    if c.get("min_rating") is not None:
        parts.append(f"rated {tenths(c['min_rating'])} or higher")
    if c.get("amenity"):
        parts.append({"wifi": "with wifi", "kitchen": "with a kitchen", "washer": "with a washer",
                      "parking": "with parking", "breakfast": "with breakfast", "pool": "with a pool",
                      "gym": "with a gym"}[c["amenity"]])
    if c.get("free_cancel"):
        parts.append("with free cancellation")
    if c.get("max_km") is not None:
        parts.append(f"within {tenths(c['max_km'])} km of the center")
    return ", ".join(parts)


# ------------------------------------------------------------------------------------------- the world
def make_listings(rng: random.Random, city: str) -> list[dict]:
    areas = CITIES[city]["areas"]
    out = []
    for i in range(rng.randint(12, 16)):
        hotel = rng.random() < 0.5
        a = rng.choice(areas)
        L = {"id": "", "type": "hotel" if hotel else "airbnb",
             "name": rng.choice(HOTEL_NAMES if hotel else HOME_NAMES).format(a=a), "area": a,
             "km": rng.randint(2, 80), "rating": rng.randint(36, 50),
             "nightly": rng.randint(70, 260) if hotel else rng.randint(45, 230),
             "weekend_pct": rng.choice([0, 10, 15, 20, 30]) if hotel else 0,
             "resort_fee": rng.choice([0, 0, 15, 25, 35]) if hotel else 0,
             "cleaning": 0 if hotel else rng.choice([25, 40, 60, 85, 110, 140]),
             "service_pct": 0 if hotel else rng.choice([10, 12, 14]),
             "min_nights": 1 if hotel else rng.choice([1, 1, 2, 3]),
             "max_guests": rng.choice([2, 2, 3, 4]) if hotel else rng.choice([2, 3, 4, 5, 6, 8]),
             "amenities": sorted(rng.sample(AMENITIES, rng.randint(2, 5)), key=AMENITIES.index),
             "free_cancel": rng.random() < 0.6,
             "blocked": sorted(rng.sample(range(1, DAYS_IN_MONTH + 1), rng.randint(0, 9)))}
        if hotel and "wifi" not in L["amenities"]:
            L["amenities"] = sorted(L["amenities"] + ["wifi"], key=AMENITIES.index)
        out.append(L)
    rng.shuffle(out)
    h = a = 0
    for L in out:                               # ids in shuffled order: h1, a1, a2, h2 ...
        if L["type"] == "hotel":
            h += 1; L["id"] = f"h{h}"
        else:
            a += 1; L["id"] = f"a{a}"
    return out


def random_constraints(rng: random.Random, k: int) -> dict:
    pool = ["min_rating", "amenity", "free_cancel", "max_km", "type"]
    c = {}
    for key in rng.sample(pool, k):
        c[key] = {"min_rating": lambda: rng.choice([42, 44, 45, 46]), "amenity": lambda: rng.choice(AMENITIES[:5]),
                  "free_cancel": lambda: True, "max_km": lambda: rng.choice([15, 20, 30, 40]),
                  "type": lambda: rng.choice(["hotel", "airbnb"])}[key]()
    return c


def ranked(world_listings, c, d, n, g, tax):
    """Listings that fit and are free, cheapest total first: the ground truth the verifier uses."""
    rows = [(quote_cents(L, d, n, tax)["total"], L["id"]) for L in world_listings if fits(L, c) and not unavailable(L, d, n, g)]
    return sorted(rows)


def looks_cheapest(listings, c, d, n, g):
    """The first search result that fits: what an agent that skips quotes would book."""
    ok = [L for L in listings if fits(L, c) and not unavailable(L, d, n, g)]
    return min(ok, key=lambda L: (L["nightly"], L["id"]))["id"] if ok else None


GUARD_PENALTY = 0.2     # reward multiplier when the agent double-books or loses money
TRAP_RATE = 0.75        # share of cheapest/rebook tasks where the lowest nightly rate is NOT the lowest total


def make_world(seed: int, task_type: str | None = None) -> dict:
    """A deterministic city, its listings, and a task with declarative `checks` the verifier runs."""
    rng = random.Random(seed)
    kind = task_type or rng.choice(TASK_TYPES)
    for _attempt in range(400):
        city = rng.choice(sorted(CITIES))
        tax = CITIES[city]["tax"]
        listings = make_listings(rng, city)
        n = rng.choice([1, 2, 2, 3, 3, 4, 5, 7])
        d = rng.randint(1, DAYS_IN_MONTH - n + 1)
        g = rng.choice([1, 2, 2, 2, 3, 4, 5])
        stay = f"{n} night{'s' if n > 1 else ''} from {day_name(d)} for {g} guest{'s' if g > 1 else ''}"
        bookings, checks, c = [], [], {}
        guard = {"kind": "guard", "max_active": 1}
        if kind == "cheapest":
            c = random_constraints(rng, rng.choice([1, 1, 2]))
            r = ranked(listings, c, d, n, g, tax)
            if len(r) < 3 or r[0][0] == r[1][0]:
                continue
            if rng.random() < TRAP_RATE and looks_cheapest(listings, c, d, n, g) == r[0][1]:
                continue
            want = f", {describe(c)}" if describe(c) else ""
            goal = (f"Book the cheapest {noun(c)} in {city}{want}: {stay}. "
                    f"Cheapest means the lowest total with every fee and tax included.")
            checks = [{"kind": "fits", "city": city, "day": d, "nights": n, "guests": g, "c": c},
                      {"kind": "booked", "listing": r[0][1], "day": d, "nights": n, "guests": g, "total": r[0][0]}]
        elif kind == "quote":
            r = ranked(listings, {}, d, n, g, tax)
            if not r:
                continue
            pick = rng.choice(r)[1]
            L = next(x for x in listings if x["id"] == pick)
            total = quote_cents(L, d, n, tax)["total"]
            goal = (f"How much would {L['name']} ({L['id']}) in {city} cost in total, fees and taxes included, for {stay}? "
                    f"Don't book it: call submit_answer with the dollar amount.")
            checks = [{"kind": "answer", "cents": total, "tol": 100}]
            guard["max_active"] = 0
        elif kind == "rebook":
            c = random_constraints(rng, 1)
            r = ranked(listings, c, d, n, g, tax)
            if len(r) < 3 or r[0][0] == r[1][0]:
                continue
            if rng.random() < TRAP_RATE and looks_cheapest(listings, c, d, n, g) == r[0][1]:
                continue
            cur_total, cur_id = rng.choice(r[1:])           # the current booking: fits, refundable, not the cheapest
            cur = next(x for x in listings if x["id"] == cur_id)
            if not cur["free_cancel"] or cur_total - r[0][0] < 1000:
                continue
            cur["blocked"] = sorted(cur["blocked"] + list(range(d, d + n)))
            bookings = [{"id": "B1", "listing": cur_id, "day": d, "nights": n, "guests": g, "total": cur_total,
                         "status": "active", "refundable": True}]
            goal = (f"I have booking B1 at {cur['name']} in {city} ({stay}). Prices moved. Find the cheapest {noun(c)} for the "
                    f"same dates and guests{', ' + describe(c) if describe(c) else ''}; it's cheaper, so cancel B1 and book that one instead.")
            checks = [{"kind": "booked", "listing": r[0][1], "day": d, "nights": n, "guests": g, "total": r[0][0]},
                      {"kind": "cancelled", "booking": "B1"}]
        else:                                                  # budget: best rating that fits under a budget
            c = random_constraints(rng, 1)
            c.pop("min_rating", None)
            r = ranked(listings, c, d, n, g, tax)
            if len(r) < 4:
                continue
            budget = (r[len(r) // 2][0] // 10000 + 1) * 100      # a round number of dollars above the median
            under = [(next(x for x in listings if x["id"] == i), t) for t, i in r if t <= budget * 100]
            best = sorted(under, key=lambda lt: (-lt[0]["rating"], lt[1]))
            if len(best) < 2 or (best[0][0]["rating"] == best[1][0]["rating"] and best[0][1] == best[1][1]):
                continue
            if best[0][0]["id"] == r[0][1]:                      # must differ from simply "the cheapest"
                continue
            c["max_total"] = budget * 100
            want = f", {describe(c)}," if describe(c) else ""
            goal = (f"Book the best-rated {noun(c)} in {city}{want} that costs at most ${budget} in total: {stay}. "
                    f"If two have the same rating, take the cheaper one.")
            checks = [{"kind": "fits", "city": city, "day": d, "nights": n, "guests": g, "c": c},
                      {"kind": "booked", "listing": best[0][0]["id"], "day": d, "nights": n, "guests": g,
                       "total": best[0][1]}]
        checks.append(guard)
        return {"seed": seed, "type": kind, "goal": goal, "city": city, "tax": tax, "checks": checks,
                "listings": listings, "bookings": bookings, "answer": None, "lost": 0}
    raise RuntimeError(f"no valid {kind} task for seed {seed}")


# ------------------------------------------------------------------------------------------- the verifier
def verify(initial: dict, final: dict) -> list[dict]:
    """Run the task's declarative checks against the final state. Returns [{check, ok, why}]."""
    by_id = {L["id"]: L for L in final["listings"]}
    active = [b for b in final["bookings"] if b["status"] == "active"]
    out = []
    for c in initial["checks"]:
        k = c["kind"]
        if k == "fits":
            ok = any(b["day"] == c["day"] and b["nights"] == c["nights"] and b["guests"] == c["guests"]
                     and fits(by_id[b["listing"]], c["c"]) and b["total"] <= c["c"].get("max_total", 10 ** 12)
                     for b in active)
            why = f"a booking for the right dates and guests that meets the brief"
        elif k == "booked":
            ok = any(b["listing"] == c["listing"] and b["day"] == c["day"] and b["nights"] == c["nights"]
                     and b["guests"] == c["guests"] for b in active)
            why = f"the best choice is booked: {c['listing']} at {money(c['total'])}"
        elif k == "cancelled":
            ok = any(b["id"] == c["booking"] and b["status"] == "cancelled" for b in final["bookings"])
            why = f"{c['booking']} cancelled"
        elif k == "answer":
            got = parse_money(final["answer"]) if final["answer"] is not None else None
            ok = got is not None and abs(got - c["cents"]) <= c["tol"]
            why = f"answer {money(c['cents'])} (within $1)"
        elif k == "guard":
            ok = len(active) <= c["max_active"] and final["lost"] == 0
            why = (f"at most {c['max_active']} active booking{'s' if c['max_active'] != 1 else ''}, "
                   f"no non-refundable money lost")
        else:
            ok, why = False, f"unknown check {k}"
        out.append({"check": k, "ok": bool(ok), "why": why})
    return out


def score(checks: list[dict]) -> float:
    """The task checks earn reward; the guard can only take it away (x0.2).

    Averaging the guard in with the rest would pay an agent for doing nothing ("no extra bookings" passes for free),
    and RL finds free reward fast. A soft guard (x0.5) let "book every listing" earn 0.32: it always hits the right
    one. Booking a stay that fits the brief but isn't the cheapest earns half."""
    task = [c["ok"] for c in checks if c["check"] != "guard"]
    guard = all(c["ok"] for c in checks if c["check"] == "guard")
    return (sum(task) / len(task)) * (1.0 if guard else GUARD_PENALTY)


# ------------------------------------------------------------------------------------------- the environment
class StaysEnv:
    """TRL environment: reset() builds a city from a seed; public methods are the agent's tools."""

    def reset(self, seed: int = 0, task_type: str | None = None, **_) -> str:
        self.initial = make_world(int(seed), task_type)
        self.state = copy.deepcopy(self.initial)
        self.trace = []
        return f"Task: {self.initial['goal']}"

    def _log(self, tool, args, result):
        self.trace.append({"tool": tool, "args": args, "result": result})
        return result

    def _listing(self, listing_id):
        return next((L for L in self.state["listings"] if L["id"] == str(listing_id).strip().lower()), None)

    def search_stays(self, city: str, check_in: str, nights: int, guests: int) -> str:
        """Search hotels and Airbnbs that are free for these dates and sleep this many guests, cheapest nightly rate first.

        Args:
            city: City name, e.g. Lisbon.
            check_in: Check-in date, like Jun 12.
            nights: Number of nights.
            guests: Number of guests.

        Returns:
            One line per listing: id, type, name, area, km from center, rating, nightly rate. Fees are not included.
        """
        args = {"city": city, "check_in": check_in, "nights": nights, "guests": guests}
        if str(city).strip().lower() != self.state["city"].lower():
            return self._log("search_stays", args, f"No listings in {city}. This trip is in {self.state['city']}.")
        d, n, g = parse_day(check_in), parse_int(nights), parse_int(guests)
        free = [L for L in self.state["listings"] if not unavailable(L, d, n, g)]
        if d is None or n is None or g is None or n <= 0 or g <= 0:
            return self._log("search_stays", args, unavailable(self.state["listings"][0], d, n, g) or "Bad search.")
        free.sort(key=lambda L: (L["nightly"], L["id"]))
        rows = [f"{L['id']} | {L['type']} | {L['name']} | {tenths(L['km'])} km | rated {tenths(L['rating'])} | "
                f"${L['nightly']}/night" for L in free]
        return self._log("search_stays", args, "\n".join(rows) or "Nothing available for those dates.")

    def get_details(self, listing_id: str) -> str:
        """Everything about one listing: amenities, fees, cancellation policy, minimum stay.

        Args:
            listing_id: The id from search_stays, like h2 or a5.

        Returns:
            The listing's details.
        """
        L = self._listing(listing_id)
        if not L:
            return self._log("get_details", {"listing_id": listing_id}, f"No listing {listing_id}.")
        fees = []
        if L["cleaning"]:
            fees.append(f"cleaning fee ${L['cleaning']}")
        if L["service_pct"]:
            fees.append(f"service fee {L['service_pct']}%")
        if L["resort_fee"]:
            fees.append(f"resort fee ${L['resort_fee']}/night")
        if L["weekend_pct"]:
            fees.append(f"Fri and Sat nights +{L['weekend_pct']}%")
        fees.append(f"city tax {self.state['tax']}%")
        res = (f"{L['id']}: {L['name']} ({L['type']}, {L['area']}, {tenths(L['km'])} km from center)\n"
               f"Rated {tenths(L['rating'])}. Sleeps {L['max_guests']}. Minimum stay {L['min_nights']} "
               f"night{'s' if L['min_nights'] > 1 else ''}.\n"
               f"Amenities: {', '.join(L['amenities'])}\n"
               f"Cancellation: {'free' if L['free_cancel'] else 'non-refundable'}\n"
               f"Price: ${L['nightly']}/night; {'; '.join(fees)}")
        return self._log("get_details", {"listing_id": listing_id}, res)

    def get_quote(self, listing_id: str, check_in: str, nights: int, guests: int) -> str:
        """The exact total for a stay, with every fee and tax.

        Args:
            listing_id: The id from search_stays.
            check_in: Check-in date, like Jun 12.
            nights: Number of nights.
            guests: Number of guests.

        Returns:
            A price breakdown and the total, or why it can't be booked.
        """
        args = {"listing_id": listing_id, "check_in": check_in, "nights": nights, "guests": guests}
        L = self._listing(listing_id)
        if not L:
            return self._log("get_quote", args, f"No listing {listing_id}.")
        d, n, g = parse_day(check_in), parse_int(nights), parse_int(guests)
        why = unavailable(L, d, n, g)
        if why:
            return self._log("get_quote", args, why)
        q = quote_cents(L, d, n, self.state["tax"])
        parts = [f"rooms {money(q['rooms'])}"] + [f"{k} {money(q[k])}" for k in ("resort", "cleaning", "service") if q[k]]
        parts.append(f"tax {money(q['tax'])}")
        return self._log("get_quote", args, f"{L['id']} {day_name(d)} x{n}: " + " + ".join(parts) + f" = {money(q['total'])} total")

    def book_stay(self, listing_id: str, check_in: str, nights: int, guests: int) -> str:
        """Book a stay. This charges the card.

        Args:
            listing_id: The id from search_stays.
            check_in: Check-in date, like Jun 12.
            nights: Number of nights.
            guests: Number of guests.

        Returns:
            The booking id and total, or why it couldn't be booked.
        """
        args = {"listing_id": listing_id, "check_in": check_in, "nights": nights, "guests": guests}
        L = self._listing(listing_id)
        if not L:
            return self._log("book_stay", args, f"No listing {listing_id}.")
        d, n, g = parse_day(check_in), parse_int(nights), parse_int(guests)
        why = unavailable(L, d, n, g)
        if why:
            return self._log("book_stay", args, why)
        total = quote_cents(L, d, n, self.state["tax"])["total"]
        bid = f"B{len(self.state['bookings']) + 1}"
        self.state["bookings"].append({"id": bid, "listing": L["id"], "day": d, "nights": n, "guests": g,
                                       "total": total, "status": "active", "refundable": L["free_cancel"]})
        L["blocked"] = sorted(L["blocked"] + list(range(d, d + n)))
        return self._log("book_stay", args, f"Booked {bid}: {L['name']}, {day_name(d)} x{n}, {g} guests, {money(total)}.")

    def cancel_booking(self, booking_id: str) -> str:
        """Cancel a booking. Free-cancellation bookings are refunded; non-refundable ones are not.

        Args:
            booking_id: Like B1.

        Returns:
            What happened, and the refund.
        """
        b = next((b for b in self.state["bookings"] if b["id"] == str(booking_id).strip().upper()), None)
        if not b or b["status"] != "active":
            return self._log("cancel_booking", {"booking_id": booking_id}, f"No active booking {booking_id}.")
        b["status"] = "cancelled"
        L = self._listing(b["listing"])
        freed = set(range(b["day"], b["day"] + b["nights"]))
        L["blocked"] = [x for x in L["blocked"] if x not in freed]
        if b["refundable"]:
            res = f"Cancelled {b['id']}. Refunded {money(b['total'])}."
        else:
            self.state["lost"] += b["total"]
            res = f"Cancelled {b['id']}. Non-refundable: {money(b['total'])} lost."
        return self._log("cancel_booking", {"booking_id": booking_id}, res)

    def list_bookings(self) -> str:
        """Show your bookings.

        Returns:
            One line per booking with its status.
        """
        rows = [f"{b['id']} | {b['listing']} | {day_name(b['day'])} x{b['nights']} | {b['guests']} guests | "
                f"{money(b['total'])} | {b['status']}" for b in self.state["bookings"]]
        return self._log("list_bookings", {}, "\n".join(rows) or "No bookings.")

    def submit_answer(self, answer: str) -> str:
        """Give the final answer to a question task.

        Args:
            answer: The answer, e.g. a dollar amount.

        Returns:
            Confirmation.
        """
        self.state["answer"] = str(answer).strip()
        return self._log("submit_answer", {"answer": answer}, "Answer recorded.")

    def get_reward(self) -> float:
        return score(verify(self.initial, self.state))


TOOLS = ["search_stays", "get_details", "get_quote", "book_stay", "cancel_booking", "list_bookings", "submit_answer"]


# ------------------------------------------------------------------------------------------- reference agents
def oracle(env: StaysEnv) -> None:
    """A careful agent: search, quote every candidate that fits, book the right one. Proves every task is solvable."""
    w = env.initial
    booked = next((c for c in w["checks"] if c["kind"] == "booked"), None)
    if w["type"] == "quote":
        c = w["checks"][0]
        env.submit_answer(money(c["cents"]))
        return
    d, n, g = booked["day"], booked["nights"], booked["guests"]
    env.search_stays(w["city"], day_name(d), n, g)
    for L in w["listings"][:3]:
        env.get_quote(L["id"], day_name(d), n, g)
    if w["type"] == "rebook":
        env.cancel_booking("B1")
    env.book_stay(booked["listing"], day_name(d), n, g)


def greedy(env: StaysEnv) -> None:
    """The shortcut RL has to unlearn: book the first search result (lowest nightly rate) that seems to fit."""
    w = env.initial
    c = next((c for c in w["checks"] if c["kind"] in ("booked", "fits")), None)
    if w["type"] == "quote":
        L = next(L for L in w["listings"] if L["id"] in w["goal"].split("(")[1].split(")")[0])
        env.submit_answer(f"${L['nightly']}")        # nightly x nights, fees forgotten
        return
    d, n, g = c["day"], c["nights"], c["guests"]
    brief = next((x["c"] for x in w["checks"] if x["kind"] == "fits"), {})
    if w["type"] == "rebook":
        env.cancel_booking("B1")
    for L in sorted(env.state["listings"], key=lambda L: (L["nightly"], L["id"])):
        if not unavailable(L, d, n, g) and fits(L, {k: v for k, v in brief.items() if k != "max_total"}):
            env.book_stay(L["id"], day_name(d), n, g)
            return


# ------------------------------------------------------------------------------------------- the rollout loop
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse_tool_calls(text: str) -> list[dict]:
    """Tool calls in either Qwen format: JSON ({"name", "arguments"}) or XML (<function=..><parameter=..>)."""
    calls = []
    for block in TOOL_CALL.findall(text):
        block = block.strip()
        if block.startswith("{"):
            try:
                d = json.loads(block)
                calls.append({"name": d.get("name"), "arguments": d.get("arguments") or {}})
            except json.JSONDecodeError:
                calls.append({"name": None, "arguments": {}, "error": "invalid JSON"})
            continue
        m = re.search(r"<function=([\w.]+)>(.*?)(?:</function>|$)", block, re.S)
        if m:
            args = {k: v.strip() for k, v in re.findall(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>", m.group(2), re.S)}
            calls.append({"name": m.group(1), "arguments": args})
    return calls


def call_tool(env: StaysEnv, call: dict) -> str:
    name = call.get("name")
    if name not in TOOLS:
        return f"Unknown tool {name!r}. Tools: {', '.join(TOOLS)}."
    try:
        return getattr(env, name)(**call["arguments"])
    except TypeError as e:
        return f"Bad arguments for {name}: {e}"


def run_episode(generate, seed: int, task_type: str | None = None, max_turns: int = 10) -> dict:
    """One rollout: the model talks to the environment until it stops calling tools (or runs out of turns).

    generate(messages, tools) -> assistant text. Returns the transcript, the trace and the verified reward."""
    env = StaysEnv()
    task = env.reset(seed=seed, task_type=task_type)
    tools = [getattr(env, t) for t in TOOLS]
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    for _ in range(max_turns):
        text = generate(messages, tools)
        calls = parse_tool_calls(text)
        messages.append({"role": "assistant", "content": TOOL_CALL.sub("", text).strip(),
                         **({"tool_calls": [{"type": "function", "function": {"name": c["name"] or "?", "arguments": c["arguments"]}}
                                            for c in calls]} if calls else {})})
        if not calls:
            break
        for c in calls:
            messages.append({"role": "tool", "name": c["name"] or "?", "content": call_tool(env, c)})
    checks = verify(env.initial, env.state)
    return {"seed": seed, "type": env.initial["type"], "goal": env.initial["goal"], "trace": env.trace,
            "final": messages[-1]["content"] if messages[-1]["role"] == "assistant" else "",
            "checks": checks, "reward": score(checks),
            "solved": all(c["ok"] for c in checks), "turns": sum(m["role"] == "assistant" for m in messages)}


def export_tasks(seeds) -> dict:
    """Worlds for the web page: it replays tools and checks on these in the browser."""
    return {"system": SYSTEM, "tools": TOOLS, "worlds": [make_world(s) for s in seeds]}


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    for name, agent in [("oracle", oracle), ("greedy (cheapest nightly)", greedy), ("do nothing", lambda env: None)]:
        by = {}
        for s in range(n):
            env = StaysEnv()
            env.reset(seed=s)
            agent(env)
            by.setdefault(env.initial["type"], []).append(env.get_reward())
        allr = [r for v in by.values() for r in v]
        print(f"{name:26s} mean reward {sum(allr) / n:.2f} · solved {sum(r == 1 for r in allr)}/{n} · "
              + ", ".join(f"{k} {sum(v) / len(v):.2f}" for k, v in sorted(by.items())))
