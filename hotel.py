#!/usr/bin/env python3
"""Runs the pretend hotel.  Usage:  HOTEL_KEY=... python hotel.py
Uses a small local model through Ollama on CPU, with keyword rules first. OLLAMA_URL="" = rules only.
While running, edit control.json to override anything by hand."""
import csv, io, itertools, json, os, queue, re, sys, threading, time
from concurrent.futures import Future
import requests

BASE = os.environ.get("HOTEL_BASE", "https://ai-interview.azzurrohotels.com/api/hotel/v1")
KEY = os.environ.get("HOTEL_KEY") or sys.exit("Set the HOTEL_KEY environment variable first.")
RANK = {"single": 1, "double": 2, "family": 3}
TOPICS = ["room_problem", "noise", "late_arrival", "early_checkin", "refund", "lost_property", "safety", "question"]

clock = 360                       # hotel minutes since midnight
rooms = {}                        # "101" -> row from GET /rooms
report, updates = {}, {}          # booking report (stale) + newer facts from events
cancelled, left = set(), set()
waiting = {}                      # booking_id -> arrival minute
held = {}                         # room -> booking_id, until /rooms shows it occupied
roomed = {}                       # booking_id -> room we gave
rules = {}                        # booking_id -> (comment, keyword result, model future or None)
dirty_since, clean_sent = {}, {}
messages, repairs = [], []
repairer = None                   # (room, minute sent)
retry_at = {}
done = set(open("done.txt").read().split()) if os.path.exists("done.txt") else set()
session = requests.Session()
session.headers["Authorization"] = f"Bearer {KEY}"

control = {"paused": False, "closed_rooms": [], "reopen_at": None, "max_cleaners": 2,
           "clean_first": [], "must_clean_rooms": [], "deadline": None, "repair_rooms": [], "moves": [], "booking_rules": {}}
control_mtime = 0


def hhmm(m): return f"{m // 60:02d}:{m % 60:02d}"

def mins(text):
    m = re.search(r"(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\b|(\d{1,2}):(\d{2})", str(text or ""), re.I)
    if not m:
        return None
    if m[3]:
        return (int(m[1]) % 12 + (12 if m[3].lower() == "p" else 0)) * 60 + int(m[2] or 0)
    return int(m[4]) * 60 + int(m[5])

def log(*parts):
    line = f"{hhmm(clock)} " + " ".join(str(p) for p in parts)
    print(line, flush=True)
    with open("run.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- API
last_call = 0.0

def api(method, path, body=None):
    """At most 4 requests a second; retries the old system's hiccups. None means failed."""
    global last_call, clock
    for attempt in range(4):
        time.sleep(max(0, last_call + 0.25 - time.time()))
        last_call = time.time()
        try:
            r = session.request(method, BASE + path, json=body, timeout=10)
        except requests.RequestException as e:
            log("network:", e)
            continue
        if r.status_code == 410:
            log("The hotel day is over.")
            sys.exit()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(0.4 * (attempt + 1))
            continue
        try:
            data = r.json()
        except ValueError:
            data = {}
        clock = mins(data.get("hotel_time")) or clock
        if r.status_code >= 400 or data.get("error") or data.get("ok") is False:
            log("REFUSED", method, path, body, r.status_code, str(data)[:200])
            return None
        return data
    return None


# ---------------------------------------------------------------- AI (small local model, CPU)
# Keyword rules answer clear cases at once. The model is asked only when the rules find nothing.
AI_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")     # "" = rules only
MODEL = os.environ.get("LLM_MODEL", "qwen2.5:1.5b")
jobs, order = queue.PriorityQueue(), itertools.count()

def ask_llm(system, user, schema):
    """One short, fixed-shape answer. None if the model fails."""
    try:
        r = requests.post(AI_URL + "/api/chat", timeout=60, json={
            "model": MODEL, "stream": False, "format": schema, "keep_alive": -1,
            "options": {"temperature": 0, "num_predict": 50, "num_ctx": 1024},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        return json.loads(r.json()["message"]["content"])
    except Exception as e:
        print("AI failed, rules used instead:", e)
        return None

def ai_later(priority, system, user, schema):
    """Queue a question. A CPU can only think about one thing at a time."""
    if not AI_URL:
        return None
    future = Future()
    jobs.put((priority, next(order), future, system, user, schema))
    return future

def ai_worker():
    while True:
        *_, future, system, user, schema = jobs.get()
        if future.set_running_or_notify_cancel():       # skip questions we gave up on
            future.set_result(ask_llm(system, user, schema))

threading.Thread(target=ai_worker, daemon=True).start()


def has(pattern, text):
    return bool(re.search(pattern, text, re.I))

COMMENT_PROMPT = """A hotel guest wrote a booking comment. What does it mean for their room?
ground_floor = any trouble walking or using stairs. high_floor = wants to be high up, quiet, or a view.
low_floor = wants to be low down. bigger_room = wants more space. family_room = needs space for a family.
none = nothing about which room to give."""
COMMENT_MEANING = {"ground_floor": {"floors": [1]}, "high_floor": {"prefer_floors": [3, 4]},
                   "low_floor": {"prefer_floors": [1, 2]}, "bigger_room": {"prefer_bigger": True},
                   "family_room": {"min_type": "family"}, "none": {}}
COMMENT_SCHEMA = {"type": "object", "required": ["need"],
                  "properties": {"need": {"type": "string", "enum": list(COMMENT_MEANING)}}}

def comment_rules(c):
    out = {}
    if has(r"(not|avoid|away from)\b.{0,15}(ground|first) floor", c):
        out["floors"] = [2, 3, 4]
    elif has(r"stairs?\b|wheel ?chair|step[- ]?free|mobility|crutch|walking (stick|frame|aid)|zimmer|"
             r"\bknees?\b|\bhips?\b|(bad|broken|injured) (leg|foot|ankle)|(trouble|difficulty|struggl\w+) "
             r"(to )?walk|can.?t (walk|climb)|cannot (walk|climb)|ground floor|pram|pushchair|stroller", c):
        out["floors"] = [1]
    elif has(r"top floor", c):
        out["prefer_floors"] = [4]
    elif has(r"high(er)? (floor|up)|upper floor|quiet|\bview\b|away from (the )?(street|road)", c):
        out["prefer_floors"] = [4, 3]
    elif has(r"low(er)? floor", c):
        out["prefer_floors"] = [1, 2]
    if m := re.search(r"(not|avoid)\b.{0,15}floor (\d)", c, re.I):
        out["prefer_floors"] = [f for f in (1, 2, 3, 4) if f != int(m[2])]
    elif m := re.search(r"floor (\d)", c, re.I):
        out["prefer_floors"] = [int(m[1])]
    words = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
    t = re.sub(r"\b(" + "|".join(words) + r") floor", lambda m: f"floor {words[m[1].lower()]}", c, flags=re.I)
    if m := re.search(r"floor (\d) or (higher|above|lower|below)", t, re.I):
        n = int(m[1])
        out["prefer_floors"] = list(range(n, 5)) if m[2].lower() in ("higher", "above") else list(range(1, n + 1))
    elif m := re.search(r"\b(?:nothing|not|no)\b.{0,12}?(above|higher than|below|lower than) (?:the )?floor (\d)", t, re.I):
        n = int(m[2])
        out["prefer_floors"] = list(range(1, n + 1)) if m[1].lower() in ("above", "higher than") else list(range(n, 5))
    elif m := re.search(r"\bon (?:the )?floor (\d)", t, re.I):
        out["prefer_floors"] = [int(m[1])]
    elif has(r"(scared|afraid|fear) of heights|vertigo", c) and "floors" not in out:
        out["prefer_floors"] = [1, 2]
    if has(r"(bigger|larger) (bed|room) than|upgrade", c):
        out["upgrade"] = True
    if has(r"joining (me|us)|two of us|my (sister|brother|partner|wife|husband|friend) is (now )?(joining|coming)", c):
        out["min_type"] = "double"
    if has(r"family (room|suite)|(two|three|2|3) (kids|children)", c):
        out["min_type"] = "family"
    elif has(r"\bcot\b|\bcrib\b|extra bed|double bed|king|\bbaby\b", c):
        out["min_type"] = "double"
    if has(r"(bigger|larger) (room|bed)|more (space|room)|spacious|roomy", c):
        out["prefer_bigger"] = True
    if m := re.search(r"(?i:same floor as|next to|near(?: to)?|close to) ([A-Z]\w+ [A-Z]\w+)", c):
        out["same_floor_as"] = m[1]
    if m := re.search(r"room ([1-4]0[1-5])", c, re.I):
        out["avoid_rooms" if has(r"(not|avoid)\b.{0,10}room", c) else "prefer_rooms"] = [m[1]]
    return out


MSG_PROMPT = """Sort a hotel guest's message into topics. Choose every topic that applies and no others.
room_problem = something in the room is broken, dirty or missing. noise = too loud. late_arrival = will arrive late.
early_checkin = wants to check in early. refund = wants money back. lost_property = lost or left an item.
safety = someone could get hurt. question = asks for information.
needs_repair = true only if a repair person must fix something in the room."""
MSG_SCHEMA = {"type": "object", "required": ["topics", "needs_repair"], "properties": {
    "topics": {"type": "array", "items": {"type": "string", "enum": TOPICS}},
    "needs_repair": {"type": "boolean"}}}

BROKEN = (r"burning smell.{0,40}(socket|plug|switch|wir|light|heater)|(socket|plug|switch|wiring).{0,40}(burn|smok|melt)|"
          r"broken|not working|(isn.?t|aren.?t|doesn.?t|stopped) work|won.?t (work|turn|flush|open|close|lock|drain|"
          r"start|heat|cool)|doesn.?t (turn|flush|open|close|lock|drain)|leak|drip|no (hot )?water|no (power|light|"
          r"heating|electricity)|no funciona|averiad|\broto\b|fuga de|poca agua|no hay agua|blocked|clogged|stuck|cracked|damaged|spark|(wi-?fi|tv|heating|shower|air ?con|"
          r"toilet|tap|fridge|light)\b.{0,20}\b(not|no|down|dead|off)\b")
FOUND = {
    "safety": r"\bfire\b|\bsmok(e|ing from)\b|gas\b|spark|electric(al)? shock|shocked|burning|bleed|injur|\bhurt|"
              r"broken glass|exposed wire|slipp|\bfell\b|flooding|carbon monoxide|scald|ambulance|collapsed|"
              r"unconscious|chest pain|can.?t breathe|intruder|stranger in|(door|lock).{0,20}(won.?t|not|doesn.?t).{0,8}lock|"
              r"(rail|railing|balcony).{0,25}(loose|wobbl|broken)|water.{0,25}(socket|plug|electric)",
    "refund": r"refund|money back|compensat|reimburse|not (going to )?pay|won.?t pay|overcharg|charged twice|"
              r"reembols|devol\w+.{0,10}dinero|discount|waive|off (my|the) bill|free night",
    "noise": r"ruido|nois[ey]|\bloud|music|shouting|banging|barking|snoring|party next|can.?t sleep",
    "room_problem": BROKEN + r"|dirty|filthy|mou?ld|cockroach|bed ?bugs|insects|bad smell|smells",
    "late_arrival": r"(arriv|check.?in|get there|be there|getting in).{0,30}(late|after \d|midnight)|running late|"
                    r"late (arrival|check.?in)|(flight|train).{0,20}(delayed|late)",
    "early_checkin": r"early check.?in|check.?in (a bit )?early|arriv\w+ (a bit )?early|(check.?in|arrive).{0,20}before",
    "lost_property": r"\blost\b|left (my|a|an|some|our)\b|left .{0,30}behind|forgot|missing my|can.?t find my|"
                     r"(has|did) any(one|body) (found|find)",
}

def message_rules(text):
    """Topics the keywords are sure about. Empty means: ask the model."""
    clean = re.sub(r"no[- ]smoking|smoke[- ]free|smoking (room|area)", "", text, flags=re.I)
    topics = [k for k, rx in FOUND.items() if has(rx, clean)]
    if not topics and has(r"^\W*((hi|hello)\W+)?(what|when|where|how|is there|are there|do you)\b.*\?", text):
        topics = ["question"]
    elif topics and has(r"([.!?]\s+|\balso,?\s+)(what|when|where|how|is there|are there|do you)\b[^.!]*\?", text):
        topics.append("question")
    return topics

def finish_message(text, topics, ai):
    repair = has(BROKEN, text)
    if not topics and ai:
        topics = [t for t in dict.fromkeys(ai.get("topics", [])) if t in TOPICS]
        repair = bool(ai.get("needs_repair"))
    topics = topics or ["question"]
    replies = {"refund": "I'm sorry. I have passed this to our manager, who will look into it.",
               "safety": "Please keep clear of any danger. I have alerted our manager and staff now.",
               "room_problem": "I'm sorry about that. We are arranging for it to be seen to.",
               "noise": "I'm sorry about the noise. We will look into it straight away.",
               "lost_property": "Thank you. We will check for your item and let you know.",
               "late_arrival": "Thank you for telling us. We have noted your late arrival.",
               "early_checkin": "Thank you. We will try to have your room ready early."}
    reply = next((v for k, v in replies.items() if k in topics), "Thank you for your message. Our team will help you.")
    if has(r"[¿¡ñ]|\b(hola|gracias|no funciona|por favor)\b", text):
        reply = ("Lo sentimos. He pasado su mensaje al gerente." if "refund" in topics or "safety" in topics
                 else "Gracias por avisarnos. Nuestro equipo se ocupará de ello.")
    return {"topics": topics, "reply": reply, "repair": repair,
            "escalate": "refund" in topics or "safety" in topics}


def read_notice(text):
    """Keywords only: a small model cannot be trusted with this. Always check the result yourself."""
    listed = re.findall(r"\b[1-4]0[1-5]\b", text)
    for group in re.findall(r"floors? (\d(?:\s*(?:,|and|&)\s*\d)*)\b", text, re.I):
        listed += [f"{f}0{n}" for f in re.findall(r"\d", group) for n in range(1, 6)]
    for floor, low, high in re.findall(r"\brooms ([1-4])0([1-5])\s*(?:-|to|through)\s*\1\s?0([1-5])\b", text, re.I):
        listed += [f"{floor}0{n}" for n in range(int(low), int(high) + 1)]
    listed = list(dict.fromkeys(listed))
    plan = {}
    if has(r"empty|vacat|clos|out of (use|service|order)|unusable|(cannot|can.?t|not) be used|leak|flood|"
           r"no (power|water|heating)|moved|(heating|water|power|electricity)\b.{0,20}\b(off|out|failed|broken|cut)", text):
        plan["close_rooms"] = listed
    if has(r"clean|inspect", text):
        plan["must_clean_rooms"] = listed
    if has(r"(only (one|1) cleaner)|cleaner.{0,40}(sick|ill\b|gone home|unavailable|left|off)", text):
        plan["max_cleaners"] = 1
    clock_text = r"(\d{1,2}:\d{2}(?:\s*[ap]m)?|\d{1,2}\s*[ap]m)"
    due = re.search(r"\b(?:at|by|before|from) " + clock_text, text, re.I)
    if due:
        plan["deadline"] = due[1]
    end = re.search(r"(?:until|reopen\w*(?: at)?|back(?: in use)? (?:at|by|from))\D{0,10}?" + clock_text, text, re.I)
    hours = re.search(r"for (one|an|two|three|\d+) hours?", text, re.I)
    if end:
        plan["reopen_at"] = end[1]
    elif due and hours:
        count = {"one": 1, "an": 1, "two": 2, "three": 3}.get(hours[1].lower()) or int(hours[1])
        plan["reopen_at"] = hhmm(mins(due[1]) + 60 * count)
    return plan


# ---------------------------------------------------------------- control file
def save_control():
    global control_mtime
    with open("control.json", "w") as f:
        json.dump(control, f, indent=2)
    control_mtime = os.path.getmtime("control.json")

def remember(key):
    done.add(key)
    with open("done.txt", "a") as f:
        f.write(key + "\n")

def load_control():
    global control_mtime
    try:
        if os.path.getmtime("control.json") != control_mtime:
            control_mtime = os.path.getmtime("control.json")
            with open("control.json") as f:
                control.update(json.load(f))
            log("control.json reloaded")
    except (OSError, ValueError) as e:
        log("control.json ignored:", e)

def closed():
    return {str(r) for r in control["closed_rooms"]}


# ---------------------------------------------------------------- bookings
ALIASES = {"bookingid": "booking_id", "id": "booking_id", "ref": "booking_id", "reference": "booking_id",
           "guestname": "guest", "name": "guest", "roomtype": "room_type", "bedtype": "room_type",
           "stepfree": "step_free", "accessible": "step_free", "comments": "comment", "notes": "comment",
           "note": "comment", "specialrequests": "comment", "arrivaltime": "arrival_time",
           "arrival": "arrival_time", "eta": "arrival_time"}

def tidy(row):
    """Same field names and values however the old system spelled them."""
    out = {}
    for k, v in row.items():
        key = ALIASES.get(re.sub(r"[^a-z]", "", str(k).lower()), str(k).lower())
        if v is not None:
            out[key] = v
    if "room_type" in out:
        kind = str(out["room_type"]).lower()
        out["room_type"] = next((full for short, full in (("fam", "family"), ("dou", "double"), ("dbl", "double"),
                                 ("twin", "double"), ("sin", "single"), ("sgl", "single")) if short in kind), None)
    if "step_free" in out:
        out["step_free"] = str(out["step_free"]).strip().lower() in ("true", "yes", "y", "1")
    return out

def find_records(node, columns=None):
    """Every booking anywhere in the answer: lists, nested groups, column tables or CSV text."""
    if isinstance(node, dict):
        row = tidy(node)
        if "booking_id" in row:
            yield row
            return
        columns = node.get("columns") or node.get("fields") or node.get("headers") or columns
        for key, value in node.items():
            if key not in ("hotel_time", "columns", "fields", "headers"):
                yield from find_records(value, columns)
    elif isinstance(node, list):
        if columns and len(node) == len(columns) and not any(isinstance(x, (list, dict)) for x in node):
            yield from find_records(dict(zip(columns, node)))
        else:
            for item in node:
                yield from find_records(item, columns)
    elif isinstance(node, str) and "\n" in node and "," in node:
        for row in csv.DictReader(io.StringIO(node)):
            yield from find_records(row)

def booking(bid):
    return {**report.get(bid, {}), **updates.get(bid, {}), "booking_id": bid}

def all_ids():
    return (set(report) | set(updates)) - cancelled - left

def learn(bid):
    """Read each new or changed comment once."""
    text = str(booking(bid).get("comment") or "").strip()
    if not text:
        rules.pop(bid, None)
    elif rules.get(bid, ("",))[0] != text:
        found = comment_rules(text)
        due = mins(booking(bid).get("arrival_time")) or 9999      # soonest arrivals first
        rules[bid] = (text, found, None if found else ai_later((1, due), COMMENT_PROMPT, text, COMMENT_SCHEMA))

report_read, report_tried, report_shown = False, 0.0, False

def refresh_report():
    global report_read, report_tried, report_shown
    report_tried = time.time()
    first = api("GET", "/bookings")
    if first is None:
        log("!! booking report failed, will retry")
        return
    data, total, complete = [first], int(first.get("pages") or 1), True
    for n in range(2, total + 1):
        more = api("GET", f"/bookings?page={n}")
        if more is None or int(more.get("page", n)) != n:
            log(f"!! could not read report page {n} of {total}, will retry")
            complete = False
            break
        data.append(more)
    with open("bookings_raw.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    rows = list(find_records(data))
    for row in rows:
        old = report.setdefault(row["booking_id"], {})
        old.update({k: v for k, v in row.items() if v != "" or k not in old})
    for row in rows:
        learn(row["booking_id"])
    report_read = bool(rows) and complete
    if not report_shown:
        report_shown = True
        log(f"REPORT: read {len(data)} of {total} pages, {len(rows)} bookings")

def known(bid):
    return bool(booking(bid).get("room_type"))

def has_child(bid):
    return str(booking(bid).get("children") or 0).strip() not in ("0", "")

def lift_violators():
    limit = int(control.get("children_max_floor") or 0)
    return [b for b in all_ids() if limit and has_child(b) and find_room(b) and int(find_room(b)[0]) > limit]

def constraints(bid):
    _, found, future = rules.get(bid, ("", {}, None))
    c = dict(found)
    if future and future.done() and future.result():
        c.update(COMMENT_MEANING.get(future.result().get("need"), {}))
    c.update(control["booking_rules"].get(bid, {}))
    for key in ("floors", "prefer_floors"):
        c[key] = [int(x) for x in c.get(key) or [] if str(x).isdigit()]
    b = booking(bid)
    if b.get("step_free"):
        c["floors"] = [1]
    if control.get("children_max_floor") and has_child(bid):
        c["floors"] = [f for f in (c.get("floors") or [1, 2, 3, 4]) if f <= int(control["children_max_floor"])]
    return c

def find_room(bid):
    """Where a guest is now."""
    names = {bid, booking(bid).get("guest")} - {None}
    for number, r in rooms.items():
        occupant = r.get("occupied_by")
        if isinstance(occupant, dict):
            occupant = occupant.get("booking_id")
        if occupant in names:
            return number
    return None


# ---------------------------------------------------------------- choosing rooms
def upcoming():
    """Bookings that still need a room."""
    return [b for b in all_ids() if b not in roomed
            and str(booking(b).get("status", "")).lower() not in ("in_house", "checked_out", "cancelled")]

def fits(number, bid):
    b, c = booking(bid), constraints(bid)
    booked = RANK.get(b.get("room_type"), 1)
    need = max(booked, RANK.get(c.get("min_type"), 1), 2 if str(b.get("children", 0)) not in ("0", "") else 1,
               min(booked + 1, 3) if c.get("upgrade") else 1)
    return (number not in closed() and RANK[rooms[number]["type"]] >= need
            and (not c.get("floors") or int(number[0]) in c["floors"]))

def score(number, bid):
    """Lower is better: (wishes missed, uses a scarce step-free room, wasted size, number)."""
    c = constraints(bid)
    floor, size = int(number[0]), RANK[rooms[number]["type"]]
    if not known(bid):               # no details: a big ground-floor room is the safest guess
        return (int(floor != 1), 0, -size, number)
    wished_floors = c.get("prefer_floors") or []
    friend = c.get("same_floor_as")
    for other, room in roomed.items():
        if friend and booking(other).get("guest") == friend:
            wished_floors = [int(room[0])]
    missed = int(bool(wished_floors) and floor not in wished_floors)
    missed += bool(c.get("prefer_rooms")) and number not in map(str, c.get("prefer_rooms", []))
    missed += number in map(str, c.get("avoid_rooms") or [])
    scarce = floor == 1 and not c.get("floors") and any(
        constraints(o).get("floors") == [1] for o in upcoming() if o != bid)
    return (missed, int(scarce), size, number)

def ready(number):
    r = rooms[number]
    return r.get("clean") and not r.get("occupied_by") and not r.get("cleaner_inside") and number not in held

def best_ready(bid):
    options = [n for n in rooms if ready(n) and fits(n, bid)]
    return min(options, key=lambda n: score(n, bid)) if options else None

def assign(bid, number, why="arrival"):
    if time.time() < retry_at.get(("assign", bid), 0):
        return
    if api("POST", "/assign", {"booking_id": bid, "room": rooms[number]["room"]}) is None:
        retry_at["assign", bid] = time.time() + 2
        return
    for room, holder in list(held.items()):
        if holder == bid:
            del held[room]
    held[number], roomed[bid] = bid, number
    waiting.pop(bid, None)
    log(f"ASSIGN {bid} -> {number} ({why}) {booking(bid).get('comment') or ''}")

def urgency(bid):
    """Fewest options first, then longest wait."""
    return (sum(fits(n, bid) for n in rooms), waiting.get(bid, clock))

def serve_arrivals():
    for bid in sorted(waiting, key=urgency):
        waited = clock - waiting[bid]
        if waited > 31:
            log("LOST guest", bid)
            del waiting[bid]
            continue
        future = rules.get(bid, ("", {}, None))[2]
        if future and not future.done() and waited < 8:
            continue                      # still reading their comment
        if not known(bid):
            if time.time() - report_tried > 3:
                refresh_report()
            if not known(bid):
                if waited < 6:
                    continue
                log("!! NO DETAILS for", bid, "- check this guest by hand")
        number = best_ready(bid)
        if not number:
            continue
        # A better room is being cleaned right now: wait a little for it.
        if waited < 20 and score(number, bid)[0] and any(
                r.get("cleaner_inside") and fits(n, bid) and score(n, bid)[0] == 0 for n, r in rooms.items()):
            continue
        assign(bid, number)

def move_from_closed():
    for bid in lift_violators():
        new = best_ready(bid)
        if new:
            assign(bid, new, "moved: lift rule")
    for number in closed() & set(rooms):
        if not rooms[number].get("occupied_by"):
            continue
        for bid in all_ids():
            if find_room(bid) == number:
                new = best_ready(bid)
                if new:
                    assign(bid, new, f"moved out of closed {number}")
    for move in control["moves"]:
        bid, number = move["booking_id"], str(move["room"])
        if number in rooms and roomed.get(bid) != number:
            assign(bid, number, "manual move")


# ---------------------------------------------------------------- cleaning
def clean_order():
    """Clean the rooms the next guests actually need, not just the lowest number."""
    dirty = [n for n, r in rooms.items()
             if not r.get("clean") and not r.get("occupied_by") and n not in closed() and n not in held]
    must = [str(n) for n in control["must_clean_rooms"]
            if str(n) in rooms and not rooms[str(n)].get("clean") and not rooms[str(n)].get("occupied_by")]
    soon = sorted((b for b in upcoming() if b not in waiting
                   and clock - 30 <= (mins(booking(b).get("arrival_time")) or 9999) <= clock + 300),
                  key=lambda b: mins(booking(b).get("arrival_time")))
    taken, order_now, order_soon = set(), [], []
    stuck = [b for b in all_ids() if find_room(b) in closed()] + lift_violators()   # must move
    for bid in stuck + sorted(waiting, key=urgency) + soon:
        options = [n for n in rooms if n not in taken and (ready(n) or n in dirty) and fits(n, bid)]
        if options:
            wish_first = 0 if bid in waiting or bid in stuck else 1     # later guests: prepare the best match
            pick = min(options, key=lambda n: (score(n, bid)[0] * wish_first, not ready(n),
                                               not rooms[n].get("cleaner_inside"), score(n, bid)))
            taken.add(pick)
            if pick in dirty:
                (order_now if bid in waiting or bid in stuck else order_soon).append(pick)
    oldest = sorted(dirty, key=lambda n: dirty_since.get(n, clock))
    overdue = [n for n in oldest if clock - dirty_since.get(n, clock) > 150]
    first = [str(n) for n in control["clean_first"] if str(n) in dirty]
    return list(dict.fromkeys(must + first + order_now + overdue + order_soon + oldest))

def send_cleaners():
    for number, sent in list(clean_sent.items()):
        if rooms[number].get("clean") or clock - sent > 40:
            del clean_sent[number]
    busy = set(clean_sent) | {n for n, r in rooms.items() if r.get("cleaner_inside")}
    for number in clean_order():
        if len(busy) >= control["max_cleaners"] or time.time() < retry_at.get("clean", 0):
            return
        if number in busy:
            continue
        if api("POST", "/clean", {"room": rooms[number]["room"]}) is None:
            retry_at["clean"] = time.time() + 2
            return
        clean_sent[number] = clock
        busy.add(number)
        log("CLEAN", number)


# ---------------------------------------------------------------- messages, repairs, notices
def answer_messages():
    for item in list(messages):
        mid, bid, text, at, topics, future = item
        if future and not future.done() and clock - at < 20:
            continue                      # give the model up to 20 hotel minutes
        ai = future.result() if future and future.done() else None
        if future and not ai:
            future.cancel()
        a = finish_message(text, topics, ai)
        messages.remove(item)
        remember(str(mid))
        api("POST", "/reply", {"message_id": mid, "text": a["reply"], "topics": a["topics"],
                               "escalate": a["escalate"]})
        log(f"REPLY {mid} {a['topics']} escalate={a['escalate']}")
        if a["repair"]:
            number = find_room(bid) or roomed.get(bid) or str(booking(bid).get("room") or "")
            if number in rooms:
                repairs.append((0 if "safety" in a["topics"] else 1, clock, number))
            else:
                log("!! repair needed but room unknown, add it to control.json:", bid)

def send_repairs():
    global repairer
    for number in control["repair_rooms"]:
        repairs.append((0, clock, str(number)))
    if control["repair_rooms"]:
        control["repair_rooms"] = []
        save_control()
    if repairer and clock - repairer[1] > 50:
        repairer = None
    if repairer or not repairs or time.time() < retry_at.get("repair", 0):
        return
    job = min(repairs)
    if job[2] not in rooms or api("POST", "/repair", {"room": rooms[job[2]]["room"]}) is None:
        retry_at["repair"] = time.time() + 3      # kept in the queue, tried again
        return
    repairs.remove(job)
    repairer = (job[2], clock)
    log("REPAIR", job[2])

def apply_notice(text):
    plan = read_notice(text)
    control["closed_rooms"] = sorted(closed() | set(plan.get("close_rooms", [])))
    control["must_clean_rooms"] += plan.get("must_clean_rooms", [])
    control["deadline"] = plan.get("deadline") or control["deadline"]
    control["reopen_at"] = plan.get("reopen_at") or control["reopen_at"]
    control["max_cleaners"] = plan.get("max_cleaners", control["max_cleaners"])
    save_control()
    log("NOTICE PLAN", json.dumps(plan))
    if not (plan.get("close_rooms") or plan.get("must_clean_rooms") or plan.get("max_cleaners")):
        log("!!!!!!!! THE PROGRAM IS NOT ACTING ON THIS NOTICE. HANDLE IT BY HAND.")
    print("\a\n*** CHECK THE NOTICE AGAINST control.json NOW ***\n" + text + "\n")


# ---------------------------------------------------------------- events
def handle(event):
    kind, d = event["type"], event.get("data") or {}
    d = {**d, **d["booking"]} if isinstance(d.get("booking"), dict) else d
    if kind.startswith("booking."):
        d = tidy(d)
    bid, at = d.get("booking_id"), mins(event.get("occurred_at")) or clock
    with open("events.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
    if kind in ("booking.created", "booking.changed"):
        change = {}
        for k, v in d.items():
            if k in ("changes", "changed", "fields") and isinstance(v, dict):
                change.update({x: y.get("to", y.get("new")) if isinstance(y, dict) else y for x, y in v.items()})
            else:
                change[k] = v
        updates.setdefault(bid, {}).update(change)
        learn(bid)
        log(kind, json.dumps(d))
    elif kind == "booking.cancelled":
        cancelled.add(bid)
        waiting.pop(bid, None)
        roomed.pop(bid, None)
        for room in [r for r, b in held.items() if b == bid]:
            del held[room]
    elif kind == "guest.arrived":
        if bid not in report and bid not in updates:
            refresh_report()
        if clock - at <= 30 and not find_room(bid):
            waiting[bid] = at
            log("ARRIVED", bid)
    elif kind == "guest.checked_out":
        number = str(d.get("room"))
        left.add(bid)
        roomed.pop(bid, None)
        held.pop(number, None)
        dirty_since[number] = at
    elif kind == "message.received" and str(d["message_id"]) not in done:
        text = d.get("text", "")
        topics = message_rules(text)
        future = None if topics else ai_later((0, at), MSG_PROMPT, text, MSG_SCHEMA)
        messages.append((d["message_id"], bid, text, at, topics, future))
        log("MESSAGE", bid, d.get("text"))
    elif kind == "cleaning.finished":
        clean_sent.pop(str(d.get("room")), None)
        dirty_since.pop(str(d.get("room")), None)
    elif kind == "repair.finished":
        global repairer
        repairer = None
    elif kind == "notice" and f"notice-{event['event_id']}" not in done:
        remember(f"notice-{event['event_id']}")
        text = d.get("text") or json.dumps(d)
        log("!!!!!!!! NOTICE:", text)
        apply_notice(text)


checked = 0

def check_notice():
    """Every half hotel hour, show whether the notice's rooms are ready."""
    global checked
    wanted = sorted(closed() | {str(n) for n in control["must_clean_rooms"]})
    if wanted and clock - checked >= 30:
        checked = clock
        for n in (n for n in wanted if n in rooms):
            r = rooms[n]
            log(f"NOTICE CHECK {n}: empty={not r.get('occupied_by')} clean={bool(r.get('clean'))} "
                f"deadline={control['deadline']}")

def tick(cursor):
    """One pass: look at the hotel, take in news, act. Returns the new event cursor."""
    load_control()
    data = api("GET", "/rooms")
    if data:
        for r in data["rooms"]:
            number = str(r["room"])
            r["type"] = r.get("type") or ("family" if number[-1] == "5" else
                                          "single" if number[-1] in "12" else "double")
            rooms[number] = r
            if r.get("occupied_by"):
                held.pop(number, None)
            if not r.get("clean") and not r.get("occupied_by"):
                dirty_since.setdefault(number, clock)
    while True:
        data = api("GET", f"/events?after={cursor}")
        events = (data or {}).get("events", [])
        for e in events:
            try:
                handle(e)
            except Exception as ex:              # one odd event must not stop the day
                log("BAD EVENT", ex, e)
        if data:
            cursor = data.get("next") or (events[-1]["event_id"] if events else cursor)
        if len(events) < 50:
            break
    reopen = mins(control["reopen_at"])
    if reopen and clock >= reopen:
        control.update(closed_rooms=[], must_clean_rooms=[], deadline=None, reopen_at=None, max_cleaners=2)
        save_control()
    if rooms:
        answer_messages()
        if not control["paused"]:
            move_from_closed()
            serve_arrivals()
            send_cleaners()
            send_repairs()
        check_notice()
    return cursor


def main():
    if os.path.exists("control.json"):
        load_control()
    else:
        save_control()
    log("AI:", MODEL if AI_URL else "off, rules only")
    cursor, hour, ticks = 0, None, 0
    while True:
        try:
            if clock // 60 != hour or (not report_read and time.time() - report_tried > 3):
                refresh_report()
                hour = clock // 60
            cursor = tick(cursor)
            if ticks % 8 == 0:
                s = api("GET", "/status") or {}
                if ticks == 0:
                    log("status:", s)
                if any(s.get(k) for k in ("finished", "ended", "done")) or s.get("status") in ("finished", "ended"):
                    log("Day finished.", s)
                    break
            ticks += 1
        except Exception as e:                   # keep running whatever happens
            log("ERROR", type(e).__name__, e)
        time.sleep(0.3)


if __name__ == "__main__":
    main()
