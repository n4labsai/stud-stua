"""High-diversity deterministic STUD/STUA dataset generator with exact calendar math.

Generates thousands of realistic spoken English utterances paired with 100%-validated
STUD records and STUA actions across all 8 schemas, 11 tools, 4 custom pluggable domains,
multi-intent utterances, spoken self-corrections, and no-action chitchat negatives.
Works completely offline (no Gemini API key required).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from stud.datagen.gen_text import (
    CUSTOM_DOMAIN_TEMPLATES,
    SPEAKER_STYLES,
    generate_seed_dataset,
    random_reference_time,
    split_dataset,
    write_jsonl,
)
from stud.registry import (
    Registry,
    validate_against_parameters,
    validate_stud_record,
    validate_stua_action,
)

FIRST_NAMES = [
    "Alex", "Priya", "Maya", "Tom", "Sarah", "David", "Elena", "Sam", "Nadia", "Liam",
    "Kenji", "Sofia", "Omar", "Chloe", "Rohan", "Hannah", "Lucas", "Aisha", "Ben", "Zoe",
    "Daniel", "Mei", "Carlos", "Rachel", "Arjun", "Grace", "Noah", "Fatima", "Mom", "Dad",
]
LAST_NAMES = [
    "Patel", "Chen", "Kim", "Garcia", "Nguyen", "Miller", "Okafor", "Rossi", "Singh",
    "Park", "Lopez", "Brown", "Ali", "Tan", "Martin", "Kowalski", "Santos", "Wilson",
]
LOCATIONS = [
    "Nopa", "Blue Bottle", "the downtown office", "Conference Room B", "Main Street Clinic",
    "Terminal 2", "Cafe Roma", "Central Library", "the gym", "WeWork Floor 4",
    "Tartine", "Dr. Lin's office", "Zoom", "the Westside branch", "Union Square",
]
MERCHANTS = [
    ("Chipotle", "food"), ("Trader Joe's", "groceries"), ("Whole Foods", "groceries"),
    ("Uber", "transport"), ("Lyft", "transport"), ("Starbucks", "food"),
    ("Blue Bottle", "food"), ("Target", "shopping"), ("Amazon", "shopping"),
    ("CVS Pharmacy", "health"), ("Walgreens", "health"), ("Shell", "transport"),
    ("AMC Theatres", "entertainment"), ("Sweetgreen", "food"), ("Delta Airlines", "travel"),
    ("Costco", "groceries"), ("IKEA", "shopping"), ("Local Bakery", "food"),
    ("City Water Utility", "utilities"), ("Netflix", "entertainment"),
]
GROCERY_ITEMS = [
    "oat milk", "sourdough bread", "avocados", "eggs", "spinach", "Greek yogurt",
    "coffee beans", "bananas", "olive oil", "pasta", "lemons", "chicken breast",
    "cherry tomatoes", "sparkling water", "almond butter", "rice", "paper towels", "garlic",
]
WORK_TASKS = [
    "finish the Q2 slide deck", "review the pull request", "send the invoice to accounting",
    "update the roadmap doc", "book flights for Berlin", "prep notes for the client demo",
    "file the expense report", "reply to HR about benefits", "clean up the staging database",
    "order replacement laptop charger", "draft the release changelog", "renew the domain name",
]
HOME_TASKS = [
    "renew my passport", "water the balcony plants", "call the landlord about the sink",
    "drop off the dry cleaning", "pick up prescription from CVS", "buy a birthday gift for Mom",
    "schedule the car oil change", "pack for the weekend trip", "take out the recycling",
    "replace the smoke detector battery", "pay the electricity bill", "clean the coffee grinder",
]
REMINDER_ACTIONS = [
    "call Mom", "take my vitamins", "submit the tax form", "pick up the dry cleaning",
    "check the oven", "join the standup", "water the plants", "move the car for street sweeping",
    "send the signed contract", "pay rent", "feed the cat", "charge my watch",
    "back up my laptop", "reply to the recruiter", "stretch for five minutes", "bring my umbrella",
]
EVENT_TITLES = [
    "Dentist appointment", "Design review", "1-on-1 sync", "Lunch", "Coffee catch-up",
    "Product kickoff", "Quarterly planning", "Physio session", "Dinner", "Interview panel",
    "Board prep", "Sprint retrospective", "Vet visit", "Yoga class", "Tax advisor call",
]
MSG_BODIES = [
    "I'll be ten minutes late", "Just landed, heading out now", "Are we still on for tonight?",
    "The slides are uploaded", "Can you send me the address?", "Running a bit behind, start without me",
    "Picked up groceries on the way home", "Thanks for today, let's catch up soon",
    "Did you get my earlier email?", "Let's push our call by half an hour",
]
NOTE_SNIPPETS = [
    ("Cabin wifi password is {code}", ["cabin", "wifi"]),
    ("Gate code for the apartment is {code}", ["apartment", "access"]),
    ("Idea for the app: {idea}", ["idea", "product"]),
    ("Book recommendation from {person}: {book}", ["books", "reading"]),
    ("Parking spot level {lvl} row {row}", ["parking"]),
    ("License plate for the rental car is {plate}", ["travel", "car"]),
]
BOOKS = ["The Design of Everyday Things", "Deep Work", "Thinking in Systems", "Project Hail Mary", "Chip War"]
IDEAS = [
    "let users share shopping lists offline", "add voice shortcuts for expenses",
    "auto-archive receipts after thirty days", "show daily sleep trends on the home screen",
    "export calendar events to markdown", "support quick voice tags for notes",
]
FACTS = [
    ("{person}", "allergy", "peanuts", "{person} is allergic to peanuts"),
    ("{person}", "allergy", "shellfish", "{person} can't eat shellfish"),
    ("{person}", "coffee_order", "iced oat latte", "{person}'s usual coffee is an iced oat latte"),
    ("{person}", "birthday", "March 14", "{person}'s birthday is March 14th"),
    ("{person}", "birthday", "October 3", "{person}'s birthday is October 3rd"),
    ("{person}", "shirt_size", "medium", "{person} wears a size medium shirt"),
    ("{person}", "timezone", "CET", "{person} lives in Central European Time"),
    ("{person}", "favorite_cuisine", "Thai food", "{person} loves Thai food"),
]
SEARCH_QUERIES = [
    "Lisbon hotel confirmation", "cabin wifi password", "passport number",
    "dentist receipt", "Q2 OKR notes", "chili recipe", "plumber phone number",
    "flight confirmation", "gift ideas for Dad", "router admin password",
    "gym membership ID", "car insurance policy",
]
CHITCHAT_UTTERANCES = [
    "Honestly the weather has been so weird all week.",
    "Yeah I totally agree, that movie ending caught me off guard.",
    "Man, traffic on the bridge was brutal this morning.",
    "Did you see how packed the coffee shop was today?",
    "I can't believe it's already the end of the month.",
    "Haha yeah, that sounds just like something he would say.",
    "Wait, what was that song playing in the background?",
    "I'm so glad it finally stopped raining outside.",
    "That podcast episode was way longer than I expected.",
    "Let me think about it for a bit, I'm not sure yet.",
    "Oh nice, I've never actually been to that neighborhood before.",
    "Hold on, let me grab my jacket before we head out.",
    "This coffee is actually pretty good today.",
    "No worries at all, we'll figure it out later.",
    "Whoa, look at that sunset out the window.",
    "I forgot how loud this train gets going through the tunnel.",
    "Seriously, why does every software update take twenty minutes?",
    "Sounds good to me, whatever everyone else prefers.",
    "Wait did I leave the window open in the hallway?",
    "Not bad, could be worse I guess.",
    "I was just telling my coworker about that restaurant.",
    "Ugh my legs are still sore from yesterday's hike.",
    "That's hilarious, you have to tell me the rest later.",
    "Hmm I wonder if they changed the menu recently.",
    "Anyway, how was your weekend?",
    "Yeah yeah, I'll check it out whenever I get a chance.",
    "Oh right, I saw an article about that last night.",
    "Man I could really go for some ramen right now.",
    "Wait a second, let me turn the music down.",
    "Alright, see you around!",
]

FILLERS = ["", "", "", "uh ", "um ", "hey ", "oh ", "okay ", "actually "]


def _fmt_spoken_time(hour: int, minute: int, rng: random.Random) -> str:
    if hour == 12 and minute == 0 and rng.random() < 0.6:
        return "noon"
    if hour == 0 and minute == 0:
        return "midnight"
    ampm = "am" if hour < 12 else "pm"
    h12 = hour % 12 or 12
    if minute == 0:
        return rng.choice([f"{h12} {ampm}", f"{h12}:00 {ampm}", f"{h12} o'clock"])
    if minute == 30 and rng.random() < 0.45:
        return rng.choice([f"{h12}:30 {ampm}", f"half past {h12}"])
    return f"{h12}:{minute:02d} {ampm}"


def _pick_relative_day(ref: datetime, rng: random.Random) -> tuple[str, datetime]:
    choice = rng.choice(["today", "tomorrow", "in_days", "weekday"])
    if choice == "today":
        return rng.choice(["today", "later today"]), ref
    if choice == "tomorrow":
        return "tomorrow", ref + timedelta(days=1)
    if choice == "in_days":
        k = rng.randint(2, 6)
        return f"in {k} days", ref + timedelta(days=k)
    # Next occurrence of a weekday 1..7 days ahead
    offset = rng.randint(1, 7)
    target = ref + timedelta(days=offset)
    wd = target.strftime("%A")
    phrase = rng.choice([f"on {wd}", f"this {wd}", f"next {wd}"]) if offset <= 7 else f"on {wd}"
    return phrase, target


def _make_row(
    idx: int,
    transcript: str,
    ref: datetime,
    group: str,
    stud: list[dict[str, Any]],
    stua: list[dict[str, Any]],
    rng: random.Random,
    custom_schemas: list[dict[str, Any]] | None = None,
    custom_tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    transcript = " ".join(transcript.split()).strip()
    if transcript and transcript[0].islower() and rng.random() < 0.7:
        transcript = transcript[0].upper() + transcript[1:]
    uid = hashlib.sha1(f"{idx}|{ref.isoformat()}|{transcript}".encode()).hexdigest()[:12]
    row: dict[str, Any] = {
        "id": f"utt_{uid}",
        "transcript": transcript,
        "style": rng.choice(SPEAKER_STYLES),
        "reference_time": ref.strftime("%Y-%m-%dT%H:%M:%S"),
        "scenario_group": group,
        "stud_records": stud,
        "stua_actions": stua,
    }
    if custom_schemas:
        row["custom_schemas"] = custom_schemas
    if custom_tools:
        row["custom_tools"] = custom_tools
    return row


def _gen_reminder(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    task = rng.choice(REMINDER_ACTIONS)
    rec = rng.choice(["none", "none", "none", "daily", "weekdays", "weekly", "monthly"])
    f = rng.choice(FILLERS)
    if rng.random() < 0.30 and rec == "none":
        mins = rng.choice([10, 15, 20, 30, 45, 60, 90])
        due = ref + timedelta(minutes=mins)
        phr = "an hour" if mins == 60 else (f"{mins} minutes" if mins != 90 else "an hour and a half")
        text = rng.choice([
            f"{f}remind me in {phr} to {task}.",
            f"{f}set a reminder to {task} in {phr}.",
            f"{f}ping me in {phr} so I don't forget to {task}.",
        ])
    else:
        day_phr, day_dt = _pick_relative_day(ref, rng)
        hour = rng.randint(7, 21)
        minute = rng.choice([0, 15, 30, 45])
        due = day_dt.replace(hour=hour, minute=minute, second=0)
        if due <= ref:
            due += timedelta(days=1)
            day_phr = "tomorrow"
        t_phr = _fmt_spoken_time(hour, minute, rng)
        rec_phr = {
            "none": "",
            "daily": " every day",
            "weekdays": " every weekday",
            "weekly": " every week",
            "monthly": " every month",
        }[rec]
        text = rng.choice([
            f"{f}remind me to {task} {day_phr} at {t_phr}{rec_phr}.",
            f"{f}don't let me forget to {task} {day_phr} at {t_phr}{rec_phr}.",
            f"{f}set a reminder for {day_phr} at {t_phr}{rec_phr} to {task}.",
        ])
    due_iso = due.strftime("%Y-%m-%dT%H:%M:%S")
    title = task[0].upper() + task[1:]
    return _make_row(
        idx, text, ref, "reminders_relative",
        stud=[{"type": "reminder", "data": {"text": title, "due_datetime": due_iso, "recurrence": rec}}],
        stua=[{"name": "create_reminder", "arguments": {"text": title, "datetime": due_iso, "recurrence": rec}}],
        rng=rng,
    )


def _gen_calendar(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    base_title = rng.choice(EVENT_TITLES)
    day_phr, day_dt = _pick_relative_day(ref, rng)
    hour = rng.randint(8, 19)
    minute = rng.choice([0, 15, 30, 45])
    start = day_dt.replace(hour=hour, minute=minute, second=0)
    if start <= ref:
        start += timedelta(days=1)
        day_phr = "tomorrow"
    dur = rng.choice([30, 45, 60, 90])
    end = start + timedelta(minutes=dur)
    t_phr = _fmt_spoken_time(hour, minute, rng)
    f = rng.choice(FILLERS)

    use_att = rng.random() < 0.65
    use_loc = rng.random() < 0.55
    use_dur = rng.random() < 0.55

    att = rng.sample(FIRST_NAMES[:-2], k=rng.choice([1, 2])) if use_att else []
    loc = rng.choice(LOCATIONS) if use_loc else None

    title = f"{base_title} with {' and '.join(att)}" if att and base_title in ("Lunch", "Dinner", "Coffee catch-up", "1-on-1 sync") else base_title
    bits = [f"{f}{rng.choice(['schedule', 'book', 'add', 'put'])} {title}"]
    if att and "with " not in title:
        bits.append(f"with {' and '.join(att)}")
    bits.append(f"{day_phr} at {t_phr}")
    if use_dur:
        dur_phr = {30: "for 30 minutes", 45: "for 45 minutes", 60: "for an hour", 90: "for 90 minutes"}[dur]
        bits.append(dur_phr)
    if loc:
        bits.append(f"at {loc}")
    text = " ".join(bits) + "."

    stud_data: dict[str, Any] = {"title": title, "start_datetime": start.strftime("%Y-%m-%dT%H:%M:%S")}
    stua_args: dict[str, Any] = {"title": title, "start_datetime": start.strftime("%Y-%m-%dT%H:%M:%S")}
    if use_dur:
        stud_data["end_datetime"] = end.strftime("%Y-%m-%dT%H:%M:%S")
        stud_data["duration_minutes"] = dur
        stua_args["end_datetime"] = end.strftime("%Y-%m-%dT%H:%M:%S")
    if loc:
        stud_data["location"] = loc
        stua_args["location"] = loc
    if att:
        stud_data["attendees"] = att
        stua_args["attendees"] = att

    return _make_row(
        idx, text, ref, "calendar_scheduling",
        stud=[{"type": "calendar_event", "data": stud_data}],
        stua=[{"name": "create_calendar_event", "arguments": stua_args}],
        rng=rng,
    )


def _gen_todo(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    f = rng.choice(FILLERS)
    kind = rng.choice(["groceries", "work", "home"])
    if kind == "groceries":
        items = rng.sample(GROCERY_ITEMS, k=rng.choice([1, 2]))
        if len(items) == 1:
            text = rng.choice([
                f"{f}add {items[0]} to my grocery list.",
                f"{f}put {items[0]} on the groceries list.",
                f"{f}we're out of {items[0]}, add it to groceries.",
            ])
        else:
            text = rng.choice([
                f"{f}add {items[0]} and {items[1]} to the groceries list.",
                f"{f}put {items[0]} and {items[1]} on my grocery list.",
            ])
        stud = [{"type": "todo", "data": {"task": f"Buy {it}", "list": "groceries"}} for it in items]
        stua = [{"name": "add_todo", "arguments": {"task": f"Buy {it}", "list": "groceries"}} for it in items]
        return _make_row(idx, text, ref, "todos_lists", stud, stua, rng)

    task = rng.choice(WORK_TASKS if kind == "work" else HOME_TASKS)
    prio = rng.choice([None, "low", "medium", "high"])
    due_offset = rng.choice([None, 1, 2, 4, 7])
    parts = [f"{f}{rng.choice(['add a todo to', 'put on my to-do list to', 'I need to'])} {task}"]
    data: dict[str, Any] = {"task": task[0].upper() + task[1:], "list": kind}
    if due_offset is not None:
        d = (ref + timedelta(days=due_offset)).strftime("%Y-%m-%d")
        data["due_date"] = d
        parts.append("by tomorrow" if due_offset == 1 else f"within {due_offset} days")
    if prio:
        data["priority"] = prio
        parts.append(f"mark it {prio} priority")
    text = ", ".join(parts) + "."
    return _make_row(
        idx, text, ref, "todos_lists",
        stud=[{"type": "todo", "data": data}],
        stua=[{"name": "add_todo", "arguments": dict(data)}],
        rng=rng,
    )


def _gen_note_or_fact(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    f = rng.choice(FILLERS)
    if rng.random() < 0.55:
        tmpl, tags = rng.choice(NOTE_SNIPPETS)
        content = tmpl.format(
            code=f"{rng.choice(['pinecone', 'maple', 'cedar', 'delta', 'aurora'])}{rng.randint(10, 99)}",
            idea=rng.choice(IDEAS),
            person=rng.choice(FIRST_NAMES[:-2]),
            book=rng.choice(BOOKS),
            lvl=rng.choice(["P2", "B1", "3", "4"]),
            row=rng.choice(["A", "C", "F", "K"]),
            plate=f"{rng.choice(['7KTR', '8MNP', '4VXZ'])}{rng.randint(100, 999)}",
        )
        text = rng.choice([
            f"{f}note that {content}.",
            f"{f}save a note: {content}.",
            f"{f}jot this down, {content}.",
        ])
        return _make_row(
            idx, text, ref, "notes_facts",
            stud=[{"type": "note", "data": {"content": content, "tags": tags}}],
            stua=[{"name": "save_note", "arguments": {"content": content, "tags": tags}}],
            rng=rng,
        )

    subj_t, attr, val, stmt_t = rng.choice(FACTS)
    person = rng.choice(FIRST_NAMES[:-2])
    stmt = stmt_t.format(person=person)
    save_action = rng.random() < 0.5
    text = (
        f"{f}remember that {stmt}." if save_action else f"{f}just so you know, {stmt}."
    )
    stua = [{"name": "save_note", "arguments": {"content": stmt, "tags": [person, attr]}}] if save_action else []
    return _make_row(
        idx, text, ref, "notes_facts",
        stud=[{"type": "fact", "data": {"subject": subj_t.format(person=person), "attribute": attr, "value": val}}],
        stua=stua,
        rng=rng,
    )


def _gen_messaging_or_call(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    f = rng.choice(FILLERS)
    person = rng.choice(FIRST_NAMES)
    if rng.random() < 0.30:
        text = rng.choice([f"{f}call {person}.", f"{f}give {person} a call now.", f"{f}dial {person} please."])
        return _make_row(idx, text, ref, "messaging_calls", stud=[], stua=[{"name": "call_contact", "arguments": {"name": person}}], rng=rng)

    body = rng.choice(MSG_BODIES)
    channel = rng.choice(["sms", "whatsapp", "telegram", "email"])
    ch_phrase = {"sms": "via text", "whatsapp": "on WhatsApp", "telegram": "on Telegram", "email": "by email"}[channel]
    text = rng.choice([
        f"{f}message {person} {ch_phrase} saying {body}",
        f"{f}send {person} a {channel} message: {body}",
        f"{f}text {person} {ch_phrase} that {body[0].lower() + body[1:]}",
    ])
    return _make_row(
        idx, text, ref, "messaging_calls",
        stud=[],
        stua=[{"name": "send_message", "arguments": {"recipient": person, "body": body, "channel": channel}}],
        rng=rng,
    )


def _gen_timer_or_alarm(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    f = rng.choice(FILLERS)
    if rng.random() < 0.55:
        mins = rng.choice([1, 2, 3, 5, 7, 10, 12, 15, 20, 25, 30, 45])
        label = rng.choice([None, "pasta", "tea", "laundry", "workout", "stretch", "eggs", "oven"])
        args: dict[str, Any] = {"duration_seconds": mins * 60}
        if label:
            args["label"] = label
            text = rng.choice([
                f"{f}set a {mins} minute {label} timer.",
                f"{f}start a timer for {mins} minutes for {label}.",
            ])
        else:
            text = rng.choice([
                f"{f}set a timer for {mins} minutes.",
                f"{f}countdown {mins} minutes please.",
            ])
        return _make_row(idx, text, ref, "timers_alarms", stud=[], stua=[{"name": "set_timer", "arguments": args}], rng=rng)

    hour = rng.randint(5, 9)
    minute = rng.choice([0, 15, 30, 45])
    hhmm = f"{hour:02d}:{minute:02d}"
    t_phr = _fmt_spoken_time(hour, minute, rng)
    days_opt = rng.choice([
        (None, ""),
        (["mon", "tue", "wed", "thu", "fri"], " on weekdays"),
        (["sat", "sun"], " on weekends"),
        (["mon", "wed", "fri"], " on Monday, Wednesday, and Friday"),
    ])
    label = rng.choice([None, "gym", "morning run", "standup", "flight"])
    args = {"time": hhmm}
    if days_opt[0]:
        args["days"] = days_opt[0]
    if label:
        args["label"] = label
    lbl_phr = f" for {label}" if label else ""
    text = rng.choice([
        f"{f}set an alarm for {t_phr}{days_opt[1]}{lbl_phr}.",
        f"{f}wake me up at {t_phr}{days_opt[1]}{lbl_phr}.",
    ])
    return _make_row(idx, text, ref, "timers_alarms", stud=[], stua=[{"name": "set_alarm", "arguments": args}], rng=rng)


def _gen_expense_or_metric(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    f = rng.choice(FILLERS)
    if rng.random() < 0.65:
        merchant, cat = rng.choice(MERCHANTS)
        amt = round(rng.uniform(4.5, 185.0), 2)
        if amt.is_integer() or rng.random() < 0.5:
            amt = float(int(amt))
        currency = rng.choice(["USD", "USD", "USD", "EUR", "GBP", "SGD"])
        cur_word = {"USD": "dollars", "EUR": "euros", "GBP": "pounds", "SGD": "Singapore dollars"}[currency]
        when_offset = rng.choice([0, 0, -1])
        when_phr = "today" if when_offset == 0 else "yesterday"
        dt_str = (ref + timedelta(days=when_offset)).strftime("%Y-%m-%d")
        paid_by = rng.choice([None, None, None, rng.choice(FIRST_NAMES[:-2])])
        amt_str = f"{int(amt)}" if amt == int(amt) else f"{amt:.2f}"
        if paid_by:
            text = f"{f}{paid_by} paid {amt_str} {cur_word} at {merchant} {when_phr}."
        else:
            text = rng.choice([
                f"{f}spent {amt_str} {cur_word} at {merchant} {when_phr}.",
                f"{f}log an expense of {amt_str} {cur_word} at {merchant} {when_phr}.",
                f"{f}paid {amt_str} {cur_word} for {merchant} {when_phr}.",
            ])
        stud_d: dict[str, Any] = {
            "amount": amt, "currency": currency, "merchant": merchant, "category": cat, "date": dt_str
        }
        if paid_by:
            stud_d["paid_by"] = paid_by
        stua_a = {"amount": amt, "currency": currency, "merchant": merchant, "category": cat}
        return _make_row(
            idx, text, ref, "expenses_metrics",
            stud=[{"type": "expense", "data": stud_d}],
            stua=[{"name": "log_expense", "arguments": stua_a}],
            rng=rng,
        )

    # Metric log (STUD only — no STUA action!)
    metric, unit, val, phr = rng.choice([
        ("run_distance", "km", round(rng.uniform(2.0, 12.0), 1), "I ran {v} kilometers this morning"),
        ("sleep", "hours", round(rng.uniform(5.0, 9.0), 1), "I slept {v} hours last night"),
        ("weight", "kg", round(rng.uniform(52.0, 95.0), 1), "My weight is {v} kilograms today"),
        ("steps", "steps", rng.randint(4, 15) * 1000, "Logged {v} steps today"),
        ("water", "liters", round(rng.uniform(1.0, 3.5), 1), "Drank {v} liters of water today"),
    ])
    text = f"{f}{phr.format(v=val)}."
    return _make_row(
        idx, text, ref, "expenses_metrics",
        stud=[{"type": "metric_log", "data": {"metric": metric, "value": val, "unit": unit, "date": ref.strftime("%Y-%m-%d")}}],
        stua=[],
        rng=rng,
    )


def _gen_contact_or_search(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    f = rng.choice(FILLERS)
    if rng.random() < 0.55:
        first = rng.choice(FIRST_NAMES[:-2])
        last = rng.choice(LAST_NAMES)
        full = f"{first} {last}"
        phone = f"415555{rng.randint(1000, 9999)}"
        email = f"{first.lower()}.{last.lower()}@example.com"
        rel = rng.choice(["colleague", "plumber", "dentist", "client", "neighbor", "designer"])
        include_email = rng.random() < 0.5
        if include_email:
            text = f"{f}save contact {full}, my {rel}, email {email} and phone {phone}."
            stud_d = {"name": full, "phone": phone, "email": email, "relation": rel}
            stua_a = {"name": full, "phone": phone, "email": email}
        else:
            text = f"{f}add {full} to my contacts, they're my {rel}, number {phone}."
            stud_d = {"name": full, "phone": phone, "relation": rel}
            stua_a = {"name": full, "phone": phone}
        return _make_row(
            idx, text, ref, "contacts_search",
            stud=[{"type": "contact_info", "data": stud_d}],
            stua=[{"name": "create_contact", "arguments": stua_a}],
            rng=rng,
        )

    q = rng.choice(SEARCH_QUERIES)
    text = rng.choice([
        f"{f}search my notes for {q}.",
        f"{f}find the note about {q}.",
        f"{f}look up {q} in my notes.",
    ])
    return _make_row(idx, text, ref, "contacts_search", stud=[], stua=[{"name": "search_notes", "arguments": {"query": q}}], rng=rng)


def _gen_multi_intent(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    r1 = rng.choice([_gen_timer_or_alarm, _gen_expense_or_metric, _gen_messaging_or_call])(idx * 2, ref, rng)
    r2 = rng.choice([_gen_todo, _gen_reminder, _gen_note_or_fact])(idx * 2 + 1, ref, rng)
    t1 = r1["transcript"].rstrip(".?!")
    t2 = r2["transcript"]
    t2 = t2[0].lower() + t2[1:] if t2 else t2
    text = f"{t1}, and also {t2}"
    return _make_row(
        idx, text, ref, "multi_intent",
        stud=r1["stud_records"] + r2["stud_records"],
        stua=r1["stua_actions"] + r2["stua_actions"],
        rng=rng,
    )


def _gen_self_correction(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    kind = rng.choice(["timer", "reminder", "expense"])
    if kind == "timer":
        wrong = rng.choice([5, 8, 10, 12])
        right = wrong + rng.choice([3, 5, 10])
        label = rng.choice(["pasta", "tea", "oven", "workout"])
        text = rng.choice([
            f"Set a {wrong} minute—no wait, {right} minute {label} timer.",
            f"Start a {label} timer for {wrong}, actually make it {right} minutes.",
        ])
        return _make_row(
            idx, text, ref, "self_correction",
            stud=[],
            stua=[{"name": "set_timer", "arguments": {"duration_seconds": right * 60, "label": label}}],
            rng=rng,
        )
    if kind == "reminder":
        task = rng.choice(REMINDER_ACTIONS)
        h1 = rng.randint(10, 17)
        h2 = h1 + rng.choice([1, 2])
        due = (ref + timedelta(days=1)).replace(hour=h2, minute=0, second=0)
        text = f"Remind me tomorrow at {_fmt_spoken_time(h1, 0, rng)}—actually make it {_fmt_spoken_time(h2, 0, rng)} to {task}."
        title = task[0].upper() + task[1:]
        iso = due.strftime("%Y-%m-%dT%H:%M:%S")
        return _make_row(
            idx, text, ref, "self_correction",
            stud=[{"type": "reminder", "data": {"text": title, "due_datetime": iso, "recurrence": "none"}}],
            stua=[{"name": "create_reminder", "arguments": {"text": title, "datetime": iso, "recurrence": "none"}}],
            rng=rng,
        )
    merchant, cat = rng.choice(MERCHANTS)
    w_amt = rng.randint(10, 50)
    r_amt = w_amt + rng.randint(4, 25)
    dt_str = ref.strftime("%Y-%m-%d")
    text = f"Spent {w_amt}—sorry, {r_amt} dollars at {merchant} today."
    return _make_row(
        idx, text, ref, "self_correction",
        stud=[{"type": "expense", "data": {"amount": float(r_amt), "currency": "USD", "merchant": merchant, "category": cat, "date": dt_str}}],
        stua=[{"name": "log_expense", "arguments": {"amount": float(r_amt), "currency": "USD", "merchant": merchant, "category": cat}}],
        rng=rng,
    )


def _gen_custom_domain(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    cd = rng.choice(CUSTOM_DOMAIN_TEMPLATES)
    dom = cd["domain"]
    if dom == "smart_home":
        room = rng.choice(["living room", "bedroom", "kitchen", "office", "hallway"])
        device = rng.choice(["lights", "lamp", "AC", "front door", "thermostat"])
        state = rng.choice(["on", "off", "dim"]) if device in ("lights", "lamp") else rng.choice(["on", "off", "lock", "unlock"])
        data: dict[str, Any] = {"room": room, "device": device, "state": state}
        if state == "dim":
            lvl = rng.choice([15, 20, 30, 50, 70])
            data["level"] = lvl
            text = f"Dim the {room} {device} to {lvl} percent."
        else:
            text = f"Turn {state} the {room} {device}." if state in ("on", "off") else f"{state.capitalize()} the {room} {device}."
        return _make_row(
            idx, text, ref, f"custom_{dom}",
            stud=[{"type": "device_state", "data": data}],
            stua=[{"name": "control_device", "arguments": dict(data)}],
            rng=rng, custom_schemas=[cd["schema"]], custom_tools=[cd["tool"]],
        )
    if dom == "field_service":
        asset = f"{rng.choice(['HVAC', 'PUMP', 'BOILER', 'CHILLER'])}-{rng.randint(1, 9)}{rng.choice(['A', 'B', 'C'])}"
        metric, unit, val = rng.choice([
            ("pressure", "PSI", rng.randint(80, 210)),
            ("temperature", "F", rng.randint(65, 240)),
            ("voltage", "V", rng.randint(110, 245)),
        ])
        status = rng.choice(["normal", "warning", "critical"])
        if status == "critical":
            issue = f"High {metric} reading ({val} {unit})"
            text = f"Unit {asset} {metric} spiked to {val} {unit}, mark critical and open an urgent work order."
            stua = [{"name": "create_work_order", "arguments": {"asset_id": asset, "issue": issue, "priority": "urgent"}}]
        else:
            text = f"Log inspection for {asset}: {metric} is {val} {unit}, status {status}."
            stua = []
        return _make_row(
            idx, text, ref, f"custom_{dom}",
            stud=[{"type": "inspection_reading", "data": {"asset_id": asset, "metric": metric, "value": val, "unit": unit, "status": status}}],
            stua=stua, rng=rng, custom_schemas=[cd["schema"]], custom_tools=[cd["tool"]],
        )
    if dom == "commerce_order":
        item = rng.choice(["espresso beans", "USB-C hubs", "shipping boxes", "thermal labels", "ceramic mugs"])
        qty = rng.randint(2, 50)
        cust = f"{rng.choice(FIRST_NAMES[:-2])} {rng.choice(LAST_NAMES)}"
        d = (ref + timedelta(days=rng.randint(1, 7))).strftime("%Y-%m-%d")
        text = f"Order {qty} {item} for {cust}, delivery by {d}."
        payload = {"sku_or_item": item, "quantity": qty, "customer": cust, "delivery_date": d}
        return _make_row(
            idx, text, ref, f"custom_{dom}",
            stud=[{"type": "order_line", "data": payload}],
            stua=[{"name": "submit_order", "arguments": dict(payload)}],
            rng=rng, custom_schemas=[cd["schema"]], custom_tools=[cd["tool"]],
        )
    # crm_lead
    cname = f"{rng.choice(FIRST_NAMES[:-2])} {rng.choice(LAST_NAMES)}"
    company = rng.choice(["Acme Corp", "Northstar Labs", "Helios Health", "Beacon Logistics", "Kite Retail"])
    deal = rng.choice([5000, 12000, 25000, 48000, 90000])
    step = rng.choice(["send pricing proposal", "schedule technical demo", "share security questionnaire"])
    due = (ref + timedelta(days=rng.randint(1, 5))).strftime("%Y-%m-%d")
    text = f"Just spoke with {cname} at {company}, potential {deal} dollar deal, follow up to {step} by {due}."
    return _make_row(
        idx, text, ref, f"custom_{dom}",
        stud=[{"type": "sales_lead", "data": {"contact_name": cname, "company": company, "deal_value": deal, "next_step": step}}],
        stua=[{"name": "log_crm_followup", "arguments": {"contact_name": cname, "company": company, "next_step": step, "due_date": due}}],
        rng=rng, custom_schemas=[cd["schema"]], custom_tools=[cd["tool"]],
    )


def _gen_chitchat(idx: int, ref: datetime, rng: random.Random) -> dict[str, Any]:
    base = rng.choice(CHITCHAT_UTTERANCES)
    prefix = rng.choice(["", "Yeah, ", "Honestly, ", "You know, ", "Wait, ", "By the way, "])
    text = f"{prefix}{base[0].lower() + base[1:]}" if prefix else base
    return _make_row(idx, text, ref, "no_action_chitchat", stud=[], stua=[], rng=rng)


def generate_programmatic_dataset(registry: Registry, count: int = 2400, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = generate_seed_dataset(registry)
    seen = {r["transcript"].lower() for r in rows}

    generators = [
        (_gen_reminder, 0.12),
        (_gen_calendar, 0.11),
        (_gen_todo, 0.10),
        (_gen_note_or_fact, 0.10),
        (_gen_messaging_or_call, 0.10),
        (_gen_timer_or_alarm, 0.09),
        (_gen_expense_or_metric, 0.10),
        (_gen_contact_or_search, 0.07),
        (_gen_multi_intent, 0.08),
        (_gen_self_correction, 0.05),
        (_gen_custom_domain, 0.10),
        (_gen_chitchat, 0.08),
    ]
    fns = [g[0] for g in generators]
    weights = [g[1] for g in generators]

    attempts = 0
    while len(rows) < count and attempts < count * 8:
        attempts += 1
        fn = rng.choices(fns, weights=weights, k=1)[0]
        ref = random_reference_time(rng)
        row = fn(attempts, ref, rng)
        key = row["transcript"].lower()
        if key in seen and row["scenario_group"] != "no_action_chitchat":
            continue
        # Strictly validate every row against schemas & tools
        c_schemas = {s["name"]: s for s in row.get("custom_schemas", [])}
        c_tools = {t["name"]: t for t in row.get("custom_tools", [])}
        valid = True
        for rec in row["stud_records"]:
            errs = (
                validate_against_parameters(rec["data"], c_schemas[rec["type"]]["parameters"])
                if rec["type"] in c_schemas
                else validate_stud_record(rec, registry)
            )
            if errs:
                valid = False
                break
        for act in row["stua_actions"]:
            errs = (
                validate_against_parameters(act["arguments"], c_tools[act["name"]]["parameters"])
                if act["name"] in c_tools
                else validate_stua_action(act, registry)
            )
            if errs:
                valid = False
                break
        if valid:
            seen.add(key)
            rows.append(row)

    return rows[:count]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, default=Path("registry"))
    p.add_argument("--out-dir", type=Path, default=Path("data/text"))
    p.add_argument("--count", type=int, default=2400)
    p.add_argument("--val-ratio", type=float, default=0.08)
    p.add_argument("--test-ratio", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    reg = Registry.from_dir(a.registry)
    rows = generate_programmatic_dataset(reg, count=a.count, seed=a.seed)
    train, val, test = split_dataset(rows, a.val_ratio, a.test_ratio, a.seed)
    write_jsonl(a.out_dir / "all.jsonl", rows)
    write_jsonl(a.out_dir / "train.jsonl", train)
    write_jsonl(a.out_dir / "val.jsonl", val)
    write_jsonl(a.out_dir / "test.jsonl", test)
    print(f"Generated {len(rows)} validated rows -> train={len(train)}, val={len(val)}, test={len(test)} in {a.out_dir}")


if __name__ == "__main__":
    main()
