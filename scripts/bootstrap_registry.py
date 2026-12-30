"""One-off helper that wrote the initial registry files. Kept for reference; edit the JSON files directly."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "registry"

DT = {"type": "string", "description": "Local ISO-8601 datetime YYYY-MM-DDTHH:MM:SS, resolved against the reference time."}
DATE = {"type": "string", "description": "Local ISO date YYYY-MM-DD, resolved against the reference time."}

SCHEMAS = [
    ("reminder", "A thing the speaker wants to be reminded of.", {
        "text": {"type": "string", "description": "What to be reminded about, short imperative phrase."},
        "due_datetime": DT,
        "recurrence": {"type": "string", "enum": ["none", "daily", "weekdays", "weekly", "monthly", "yearly"]},
    }, ["text"], ["remind me to call mom tomorrow at 6", "don't let me forget the rent on the first of every month"]),
    ("calendar_event", "A meeting, appointment or event with a time.", {
        "title": {"type": "string"},
        "start_datetime": DT,
        "end_datetime": DT,
        "duration_minutes": {"type": "integer", "minimum": 1},
        "location": {"type": "string"},
        "attendees": {"type": "array", "items": {"type": "string"}},
    }, ["title", "start_datetime"], ["dentist next tuesday at 3:30 for an hour", "lunch with Priya and Tom on Friday at noon at Nopa"]),
    ("todo", "A task without a precise time.", {
        "task": {"type": "string"},
        "due_date": DATE,
        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
        "list": {"type": "string", "description": "List name, e.g. groceries, work, home."},
    }, ["task"], ["add milk and eggs to the grocery list", "I need to renew my passport sometime this month, it's urgent"]),
    ("note", "Free-form information worth saving verbatim.", {
        "content": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
    }, ["content"], ["note that the wifi password at the cabin is pinecone42", "idea for the app: let users share lists"]),
    ("contact_info", "Contact details about a person.", {
        "name": {"type": "string"},
        "phone": {"type": "string", "description": "Digits with optional leading +, no spaces."},
        "email": {"type": "string"},
        "relation": {"type": "string", "description": "e.g. friend, plumber, boss, sister."},
    }, ["name"], ["my new plumber is Dave, his number is 415 555 0199"]),
    ("expense", "Money spent or owed.", {
        "amount": {"type": "number"},
        "currency": {"type": "string", "description": "ISO-4217 code, default USD."},
        "merchant": {"type": "string"},
        "category": {"type": "string", "enum": ["food", "groceries", "transport", "housing", "utilities", "shopping", "health", "entertainment", "travel", "other"]},
        "date": DATE,
        "paid_by": {"type": "string", "description": "Who paid, if not the speaker."},
    }, ["amount", "currency"], ["spent 42 bucks on dinner at Chipotle", "Sam covered the 18 dollar uber yesterday"]),
    ("metric_log", "A measured quantity about the speaker (health, fitness, habits).", {
        "metric": {"type": "string", "description": "e.g. weight, steps, sleep, run_distance, water, mood."},
        "value": {"type": "number"},
        "unit": {"type": "string"},
        "date": DATE,
    }, ["metric", "value"], ["I ran 5k this morning", "slept about six and a half hours"]),
    ("fact", "Any other durable fact (preference, attribute, plan) as subject/attribute/value.", {
        "subject": {"type": "string"},
        "attribute": {"type": "string"},
        "value": {"type": "string"},
    }, ["subject", "attribute", "value"], ["my sister's birthday is March 3rd", "Leo is allergic to peanuts"]),
]

TOOLS = [
    ("create_reminder", "Create a reminder that fires at a time.", {
        "text": {"type": "string"}, "datetime": DT,
        "recurrence": {"type": "string", "enum": ["none", "daily", "weekdays", "weekly", "monthly", "yearly"]},
    }, ["text", "datetime"]),
    ("create_calendar_event", "Add an event to the calendar.", {
        "title": {"type": "string"}, "start_datetime": DT, "end_datetime": DT,
        "location": {"type": "string"}, "attendees": {"type": "array", "items": {"type": "string"}},
    }, ["title", "start_datetime"]),
    ("add_todo", "Add an item to a to-do list.", {
        "task": {"type": "string"}, "due_date": DATE,
        "priority": {"type": "string", "enum": ["low", "medium", "high"]}, "list": {"type": "string"},
    }, ["task"]),
    ("save_note", "Save a note.", {"content": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}}, ["content"]),
    ("send_message", "Send a text message to a contact.", {
        "recipient": {"type": "string"}, "body": {"type": "string"},
        "channel": {"type": "string", "enum": ["sms", "whatsapp", "telegram", "email"]},
    }, ["recipient", "body"]),
    ("call_contact", "Start a phone call.", {"name": {"type": "string"}}, ["name"]),
    ("set_timer", "Start a countdown timer.", {"duration_seconds": {"type": "integer", "minimum": 1}, "label": {"type": "string"}}, ["duration_seconds"]),
    ("set_alarm", "Set an alarm clock.", {
        "time": {"type": "string", "description": "HH:MM 24h local time."}, "label": {"type": "string"},
        "days": {"type": "array", "items": {"type": "string", "enum": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]}},
    }, ["time"]),
    ("log_expense", "Record an expense in the budget.", {
        "amount": {"type": "number"}, "currency": {"type": "string"}, "merchant": {"type": "string"},
        "category": {"type": "string", "enum": ["food", "groceries", "transport", "housing", "utilities", "shopping", "health", "entertainment", "travel", "other"]},
    }, ["amount", "currency"]),
    ("create_contact", "Create or update a contact.", {
        "name": {"type": "string"}, "phone": {"type": "string"}, "email": {"type": "string"},
    }, ["name"]),
    ("search_notes", "Search the user's notes and return matches.", {"query": {"type": "string"}}, ["query"]),
]


def main():
    for d in ("schemas", "tools"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    for name, desc, props, req, ex in SCHEMAS:
        obj = {"name": name, "description": desc,
               "parameters": {"type": "object", "properties": props, "required": req}, "examples": ex}
        (ROOT / "schemas" / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")
    for name, desc, props, req in TOOLS:
        obj = {"name": name, "description": desc,
               "parameters": {"type": "object", "properties": props, "required": req}}
        (ROOT / "tools" / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    main()
