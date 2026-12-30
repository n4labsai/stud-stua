"""Generate diverse spoken utterances paired with validated STUD records and STUA actions.

Uses the current `google-genai` Interactions API (`gemini-helium`) with strict JSON Schema
structured output. Also supports `--seed-only` for deterministic offline testing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from stud.registry import (
    Registry,
    validate_against_parameters,
    validate_stud_record,
    validate_stua_action,
)

SPEAKER_STYLES = [
    "casual conversational, speaking quickly while walking",
    "calm and clear dictation, office environment",
    "slightly hurried, multitasking while cooking",
    "relaxed evening tone, speaking softly",
    "brisk professional tone, concise command",
    "thinking aloud with a brief pause and self-correction",
]

SCENARIO_BUCKETS = [
    ("reminders_relative", "Setting reminders with relative times (in 20 minutes, tomorrow morning, next Friday, every weekday)."),
    ("calendar_scheduling", "Scheduling meetings, appointments, dinners with attendees, locations, and durations."),
    ("todos_lists", "Adding items to grocery, work, packing, or home to-do lists with optional priority or due date."),
    ("notes_facts", "Dictating quick notes, Wi-Fi passwords, ideas, birthdays, allergies, preferences, or facts."),
    ("messaging_calls", "Texting or emailing friends/colleagues via SMS, WhatsApp, Telegram, or email, or calling contacts."),
    ("timers_alarms", "Setting kitchen timers, workout timers, wake-up alarms, recurring weekday alarms."),
    ("expenses_metrics", "Logging coffee/dinner/Uber expenses, split payments, weight, runs, sleep hours, water intake."),
    ("contacts_search", "Saving new contacts (phone numbers spoken naturally, emails) or searching saved notes."),
    ("multi_intent", "Combining 2 distinct intents in one natural spoken utterance (e.g. set a timer AND text someone, or log an expense AND add a todo)."),
    ("self_correction", "Natural speech where the speaker corrects themselves mid-sentence ('Tuesday—actually make it Wednesday at 4', 'ten—no fifteen minutes')."),
    ("no_action_chitchat", "Everyday spoken chatter, venting, rhetorical remarks, or background conversation with NO useful structured data and NO requested action."),
]

CUSTOM_DOMAIN_TEMPLATES: list[dict[str, Any]] = [
    {
        "domain": "smart_home",
        "schema": {
            "name": "device_state",
            "description": "A desired smart-home device state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "room": {"type": "string"},
                    "device": {"type": "string"},
                    "state": {"type": "string", "enum": ["on", "off", "dim", "lock", "unlock"]},
                    "level": {"type": "integer", "minimum": 0},
                },
                "required": ["device", "state"],
            },
        },
        "tool": {
            "name": "control_device",
            "description": "Change a smart-home device setting.",
            "parameters": {
                "type": "object",
                "properties": {
                    "room": {"type": "string"},
                    "device": {"type": "string"},
                    "state": {"type": "string", "enum": ["on", "off", "dim", "lock", "unlock"]},
                    "level": {"type": "integer", "minimum": 0},
                },
                "required": ["device", "state"],
            },
        },
    },
    {
        "domain": "field_service",
        "schema": {
            "name": "inspection_reading",
            "description": "An equipment measurement recorded verbally on site.",
            "parameters": {
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string"},
                    "metric": {"type": "string"},
                    "value": {"type": "number"},
                    "unit": {"type": "string"},
                    "status": {"type": "string", "enum": ["normal", "warning", "critical"]},
                },
                "required": ["asset_id", "metric", "value"],
            },
        },
        "tool": {
            "name": "create_work_order",
            "description": "Open a maintenance work order for an equipment asset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string"},
                    "issue": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                },
                "required": ["asset_id", "issue"],
            },
        },
    },
    {
        "domain": "commerce_order",
        "schema": {
            "name": "order_line",
            "description": "A product order item dictated by a customer or clerk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku_or_item": {"type": "string"},
                    "quantity": {"type": "integer", "minimum": 1},
                    "customer": {"type": "string"},
                    "delivery_date": {"type": "string"},
                },
                "required": ["sku_or_item", "quantity"],
            },
        },
        "tool": {
            "name": "submit_order",
            "description": "Submit a customer product order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku_or_item": {"type": "string"},
                    "quantity": {"type": "integer", "minimum": 1},
                    "customer": {"type": "string"},
                    "delivery_date": {"type": "string"},
                },
                "required": ["sku_or_item", "quantity"],
            },
        },
    },
    {
        "domain": "crm_lead",
        "schema": {
            "name": "sales_lead",
            "description": "A prospect or follow-up note captured after a client call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contact_name": {"type": "string"},
                    "company": {"type": "string"},
                    "deal_value": {"type": "number"},
                    "next_step": {"type": "string"},
                },
                "required": ["contact_name", "company"],
            },
        },
        "tool": {
            "name": "log_crm_followup",
            "description": "Log a CRM follow-up task for a prospect.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contact_name": {"type": "string"},
                    "company": {"type": "string"},
                    "next_step": {"type": "string"},
                    "due_date": {"type": "string"},
                },
                "required": ["contact_name", "next_step"],
            },
        },
    },
]


def random_reference_time(rng: random.Random) -> datetime:
    base = datetime(2026, 1, 1, 7, 0, 0)
    delta = timedelta(
        days=rng.randint(0, 700),
        hours=rng.randint(0, 15),
        minutes=rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55]),
    )
    return base + delta


def _batch_response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "transcript": {
                            "type": "string",
                            "description": "Natural verbatim spoken English with normal punctuation/capitalization.",
                        },
                        "style": {"type": "string"},
                        "stud_records": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "type": {"type": "string"},
                                    "data_json": {
                                        "type": "string",
                                        "description": "Compact JSON object matching the schema properties.",
                                    },
                                },
                                "required": ["type", "data_json"],
                            },
                        },
                        "stua_actions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "arguments_json": {
                                        "type": "string",
                                        "description": "Compact JSON object matching the tool parameters.",
                                    },
                                },
                                "required": ["name", "arguments_json"],
                            },
                        },
                    },
                    "required": ["transcript", "style", "stud_records", "stua_actions"],
                },
            }
        },
        "required": ["items"],
    }


def _build_generation_prompt(
    registry: Registry,
    bucket_name: str,
    bucket_desc: str,
    ref_dt: datetime,
    batch_size: int,
    custom_domain: dict[str, Any] | None = None,
) -> str:
    now_iso = ref_dt.strftime("%Y-%m-%dT%H:%M:%S")
    weekday = ref_dt.strftime("%A")

    schemas_doc = {
        k: {"description": v["description"], "parameters": v["parameters"]}
        for k, v in registry.schemas.items()
    }
    tools_doc = {
        k: {"description": v["description"], "parameters": v["parameters"]}
        for k, v in registry.tools.items()
    }
    if custom_domain:
        s = custom_domain["schema"]
        t = custom_domain["tool"]
        schemas_doc = {s["name"]: {"description": s["description"], "parameters": s["parameters"]}}
        tools_doc = {t["name"]: {"description": t["description"], "parameters": t["parameters"]}}

    return (
        f"Generate {batch_size} diverse, realistic spoken English voice utterances for an on-device assistant.\n"
        f"Reference current datetime: {now_iso} ({weekday}). Resolve ALL relative dates/times strictly against this!\n"
        f"Scenario focus: [{bucket_name}] {bucket_desc}\n\n"
        "Distinction between STUD and STUA (populate BOTH arrays for every utterance):\n"
        "- STUD (Speech to Useful Data): typed structured data records worth storing in a database.\n"
        "- STUA (Speech to Useful Actions): executable tool/function calls the assistant should trigger right now.\n"
        "- Some utterances produce BOTH (e.g. 'Dentist tomorrow at 3pm' -> calendar_event record + create_calendar_event action).\n"
        "- Some produce STUD only (e.g. 'I ran 5 kilometers today' -> metric_log record, stua_actions=[]).\n"
        "- Some produce STUA only (e.g. 'Set a 5 minute timer' or 'Call Alex' -> stud_records=[], stua_actions=[...]).\n"
        "- Chitchat / no-action utterances produce stud_records=[] AND stua_actions=[].\n\n"
        "Rules for realistic speech:\n"
        "1. Vary length (4 to 28 words), names, places, amounts, times, and phrasing. Never repeat templates.\n"
        "2. Use natural spoken phrasing (contractions, occasional 'uh'/'um'/'oh wait', spoken numbers or digits).\n"
        "3. Every `data_json` and `arguments_json` MUST be valid JSON with ONLY fields defined in the schema/tool, "
        "respecting all types, enums, and required fields. Omit null/unset optional fields.\n"
        "4. Datetimes must be exact `YYYY-MM-DDTHH:MM:SS`, dates `YYYY-MM-DD`, alarm times `HH:MM` (24h).\n\n"
        f"Allowed STUD schemas:\n{json.dumps(schemas_doc, indent=2)}\n\n"
        f"Allowed STUA tools:\n{json.dumps(tools_doc, indent=2)}\n"
    )


def _validate_and_normalize_item(
    raw: dict[str, Any],
    registry: Registry,
    ref_dt: datetime,
    bucket_name: str,
    custom_domain: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    transcript = str(raw.get("transcript", "")).strip()
    if len(transcript) < 3 or len(transcript) > 320:
        return None

    stud_records: list[dict[str, Any]] = []
    for rec in raw.get("stud_records", []):
        rtype = rec.get("type", "")
        try:
            data = json.loads(rec.get("data_json", "{}"))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        data = {k: v for k, v in data.items() if v is not None}
        if custom_domain and rtype == custom_domain["schema"]["name"]:
            errs = validate_against_parameters(data, custom_domain["schema"]["parameters"])
        else:
            errs = validate_stud_record({"type": rtype, "data": data}, registry)
        if errs:
            return None
        stud_records.append({"type": rtype, "data": data})

    stua_actions: list[dict[str, Any]] = []
    for act in raw.get("stua_actions", []):
        name = act.get("name", "")
        try:
            args = json.loads(act.get("arguments_json", "{}"))
        except json.JSONDecodeError:
            return None
        if not isinstance(args, dict):
            return None
        args = {k: v for k, v in args.items() if v is not None}
        if custom_domain and name == custom_domain["tool"]["name"]:
            errs = validate_against_parameters(args, custom_domain["tool"]["parameters"])
        else:
            errs = validate_stua_action({"name": name, "arguments": args}, registry)
        if errs:
            return None
        stua_actions.append({"name": name, "arguments": args})

    if bucket_name == "no_action_chitchat" and (stud_records or stua_actions):
        return None

    uid = hashlib.sha1(f"{ref_dt.isoformat()}|{transcript}".encode("utf-8")).hexdigest()[:12]
    row: dict[str, Any] = {
        "id": f"utt_{uid}",
        "transcript": transcript,
        "style": str(raw.get("style", SPEAKER_STYLES[0])).strip() or SPEAKER_STYLES[0],
        "reference_time": ref_dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "scenario_group": bucket_name if not custom_domain else f"custom_{custom_domain['domain']}",
        "stud_records": stud_records,
        "stua_actions": stua_actions,
    }
    if custom_domain:
        row["custom_schemas"] = [custom_domain["schema"]]
        row["custom_tools"] = [custom_domain["tool"]]
    return row


def generate_seed_dataset(registry: Registry) -> list[dict[str, Any]]:
    """Deterministic 24-example curated dataset for offline smoke tests and demos."""
    ref = "2026-12-30T09:30:00"  # Wednesday
    samples: list[dict[str, Any]] = [
        {
            "id": "seed_0001",
            "transcript": "Remind me to call Mom tomorrow at six pm.",
            "style": "warm and casual",
            "reference_time": ref,
            "scenario_group": "reminders_relative",
            "stud_records": [{"type": "reminder", "data": {"text": "Call Mom", "due_datetime": "2026-12-31T18:00:00", "recurrence": "none"}}],
            "stua_actions": [{"name": "create_reminder", "arguments": {"text": "Call Mom", "datetime": "2026-12-31T18:00:00", "recurrence": "none"}}],
        },
        {
            "id": "seed_0002",
            "transcript": "Don't let me forget to pay rent on the first of every month at nine am.",
            "style": "brisk professional",
            "reference_time": ref,
            "scenario_group": "reminders_relative",
            "stud_records": [{"type": "reminder", "data": {"text": "Pay rent", "due_datetime": "2027-01-01T09:00:00", "recurrence": "monthly"}}],
            "stua_actions": [{"name": "create_reminder", "arguments": {"text": "Pay rent", "datetime": "2027-01-01T09:00:00", "recurrence": "monthly"}}],
        },
        {
            "id": "seed_0003",
            "transcript": "Schedule lunch with Priya and Tom this Friday at noon at Nopa.",
            "style": "casual conversational",
            "reference_time": ref,
            "scenario_group": "calendar_scheduling",
            "stud_records": [{"type": "calendar_event", "data": {"title": "Lunch with Priya and Tom", "start_datetime": "2027-01-01T12:00:00", "location": "Nopa", "attendees": ["Priya", "Tom"]}}],
            "stua_actions": [{"name": "create_calendar_event", "arguments": {"title": "Lunch with Priya and Tom", "start_datetime": "2027-01-01T12:00:00", "location": "Nopa", "attendees": ["Priya", "Tom"]}}],
        },
        {
            "id": "seed_0004",
            "transcript": "Book dentist next Tuesday at three thirty for an hour.",
            "style": "clear dictation",
            "reference_time": ref,
            "scenario_group": "calendar_scheduling",
            "stud_records": [{"type": "calendar_event", "data": {"title": "Dentist", "start_datetime": "2027-01-05T15:30:00", "end_datetime": "2027-01-05T16:30:00", "duration_minutes": 60}}],
            "stua_actions": [{"name": "create_calendar_event", "arguments": {"title": "Dentist", "start_datetime": "2027-01-05T15:30:00", "end_datetime": "2027-01-05T16:30:00"}}],
        },
        {
            "id": "seed_0005",
            "transcript": "Add oat milk and sourdough bread to the groceries list.",
            "style": "slightly hurried",
            "reference_time": ref,
            "scenario_group": "todos_lists",
            "stud_records": [
                {"type": "todo", "data": {"task": "Buy oat milk", "list": "groceries"}},
                {"type": "todo", "data": {"task": "Buy sourdough bread", "list": "groceries"}},
            ],
            "stua_actions": [
                {"name": "add_todo", "arguments": {"task": "Buy oat milk", "list": "groceries"}},
                {"name": "add_todo", "arguments": {"task": "Buy sourdough bread", "list": "groceries"}},
            ],
        },
        {
            "id": "seed_0006",
            "transcript": "I need to renew my passport by January fifteenth, mark it high priority.",
            "style": "calm clear",
            "reference_time": ref,
            "scenario_group": "todos_lists",
            "stud_records": [{"type": "todo", "data": {"task": "Renew passport", "due_date": "2027-01-15", "priority": "high"}}],
            "stua_actions": [{"name": "add_todo", "arguments": {"task": "Renew passport", "due_date": "2027-01-15", "priority": "high"}}],
        },
        {
            "id": "seed_0007",
            "transcript": "Note that the wifi password at the cabin is pinecone forty two.",
            "style": "relaxed",
            "reference_time": ref,
            "scenario_group": "notes_facts",
            "stud_records": [{"type": "note", "data": {"content": "Cabin wifi password is pinecone42", "tags": ["cabin", "wifi"]}}],
            "stua_actions": [{"name": "save_note", "arguments": {"content": "Cabin wifi password is pinecone42", "tags": ["cabin", "wifi"]}}],
        },
        {
            "id": "seed_0008",
            "transcript": "Text Alex on WhatsApp that I'll be ten minutes late.",
            "style": "speaking quickly while walking",
            "reference_time": ref,
            "scenario_group": "messaging_calls",
            "stud_records": [],
            "stua_actions": [{"name": "send_message", "arguments": {"recipient": "Alex", "body": "I'll be ten minutes late.", "channel": "whatsapp"}}],
        },
        {
            "id": "seed_0009",
            "transcript": "Send Maya a Telegram message saying the slides are uploaded.",
            "style": "brisk",
            "reference_time": ref,
            "scenario_group": "messaging_calls",
            "stud_records": [],
            "stua_actions": [{"name": "send_message", "arguments": {"recipient": "Maya", "body": "The slides are uploaded.", "channel": "telegram"}}],
        },
        {
            "id": "seed_0010",
            "transcript": "Call Sarah now.",
            "style": "direct",
            "reference_time": ref,
            "scenario_group": "messaging_calls",
            "stud_records": [],
            "stua_actions": [{"name": "call_contact", "arguments": {"name": "Sarah"}}],
        },
        {
            "id": "seed_0011",
            "transcript": "Set a twelve minute pasta timer.",
            "style": "multitasking while cooking",
            "reference_time": ref,
            "scenario_group": "timers_alarms",
            "stud_records": [],
            "stua_actions": [{"name": "set_timer", "arguments": {"duration_seconds": 720, "label": "pasta"}}],
        },
        {
            "id": "seed_0012",
            "transcript": "Wake me up at six thirty every weekday.",
            "style": "soft evening tone",
            "reference_time": ref,
            "scenario_group": "timers_alarms",
            "stud_records": [],
            "stua_actions": [{"name": "set_alarm", "arguments": {"time": "06:30", "days": ["mon", "tue", "wed", "thu", "fri"]}}],
        },
        {
            "id": "seed_0013",
            "transcript": "Spent forty two dollars on dinner at Chipotle today.",
            "style": "casual",
            "reference_time": ref,
            "scenario_group": "expenses_metrics",
            "stud_records": [{"type": "expense", "data": {"amount": 42.0, "currency": "USD", "merchant": "Chipotle", "category": "food", "date": "2026-12-30"}}],
            "stua_actions": [{"name": "log_expense", "arguments": {"amount": 42.0, "currency": "USD", "merchant": "Chipotle", "category": "food"}}],
        },
        {
            "id": "seed_0014",
            "transcript": "Sam covered the eighteen dollar Uber yesterday.",
            "style": "conversational",
            "reference_time": ref,
            "scenario_group": "expenses_metrics",
            "stud_records": [{"type": "expense", "data": {"amount": 18.0, "currency": "USD", "merchant": "Uber", "category": "transport", "date": "2026-12-29", "paid_by": "Sam"}}],
            "stua_actions": [{"name": "log_expense", "arguments": {"amount": 18.0, "currency": "USD", "merchant": "Uber", "category": "transport"}}],
        },
        {
            "id": "seed_0015",
            "transcript": "I ran five point two kilometers this morning and slept seven hours.",
            "style": "upbeat",
            "reference_time": ref,
            "scenario_group": "expenses_metrics",
            "stud_records": [
                {"type": "metric_log", "data": {"metric": "run_distance", "value": 5.2, "unit": "km", "date": "2026-12-30"}},
                {"type": "metric_log", "data": {"metric": "sleep", "value": 7.0, "unit": "hours", "date": "2026-12-30"}},
            ],
            "stua_actions": [],
        },
        {
            "id": "seed_0016",
            "transcript": "Remember that Leo is allergic to peanuts.",
            "style": "informative",
            "reference_time": ref,
            "scenario_group": "notes_facts",
            "stud_records": [{"type": "fact", "data": {"subject": "Leo", "attribute": "allergy", "value": "peanuts"}}],
            "stua_actions": [{"name": "save_note", "arguments": {"content": "Leo is allergic to peanuts", "tags": ["health", "Leo"]}}],
        },
        {
            "id": "seed_0017",
            "transcript": "Save my new plumber Dave, his number is 4155550199.",
            "style": "clear",
            "reference_time": ref,
            "scenario_group": "contacts_search",
            "stud_records": [{"type": "contact_info", "data": {"name": "Dave", "phone": "4155550199", "relation": "plumber"}}],
            "stua_actions": [{"name": "create_contact", "arguments": {"name": "Dave", "phone": "4155550199"}}],
        },
        {
            "id": "seed_0018",
            "transcript": "Search my notes for the Lisbon hotel confirmation.",
            "style": "direct",
            "reference_time": ref,
            "scenario_group": "contacts_search",
            "stud_records": [],
            "stua_actions": [{"name": "search_notes", "arguments": {"query": "Lisbon hotel confirmation"}}],
        },
        {
            "id": "seed_0019",
            "transcript": "Set a ten minute timer for tea and add lemons to the grocery list.",
            "style": "casual multitasking",
            "reference_time": ref,
            "scenario_group": "multi_intent",
            "stud_records": [{"type": "todo", "data": {"task": "Buy lemons", "list": "groceries"}}],
            "stua_actions": [
                {"name": "set_timer", "arguments": {"duration_seconds": 600, "label": "tea"}},
                {"name": "add_todo", "arguments": {"task": "Buy lemons", "list": "groceries"}},
            ],
        },
        {
            "id": "seed_0020",
            "transcript": "Remind me at four—no wait, five pm today to pick up the dry cleaning.",
            "style": "thinking aloud with self-correction",
            "reference_time": ref,
            "scenario_group": "self_correction",
            "stud_records": [{"type": "reminder", "data": {"text": "Pick up the dry cleaning", "due_datetime": "2026-12-30T17:00:00", "recurrence": "none"}}],
            "stua_actions": [{"name": "create_reminder", "arguments": {"text": "Pick up the dry cleaning", "datetime": "2026-12-30T17:00:00", "recurrence": "none"}}],
        },
        {
            "id": "seed_0021",
            "transcript": "Honestly the weather has been so weird all week.",
            "style": "casual chatter",
            "reference_time": ref,
            "scenario_group": "no_action_chitchat",
            "stud_records": [],
            "stua_actions": [],
        },
        {
            "id": "seed_0022",
            "transcript": "Yeah I totally agree, that movie ending caught me off guard.",
            "style": "conversational",
            "reference_time": ref,
            "scenario_group": "no_action_chitchat",
            "stud_records": [],
            "stua_actions": [],
        },
        {
            "id": "seed_0023",
            "transcript": "Unit HVAC 4B pressure is 142 PSI, looks normal.",
            "style": "field technician report",
            "reference_time": ref,
            "scenario_group": "custom_field_service",
            "stud_records": [{"type": "inspection_reading", "data": {"asset_id": "HVAC-4B", "metric": "pressure", "value": 142, "unit": "PSI", "status": "normal"}}],
            "stua_actions": [],
            "custom_schemas": [CUSTOM_DOMAIN_TEMPLATES[1]["schema"]],
            "custom_tools": [CUSTOM_DOMAIN_TEMPLATES[1]["tool"]],
        },
        {
            "id": "seed_0024",
            "transcript": "Dim the living room lights to thirty percent.",
            "style": "relaxed",
            "reference_time": ref,
            "scenario_group": "custom_smart_home",
            "stud_records": [{"type": "device_state", "data": {"room": "living room", "device": "lights", "state": "dim", "level": 30}}],
            "stua_actions": [{"name": "control_device", "arguments": {"room": "living room", "device": "lights", "state": "dim", "level": 30}}],
            "custom_schemas": [CUSTOM_DOMAIN_TEMPLATES[0]["schema"]],
            "custom_tools": [CUSTOM_DOMAIN_TEMPLATES[0]["tool"]],
        },
    ]

    # Validate every seed row immediately
    for row in samples:
        c_schemas = {s["name"]: s for s in row.get("custom_schemas", [])}
        c_tools = {t["name"]: t for t in row.get("custom_tools", [])}
        for rec in row["stud_records"]:
            if rec["type"] in c_schemas:
                errs = validate_against_parameters(rec["data"], c_schemas[rec["type"]]["parameters"])
            else:
                errs = validate_stud_record(rec, registry)
            assert not errs, f"Invalid seed STUD in {row['id']}: {errs}"
        for act in row["stua_actions"]:
            if act["name"] in c_tools:
                errs = validate_against_parameters(act["arguments"], c_tools[act["name"]]["parameters"])
            else:
                errs = validate_stua_action(act, registry)
            assert not errs, f"Invalid seed STUA in {row['id']}: {errs}"
    return samples


def generate_with_gemini(
    registry: Registry,
    total: int,
    model: str = "gemini-helium",
    batch_size: int = 12,
    custom_ratio: float = 0.15,
    workers: int = 4,
    seed: int = 42,
) -> list[dict[str, Any]]:
    from google import genai  # lazy import so offline tests don't need google-genai

    client = genai.Client()
    rng = random.Random(seed)
    schema = _batch_response_schema()

    n_batches = max(1, (total + batch_size - 1) // batch_size + 2)
    jobs: list[tuple[int, str, str, datetime, dict[str, Any] | None]] = []
    for idx in range(n_batches):
        ref_dt = random_reference_time(rng)
        if rng.random() < custom_ratio:
            cd = rng.choice(CUSTOM_DOMAIN_TEMPLATES)
            jobs.append((idx, f"custom_{cd['domain']}", f"Custom pluggable domain: {cd['domain']}", ref_dt, cd))
        else:
            bname, bdesc = rng.choice(SCENARIO_BUCKETS)
            jobs.append((idx, bname, bdesc, ref_dt, None))

    def _run_job(job: tuple[int, str, str, datetime, dict[str, Any] | None]) -> list[dict[str, Any]]:
        _, bname, bdesc, ref_dt, cd = job
        prompt = _build_generation_prompt(registry, bname, bdesc, ref_dt, batch_size, cd)
        for attempt in range(3):
            try:
                interaction = client.interactions.create(
                    model=model,
                    input=prompt,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                    store=False,
                )
                payload = json.loads(interaction.output_text or "{}")
                out = []
                for raw in payload.get("items", []):
                    norm = _validate_and_normalize_item(raw, registry, ref_dt, bname, cd)
                    if norm:
                        out.append(norm)
                return out
            except Exception:
                if attempt == 2:
                    return []
                time.sleep(2 ** attempt)
        return []

    rows: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_job, j) for j in jobs]
        for fut in as_completed(futures):
            for row in fut.result():
                key = row["transcript"].lower()
                if key not in seen_texts:
                    seen_texts.add(key)
                    rows.append(row)
                if len(rows) >= total:
                    break
            if len(rows) >= total:
                break
    return rows[:total]


def split_dataset(
    rows: list[dict[str, Any]],
    val_ratio: float = 0.08,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified split by scenario_group so every split covers all categories cleanly."""
    rng = random.Random(seed)
    by_group: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_group.setdefault(r.get("scenario_group", "default"), []).append(r)

    train, val, test = [], [], []
    small_pool: list[dict[str, Any]] = []
    for _, grp in sorted(by_group.items()):
        grp = list(grp)
        rng.shuffle(grp)
        n = len(grp)
        if n <= 2:
            small_pool.extend(grp)
            continue
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n - n_test >= 2 else 0
        test.extend(grp[:n_test])
        val.extend(grp[n_test : n_test + n_val])
        train.extend(grp[n_test + n_val :])

    if small_pool:
        rng.shuffle(small_pool)
        m = len(small_pool)
        n_test = int(round(m * test_ratio))
        n_val = int(round(m * val_ratio))
        if m >= 4:
            n_test = max(1, n_test)
            n_val = max(1, n_val)
        test.extend(small_pool[:n_test])
        val.extend(small_pool[n_test : n_test + n_val])
        train.extend(small_pool[n_test + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, default=Path("registry"))
    p.add_argument("--out-dir", type=Path, default=Path("data/text"))
    p.add_argument("--count", type=int, default=2000)
    p.add_argument("--model", default="gemini-helium")
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--custom-ratio", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-ratio", type=float, default=0.08)
    p.add_argument("--test-ratio", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seed-only", action="store_true", help="Write deterministic 24-row seed set without calling Gemini.")
    a = p.parse_args()

    registry = Registry.from_dir(a.registry)
    if a.seed_only:
        rows = generate_seed_dataset(registry)
    else:
        rows = generate_with_gemini(
            registry,
            total=a.count,
            model=a.model,
            batch_size=a.batch_size,
            custom_ratio=a.custom_ratio,
            workers=a.workers,
            seed=a.seed,
        )

    train, val, test = split_dataset(rows, a.val_ratio, a.test_ratio, a.seed)
    write_jsonl(a.out_dir / "all.jsonl", rows)
    write_jsonl(a.out_dir / "train.jsonl", train)
    write_jsonl(a.out_dir / "val.jsonl", val)
    write_jsonl(a.out_dir / "test.jsonl", test)
    print(f"Wrote {len(rows)} rows -> train={len(train)}, val={len(val)}, test={len(test)} in {a.out_dir}")


if __name__ == "__main__":
    main()
