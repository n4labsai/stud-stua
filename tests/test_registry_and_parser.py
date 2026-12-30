"""Tests for registry specs, FunctionGemma syntax round-trips, and JSON-schema validation."""

from __future__ import annotations

from pathlib import Path

from stud.registry import (
    Registry,
    build_developer_message,
    calls_to_stud_records,
    format_function_call,
    format_stud_records,
    format_stua_actions,
    parse_function_calls,
    validate_stud_record,
    validate_stua_action,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_registry_loads_all_default_specs() -> None:
    reg = Registry.from_dir(REPO_ROOT / "registry")
    assert len(reg.schemas) == 8
    assert len(reg.tools) == 11
    stud_decls = reg.stud_tool_declarations()
    stua_decls = reg.stua_tool_declarations()
    assert all(d["function"]["name"].startswith("extract_") for d in stud_decls)
    assert len(stua_decls) == 11


def test_functiongemma_format_and_parse_roundtrip() -> None:
    records = [
        {
            "type": "calendar_event",
            "data": {
                "title": "Lunch with Priya, Tom & Sam: Q1 kickoff",
                "start_datetime": "2027-01-01T12:00:00",
                "duration_minutes": 60,
                "attendees": ["Priya", "Tom", "Sam"],
            },
        },
        {
            "type": "expense",
            "data": {"amount": 42.5, "currency": "USD", "merchant": "Chipotle"},
        },
    ]
    serialized = format_stud_records(records)
    assert "<start_function_call>call:extract_calendar_event{" in serialized
    assert "<escape>" in serialized
    parsed_calls = parse_function_calls(serialized)
    recovered = calls_to_stud_records(parsed_calls)
    assert recovered == records


def test_stua_format_parse_and_empty() -> None:
    actions = [
        {"name": "set_timer", "arguments": {"duration_seconds": 600, "label": "tea"}},
        {"name": "add_todo", "arguments": {"task": "Buy lemons", "list": "groceries"}},
    ]
    txt = format_stua_actions(actions)
    assert parse_function_calls(txt) == actions
    assert parse_function_calls(format_stua_actions([])) == []
    assert parse_function_calls("No action needed.") == []


def test_parse_handles_stripped_special_tokens_and_booleans() -> None:
    raw = 'call:custom_fn{enabled:true,count:3,ratio:0.75,note:"hello, world",tags:["a","b"]}'
    parsed = parse_function_calls(raw)
    assert parsed == [
        {
            "name": "custom_fn",
            "arguments": {"enabled": True, "count": 3, "ratio": 0.75, "note": "hello, world", "tags": ["a", "b"]},
        }
    ]


def test_validation_catches_errors_and_accepts_valid() -> None:
    reg = Registry.from_dir(REPO_ROOT / "registry")
    assert validate_stud_record(
        {"type": "expense", "data": {"amount": 18.0, "currency": "USD", "category": "transport"}}, reg
    ) == []
    errs = validate_stud_record(
        {"type": "expense", "data": {"amount": "forty", "category": "invalid_cat", "extra": 1}}, reg
    )
    assert any("currency" in e for e in errs)
    assert any("number" in e for e in errs)
    assert any("invalid_cat" in e for e in errs)
    assert any("Unknown field: extra" in e for e in errs)

    assert validate_stua_action({"name": "set_timer", "arguments": {"duration_seconds": 90}}, reg) == []
    assert validate_stua_action({"name": "set_timer", "arguments": {"duration_seconds": 0}}, reg) != []


def test_developer_prompt_includes_weekday_and_mode() -> None:
    msg_stud = build_developer_message("stud", "2026-12-30T09:30:00")
    msg_stua = build_developer_message("stua", "2026-12-30T09:30:00")
    assert "Wednesday" in msg_stud and "STUD" in msg_stud
    assert "2026-12-30T09:30:00" in msg_stua and "STUA" in msg_stua
    assert "You are a model that can do function calling with the following functions" in msg_stua
