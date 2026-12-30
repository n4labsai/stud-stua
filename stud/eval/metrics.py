"""Metrics for STT (WER/CER), STUD (record/field F1, exact match), and STUA (call exact match, arg F1)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any


def _edit_distance(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ai = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def normalize_asr_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def compute_wer_cer(refs: list[str], hyps: list[str]) -> dict[str, float]:
    word_errs = word_total = 0
    char_errs = char_total = 0
    for r, h in zip(refs, hyps):
        rn = normalize_asr_text(r)
        hn = normalize_asr_text(h)
        rw, hw = rn.split(), hn.split()
        word_errs += _edit_distance(rw, hw)
        word_total += max(1, len(rw))
        rc, hc = list(rn), list(hn)
        char_errs += _edit_distance(rc, hc)
        char_total += max(1, len(rc))
    return {
        "wer": round(word_errs / max(1, word_total), 4),
        "cer": round(char_errs / max(1, char_total), 4),
        "samples": len(refs),
    }


def _norm_val(v: Any) -> Any:
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, list):
        return tuple(sorted(str(_norm_val(x)) for x in v))
    if isinstance(v, dict):
        return tuple(sorted((k, _norm_val(val)) for k, val in v.items() if val is not None))
    return v


def _canonical_item(name: str, payload: dict[str, Any]) -> tuple[str, tuple[tuple[str, Any], ...]]:
    return (name, tuple(sorted((k, _norm_val(v)) for k, v in payload.items() if v is not None)))


def _flatten_fields(name: str, payload: dict[str, Any]) -> Counter[tuple[str, str, Any]]:
    c: Counter[tuple[str, str, Any]] = Counter()
    for k, v in payload.items():
        if v is not None:
            c[(name, k, _norm_val(v))] += 1
    return c


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def score_stud(
    golds: list[list[dict[str, Any]]],
    preds: list[list[dict[str, Any]]],
) -> dict[str, float]:
    n = max(1, len(golds))
    exact = 0
    type_exact = 0
    tp = fp = fn = 0
    empty_gold = empty_correct = 0

    for g_list, p_list in zip(golds, preds):
        g_types = Counter(r["type"] for r in g_list)
        p_types = Counter(r["type"] for r in p_list)
        if g_types == p_types:
            type_exact += 1

        g_canon = Counter(_canonical_item(r["type"], r.get("data", {})) for r in g_list)
        p_canon = Counter(_canonical_item(r["type"], r.get("data", {})) for r in p_list)
        if g_canon == p_canon:
            exact += 1

        if not g_list:
            empty_gold += 1
            if not p_list:
                empty_correct += 1

        g_fields: Counter[tuple[str, str, Any]] = Counter()
        p_fields: Counter[tuple[str, str, Any]] = Counter()
        for r in g_list:
            g_fields.update(_flatten_fields(r["type"], r.get("data", {})))
        for r in p_list:
            p_fields.update(_flatten_fields(r["type"], r.get("data", {})))
        overlap = g_fields & p_fields
        tp += sum(overlap.values())
        fp += sum((p_fields - g_fields).values())
        fn += sum((g_fields - p_fields).values())

    prec, rec, f1 = _prf(tp, fp, fn)
    return {
        "samples": len(golds),
        "exact_match": round(exact / n, 4),
        "record_type_acc": round(type_exact / n, 4),
        "field_precision": prec,
        "field_recall": rec,
        "field_f1": f1,
        "no_data_specificity": round(empty_correct / max(1, empty_gold), 4) if empty_gold else 1.0,
    }


def score_stua(
    golds: list[list[dict[str, Any]]],
    preds: list[list[dict[str, Any]]],
) -> dict[str, float]:
    n = max(1, len(golds))
    exact = 0
    tool_exact = 0
    tp = fp = fn = 0
    empty_gold = empty_correct = 0

    for g_list, p_list in zip(golds, preds):
        g_names = Counter(a["name"] for a in g_list)
        p_names = Counter(a["name"] for a in p_list)
        if g_names == p_names:
            tool_exact += 1

        g_canon = Counter(_canonical_item(a["name"], a.get("arguments", {})) for a in g_list)
        p_canon = Counter(_canonical_item(a["name"], a.get("arguments", {})) for a in p_list)
        if g_canon == p_canon:
            exact += 1

        if not g_list:
            empty_gold += 1
            if not p_list:
                empty_correct += 1

        g_args: Counter[tuple[str, str, Any]] = Counter()
        p_args: Counter[tuple[str, str, Any]] = Counter()
        for a in g_list:
            g_args.update(_flatten_fields(a["name"], a.get("arguments", {})))
        for a in p_list:
            p_args.update(_flatten_fields(a["name"], a.get("arguments", {})))
        overlap = g_args & p_args
        tp += sum(overlap.values())
        fp += sum((p_args - g_args).values())
        fn += sum((g_args - p_args).values())

    prec, rec, f1 = _prf(tp, fp, fn)
    return {
        "samples": len(golds),
        "exact_match": round(exact / n, 4),
        "tool_name_acc": round(tool_exact / n, 4),
        "arg_precision": prec,
        "arg_recall": rec,
        "arg_f1": f1,
        "no_action_specificity": round(empty_correct / max(1, empty_gold), 4) if empty_gold else 1.0,
    }
