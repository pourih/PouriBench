from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "pouribench_config.json"
FREE_MODELS_PATH = SCRIPT_DIR / "free_models.txt"
RECOMMENDED_MODELS_PATH = SCRIPT_DIR / "recommended_models.txt"

DATA_DIR = SCRIPT_DIR / "docs" / "data"
POURIBENCH_JSON_PATH = DATA_DIR / "pouribench.json"
ALL_MODELS_JSON_PATH = DATA_DIR / "all_models.json"
POURIBENCH_CSV_PATH = DATA_DIR / "pouribench.csv"

OMNISCIENCE_API_URL = "https://artificialanalysis.ai/api/evaluations/omniscience/models"

DEFAULT_EVALS: list[dict[str, Any]] = [
    {
        "key": "frontiercode_2_0",
        "label": "FrontierCode 2.0",
        "url": "https://artificialanalysis.ai/api/evaluations/frontiercode-2-0/models",
        "score_fields": ["score", "accuracy", "passRate", "resolveRate", "value"],
        "direction": "high",
        "quantile": 0.3333,
        "scale": "auto",
        "enabled": True,
    },
    {
        "key": "frontierphysics",
        "label": "FrontierPhysics",
        "url": "https://artificialanalysis.ai/api/evaluations/frontierphysics/models",
        "score_fields": ["score", "accuracy", "passRate", "value"],
        "direction": "high",
        "quantile": 0.3333,
        "scale": "auto",
        "enabled": True,
    },
    {
        "key": "terminal_bench_science",
        "label": "TB-Science 0.1",
        "url": "https://artificialanalysis.ai/api/evaluations/terminal-bench-science/models",
        "score_fields": ["score", "accuracy", "passRate", "value"],
        "direction": "high",
        "quantile": 0.3333,
        "scale": "auto",
        "enabled": True,
    },
    {
        "key": "hle_diamond",
        "label": "HLE-Diamond",
        "url": "https://artificialanalysis.ai/api/evaluations/hle-diamond/models",
        "score_fields": ["score", "accuracy", "overall", "value"],
        "direction": "high",
        "quantile": 0.3333,
        "scale": "auto",
        "enabled": True,
    },
    {
        "key": "gdp_pdf",
        "label": "GDP.pdf v1.1",
        "url": "https://artificialanalysis.ai/api/evaluations/gdp-pdf/models",
        "score_fields": ["allPass", "all_pass", "score", "accuracy", "value"],
        "direction": "high",
        "quantile": 0.3333,
        "scale": "auto",
        "enabled": True,
    },
    {
        "key": "ifbench",
        "label": "IFBench",
        "url": "https://artificialanalysis.ai/api/evaluations/ifbench/models",
        "score_fields": ["score", "accuracy", "promptLevelStrict", "value"],
        "direction": "high",
        "quantile": 0.3333,
        "scale": "auto",
        "enabled": True,
    },
    {
        "key": "healthbench",
        "label": "HealthBench Pro",
        "url": "https://artificialanalysis.ai/api/evaluations/healthbench/models",
        "score_fields": ["professionalScore", "professional", "healthbenchProfessional", "score", "value"],
        "direction": "high",
        "quantile": 0.3333,
        "scale": "auto",
        "enabled": True,
    },
    {
        "key": "mka",
        "label": "MKA",
        "url": "https://artificialanalysis.ai/api/evaluations/mka/models",
        "score_fields": ["climbWsr", "climb_wsr", "wsr", "score", "accuracy", "value"],
        "direction": "high",
        "quantile": 0.3333,
        "scale": "auto",
        "enabled": True,
    },
    {
        "key": "global_mmlu_lite",
        "label": "Global-MMLU-Lite",
        "url": "https://artificialanalysis.ai/api/evaluations/global-mmlu-lite/models",
        "score_fields": ["score", "accuracy", "value"],
        "direction": "high",
        "quantile": 0.3333,
        "scale": "auto",
        "enabled": True,
    },
]

DEFAULT_CONFIG: dict[str, Any] = {
    "min_accuracy_quantile": 0.3333,
    "max_hallucination_rate_quantile": 0.6667,
    "max_eval_time_quantile": 0.6667,
    "include_deprecated": True,
    "exclude_anthropic": True,
    "max_failed_evals": 1,
    "evals": DEFAULT_EVALS,
}

VALID_SCALES = ("auto", "raw", "ratio_to_pct")
VALID_DIRECTIONS = ("high", "low")
LIST_CONTAINER_KEYS = ("models", "data", "results", "items")

REQUEST_TIMEOUT_SECONDS = 30
REQUEST_RETRIES = 2
JSON_EPSILON = 1e-6
CONFLICT_EPSILON = 0.05


@dataclass(frozen=True)
class EvalConfig:
    key: str
    label: str
    url: str
    score_fields: tuple[str, ...]
    direction: str
    quantile: float
    scale: str
    enabled: bool


@dataclass(frozen=True)
class AppConfig:
    min_accuracy_quantile: float
    max_hallucination_rate_quantile: float
    max_eval_time_quantile: float
    include_deprecated: bool
    exclude_anthropic: bool
    max_failed_evals: int
    evals: tuple[EvalConfig, ...]


@dataclass
class ParseStats:
    raw_total: int = 0
    deprecated_total: int = 0
    deprecated_skipped: int = 0
    missing_metrics_skipped: int = 0
    invalid_skipped: int = 0
    duplicates_skipped: int = 0
    conflicts_ignored: int = 0


def is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def clean_slug(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    slug = value.strip()
    if not slug or " " in slug or "/" in slug:
        return None
    return slug


def extract_model_id(obj: dict[str, Any]) -> str | None:
    raw_id = obj.get("id")
    if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool):
        text = str(raw_id).strip()
        return text or None
    return None


def extract_nested_value(obj: dict[str, Any], field_path: str) -> Any:
    current: Any = obj
    for part in field_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def validate_quantile(name: str, value: Any) -> float:
    if not is_real_number(value):
        raise ValueError(f"Config '{name}' must be a finite number between 0 and 1.")
    num = float(value)
    if num < 0.0 or num > 1.0:
        raise ValueError(f"Config '{name}' must be between 0 and 1 (got {num}).")
    return num


def parse_eval_configs(raw_evals: Any) -> tuple[EvalConfig, ...]:
    if not isinstance(raw_evals, list):
        raise ValueError("Config 'evals' must be a list of eval objects.")

    seen_keys: set[str] = set()
    parsed: list[EvalConfig] = []

    for idx, entry in enumerate(raw_evals):
        if not isinstance(entry, dict):
            raise ValueError(f"Config evals[{idx}] must be a JSON object.")

        raw_key = entry.get("key")
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError(f"Config evals[{idx}].key must be a non-empty string.")
        key = raw_key.strip()
        if key in seen_keys:
            raise ValueError(f"Duplicate eval key in config: '{key}'.")
        seen_keys.add(key)

        raw_label = entry.get("label")
        label = raw_label.strip() if isinstance(raw_label, str) and raw_label.strip() else key

        raw_url = entry.get("url")
        if not isinstance(raw_url, str) or not raw_url.strip().startswith(("http://", "https://")):
            raise ValueError(f"Config evals['{key}'].url must be an http(s) URL.")
        url = raw_url.strip()

        raw_fields = entry.get("score_fields")
        if (
            not isinstance(raw_fields, list)
            or not raw_fields
            or not all(isinstance(f, str) and f.strip() for f in raw_fields)
        ):
            raise ValueError(f"Config evals['{key}'].score_fields must be a non-empty list of strings.")
        score_fields = tuple(f.strip() for f in raw_fields)

        direction = entry.get("direction", "high")
        if direction not in VALID_DIRECTIONS:
            raise ValueError(f"Config evals['{key}'].direction must be one of {VALID_DIRECTIONS}.")

        default_q = 0.3333 if direction == "high" else 0.6667
        quantile = validate_quantile(f"evals['{key}'].quantile", entry.get("quantile", default_q))

        scale = entry.get("scale", "auto")
        if scale not in VALID_SCALES:
            raise ValueError(f"Config evals['{key}'].scale must be one of {VALID_SCALES}.")

        enabled = entry.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"Config evals['{key}'].enabled must be a boolean.")

        parsed.append(
            EvalConfig(
                key=key,
                label=label,
                url=url,
                score_fields=score_fields,
                direction=direction,
                quantile=quantile,
                scale=scale,
                enabled=enabled,
            )
        )

    return tuple(parsed)


def load_config(path: Path) -> tuple[AppConfig, list[str], bytes]:
    warnings: list[str] = []
    if not path.exists():
        raw = dict(DEFAULT_CONFIG)
        raw_bytes = json.dumps(DEFAULT_CONFIG, sort_keys=True).encode("utf-8")
        warnings.append(f"Config file {path.name} not found; using built-in defaults.")
    else:
        raw_bytes = path.read_bytes()
        try:
            loaded = json.loads(raw_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in config file {path}: {exc}") from exc
        except OSError as exc:
            raise OSError(f"Could not read config file {path}: {exc}") from exc

        if not isinstance(loaded, dict):
            raise ValueError(f"Config file {path} must contain a JSON object.")

        allowed_keys = set(DEFAULT_CONFIG)
        unknown_keys = sorted(set(loaded) - allowed_keys)
        if unknown_keys:
            warnings.append(f"Ignoring unknown config key(s) in {path.name}: {', '.join(unknown_keys)}")

        missing_keys = sorted(allowed_keys - set(loaded))
        if missing_keys:
            warnings.append(
                f"Using default value(s) for missing config key(s) in {path.name}: {', '.join(missing_keys)}"
            )

        raw = {**DEFAULT_CONFIG, **loaded}

    include_deprecated = raw["include_deprecated"]
    if not isinstance(include_deprecated, bool):
        raise ValueError("Config 'include_deprecated' must be a boolean (true or false).")

    exclude_anthropic = raw["exclude_anthropic"]
    if not isinstance(exclude_anthropic, bool):
        raise ValueError("Config 'exclude_anthropic' must be a boolean (true or false).")

    max_failed_evals = raw["max_failed_evals"]
    if isinstance(max_failed_evals, bool) or not isinstance(max_failed_evals, int) or max_failed_evals < 0:
        raise ValueError("Config 'max_failed_evals' must be a non-negative integer (e.g. 0 or 1).")

    config = AppConfig(
        min_accuracy_quantile=validate_quantile("min_accuracy_quantile", raw["min_accuracy_quantile"]),
        max_hallucination_rate_quantile=validate_quantile(
            "max_hallucination_rate_quantile", raw["max_hallucination_rate_quantile"]
        ),
        max_eval_time_quantile=validate_quantile("max_eval_time_quantile", raw["max_eval_time_quantile"]),
        include_deprecated=include_deprecated,
        exclude_anthropic=exclude_anthropic,
        max_failed_evals=max_failed_evals,
        evals=parse_eval_configs(raw["evals"]),
    )
    return config, warnings, raw_bytes


def load_model_list(path: Path) -> tuple[list[str], bytes, list[str]]:
    warnings: list[str] = []
    if not path.exists():
        warnings.append(f"List file {path.name} not found; treating as empty.")
        return [], b"", warnings

    raw_bytes = path.read_bytes()
    entries: list[str] = []
    seen: set[str] = set()
    for line in raw_bytes.decode("utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key = normalize_text(stripped)
        if key not in seen:
            seen.add(key)
            entries.append(stripped)
    return entries, raw_bytes, warnings


def fetch_json(url: str) -> tuple[Any, bytes]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json",
        },
    )
    raw_bytes = b""
    for attempt in range(REQUEST_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Unexpected HTTP status {resp.status} from {url}.")
                raw_bytes = resp.read()
                break
        except urllib.error.HTTPError as exc:
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if retryable and attempt < REQUEST_RETRIES:
                time.sleep(1.5)
                continue
            raise RuntimeError(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < REQUEST_RETRIES:
                time.sleep(1.5)
                continue
            raise RuntimeError(f"Network error fetching {url}: {exc}") from exc

    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Endpoint {url} did not return valid JSON: {exc}") from exc

    return data, raw_bytes


def extract_items_list(data: Any, url: str) -> list[Any]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for container_key in LIST_CONTAINER_KEYS:
            value = data.get(container_key)
            if isinstance(value, list):
                return value
    raise RuntimeError(
        f"Endpoint {url} did not return a JSON list or an object containing one of {LIST_CONTAINER_KEYS}."
    )


def validate_omni_pair(net_score: float, accuracy_pct: float) -> tuple[float, float, float] | None:
    if not (math.isfinite(net_score) and math.isfinite(accuracy_pct)):
        return None
    if net_score < -100.0 - JSON_EPSILON or net_score > 100.0 + JSON_EPSILON:
        return None
    if accuracy_pct < 0.0 - JSON_EPSILON or accuracy_pct > 100.0 + JSON_EPSILON:
        return None
    wrong_pct = accuracy_pct - net_score
    if wrong_pct < -JSON_EPSILON or wrong_pct > 100.0 + JSON_EPSILON:
        return None

    return (
        min(100.0, max(-100.0, net_score)),
        min(100.0, max(0.0, accuracy_pct)),
        min(100.0, max(0.0, wrong_pct)),
    )


def parse_models(raw_items: list[Any], include_deprecated: bool) -> tuple[list[dict[str, Any]], ParseStats, list[str]]:
    stats = ParseStats(raw_total=len(raw_items))
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []

    seen_by_id: dict[str, dict[str, Any]] = {}
    seen_slug_names: dict[tuple[str, str], dict[str, Any]] = {}
    seen_names: set[str] = set()

    def warn_once(msg: str) -> None:
        if msg not in warnings:
            warnings.append(msg)

    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            stats.invalid_skipped += 1
            warn_once(f"Skipped non-object item at index {idx}.")
            continue

        raw_name_val = item.get("name")
        raw_short_val = item.get("shortName")
        full_name = raw_name_val.strip() if isinstance(raw_name_val, str) and raw_name_val.strip() else None
        short_name = raw_short_val.strip() if isinstance(raw_short_val, str) and raw_short_val.strip() else None
        model_name = full_name or short_name

        raw_score = item.get("score")
        raw_acc = item.get("accuracy")
        if model_name is None or not is_real_number(raw_score) or not is_real_number(raw_acc):
            stats.invalid_skipped += 1
            warn_once(f"Skipped malformed model entry at index {idx} ({model_name or 'unnamed'}).")
            continue

        acc_ratio = float(raw_acc)
        if acc_ratio < 0.0 or acc_ratio > 1.0:
            stats.invalid_skipped += 1
            warn_once(f"Skipped '{model_name}': accuracy ratio out of [0, 1] ({acc_ratio}).")
            continue

        validated = validate_omni_pair(float(raw_score), acc_ratio * 100.0)
        if validated is None:
            stats.invalid_skipped += 1
            warn_once(
                f"Skipped '{model_name}': score/accuracy violated AA-Omniscience v1.1 bounds "
                f"(score={raw_score}, accuracy={raw_acc})."
            )
            continue

        raw_deprecated = item.get("deprecated", False)
        if isinstance(raw_deprecated, bool):
            is_deprecated = raw_deprecated
        else:
            is_deprecated = False
            warn_once(f"'{model_name}' had non-boolean 'deprecated' value ({raw_deprecated!r}); treated as False.")

        if is_deprecated:
            stats.deprecated_total += 1
            if not include_deprecated:
                stats.deprecated_skipped += 1
                continue

        raw_eval_time = item.get("evalTimePerTask")
        raw_halluc = item.get("hallucinationRate")
        if raw_eval_time is None or raw_halluc is None:
            stats.missing_metrics_skipped += 1
            missing = []
            if raw_eval_time is None:
                missing.append("evalTimePerTask")
            if raw_halluc is None:
                missing.append("hallucinationRate")
            warn_once(f"Skipped '{model_name}': missing {', '.join(missing)}.")
            continue

        if not is_real_number(raw_eval_time) or float(raw_eval_time) < 0.0:
            stats.invalid_skipped += 1
            warn_once(f"Skipped '{model_name}': invalid evalTimePerTask ({raw_eval_time!r}).")
            continue

        if not is_real_number(raw_halluc) or float(raw_halluc) < 0.0 or float(raw_halluc) > 1.0:
            stats.invalid_skipped += 1
            warn_once(f"Skipped '{model_name}': invalid hallucinationRate ({raw_halluc!r}).")
            continue

        eval_time_per_task = float(raw_eval_time)
        hallucination_rate_pct = float(raw_halluc) * 100.0
        _, acc_pct, _ = validated
        model_id = extract_model_id(item)
        slug = clean_slug(item.get("slug"))
        norm_name = normalize_text(model_name)

        existing = None
        if model_id and model_id in seen_by_id:
            existing = seen_by_id[model_id]
        elif not model_id and slug and (slug.lower(), norm_name) in seen_slug_names:
            existing = seen_slug_names[(slug.lower(), norm_name)]

        if existing is not None:
            stats.duplicates_skipped += 1
            if (
                abs(existing["hallucination_rate_percentage"] - hallucination_rate_pct) > CONFLICT_EPSILON
                or abs(existing["accuracy_percentage"] - acc_pct) > CONFLICT_EPSILON
                or abs(existing["eval_time_per_task"] - eval_time_per_task) > CONFLICT_EPSILON
            ):
                stats.conflicts_ignored += 1
                warn_once(
                    f"Conflicting duplicate for '{model_name}' "
                    f"(kept halluc={existing['hallucination_rate_percentage']:.2f}, "
                    f"right={existing['accuracy_percentage']:.2f}, time={existing['eval_time_per_task']:.2f}s; "
                    f"ignored halluc={hallucination_rate_pct:.2f}, "
                    f"right={acc_pct:.2f}, time={eval_time_per_task:.2f}s)."
                )
            continue

        if model_id and norm_name in seen_names:
            warn_once(f"Kept multiple distinct model IDs sharing display name '{model_name}'.")
        elif not model_id and norm_name in seen_names:
            stats.duplicates_skipped += 1
            continue

        row = {
            "id": model_id,
            "slug": slug,
            "model_name": model_name,
            "deprecated": is_deprecated,
            "hallucination_rate_percentage": hallucination_rate_pct,
            "accuracy_percentage": acc_pct,
            "eval_time_per_task": eval_time_per_task,
            "eval_scores": {},
        }
        rows.append(row)
        if model_id:
            seen_by_id[model_id] = row
        if slug:
            seen_slug_names[(slug.lower(), norm_name)] = row
        seen_names.add(norm_name)

    return rows, stats, warnings


def build_row_lookup(rows: list[dict[str, Any]]) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[str, list[int]]]:
    by_id: dict[str, list[int]] = {}
    by_slug: dict[str, list[int]] = {}
    by_name: dict[str, list[int]] = {}

    for idx, row in enumerate(rows):
        if row["id"]:
            by_id.setdefault(row["id"], []).append(idx)
        if row["slug"]:
            by_slug.setdefault(row["slug"].lower(), []).append(idx)
        by_name.setdefault(normalize_text(row["model_name"]), []).append(idx)

    return by_id, by_slug, by_name


def match_eval_item_to_rows(
    item: dict[str, Any],
    by_id: dict[str, list[int]],
    by_slug: dict[str, list[int]],
    by_name: dict[str, list[int]],
) -> list[int]:
    model_id = extract_model_id(item)
    if model_id and model_id in by_id:
        return by_id[model_id]

    slug = clean_slug(item.get("slug"))
    if slug and slug.lower() in by_slug:
        return by_slug[slug.lower()]

    for name_key in ("name", "shortName"):
        raw_val = item.get(name_key)
        if isinstance(raw_val, str) and raw_val.strip():
            norm = normalize_text(raw_val)
            if norm in by_name:
                return by_name[norm]

    return []


def detect_score_field(items: list[Any], candidates: tuple[str, ...]) -> str | None:
    for field_path in candidates:
        for item in items:
            if not isinstance(item, dict):
                continue
            val = extract_nested_value(item, field_path)
            if is_real_number(val):
                return field_path
    return None


def compute_quantile(values: list[float], quantile: float) -> float:
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        val = float(sorted_vals[0])
    else:
        pos = quantile * (len(sorted_vals) - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        frac = pos - lo
        val = float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))
    return 0.0 if val == 0.0 else val


def collect_eval_scores(
    rows: list[dict[str, Any]],
    eval_cfg: EvalConfig,
    raw_payload: Any,
    by_id: dict[str, list[int]],
    by_slug: dict[str, list[int]],
    by_name: dict[str, list[int]],
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    items = extract_items_list(raw_payload, eval_cfg.url)
    score_field = detect_score_field(items, eval_cfg.score_fields)

    source_info: dict[str, Any] = {
        "key": eval_cfg.key,
        "label": eval_cfg.label,
        "url": eval_cfg.url,
        "direction": eval_cfg.direction,
        "quantile": eval_cfg.quantile,
        "enabled": eval_cfg.enabled,
        "raw_count": len(items),
        "matched_count": 0,
        "detected_score_field": score_field,
        "detected_scale": None,
        "threshold": None,
        "status": "ok",
        "error": None,
    }

    if not items:
        source_info["status"] = "empty"
        warnings.append(f"[{eval_cfg.key}] Endpoint returned an empty list: {eval_cfg.url}")
        return source_info, warnings

    if score_field is None:
        source_info["status"] = "no_score_field"
        warnings.append(
            f"[{eval_cfg.key}] None of score_fields {list(eval_cfg.score_fields)} had numeric values. "
            f"Run with --probe to inspect keys."
        )
        return source_info, warnings

    raw_by_row: dict[int, float] = {}
    conflicts = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_val = extract_nested_value(item, score_field)
        if not is_real_number(raw_val):
            continue
        num_val = float(raw_val)
        matched_indices = match_eval_item_to_rows(item, by_id, by_slug, by_name)
        for row_idx in matched_indices:
            if row_idx in raw_by_row:
                if abs(raw_by_row[row_idx] - num_val) > CONFLICT_EPSILON:
                    conflicts += 1
                continue
            raw_by_row[row_idx] = num_val

    if not raw_by_row:
        source_info["status"] = "no_matching_models"
        warnings.append(f"[{eval_cfg.key}] Fetched {len(items)} rows, but matched 0 Omniscience models.")
        return source_info, warnings

    raw_values = list(raw_by_row.values())
    if eval_cfg.scale == "ratio_to_pct":
        scale_mode = "ratio_to_pct"
    elif eval_cfg.scale == "raw":
        scale_mode = "raw"
    else:
        scale_mode = "ratio_to_pct" if all(0.0 <= v <= 1.0 for v in raw_values) else "raw"

    factor = 100.0 if scale_mode == "ratio_to_pct" else 1.0
    scaled_values: list[float] = []
    for row_idx, val in raw_by_row.items():
        scaled = val * factor
        rows[row_idx]["eval_scores"][eval_cfg.key] = scaled
        scaled_values.append(scaled)

    threshold = compute_quantile(scaled_values, eval_cfg.quantile)
    source_info["detected_scale"] = scale_mode
    source_info["matched_count"] = len(raw_by_row)
    source_info["threshold"] = threshold

    if conflicts > 0:
        warnings.append(f"[{eval_cfg.key}] Ignored {conflicts} conflicting duplicate score(s).")

    return source_info, warnings


def flatten_numeric_fields(obj: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in obj.items():
        full_key = f"{prefix}.{k}" if prefix else str(k)
        if is_real_number(v):
            out[full_key] = float(v)
        elif isinstance(v, dict) and prefix.count(".") < 2:
            out.update(flatten_numeric_fields(v, full_key))
    return out


def probe_evals(config: AppConfig) -> None:
    print("Probing configured Artificial Analysis eval endpoints (no files written)...\n")
    for ev in config.evals:
        status_tag = "enabled" if ev.enabled else "disabled"
        print(f"=== {ev.key} ({ev.label}, {status_tag}) ===")
        print(f"  URL: {ev.url}")
        try:
            data, _ = fetch_json(ev.url)
        except Exception as exc:
            print(f"  ERROR: {exc}\n")
            continue

        try:
            items = extract_items_list(data, ev.url)
        except Exception as exc:
            top_keys = list(data.keys())[:15] if isinstance(data, dict) else type(data).__name__
            print(f"  SCHEMA WARNING: {exc} (top-level: {top_keys})\n")
            continue

        print(f"  Items: {len(items)}")
        first_dict = next((x for x in items if isinstance(x, dict)), None)
        if first_dict is None:
            print("  No dict items found.\n")
            continue

        matched_field = detect_score_field(items, ev.score_fields)
        print(f"  Candidate match: {matched_field!r} (checked {list(ev.score_fields)})")
        if matched_field is not None:
            vals = [
                float(v)
                for item in items
                if isinstance(item, dict) and is_real_number((v := extract_nested_value(item, matched_field)))
            ]
            if vals:
                print(f"  Matched field range: min={min(vals):.4f}, max={max(vals):.4f}, count={len(vals)}")

        num_fields = flatten_numeric_fields(first_dict)
        preview = ", ".join(f"{k}={v}" for k, v in list(num_fields.items())[:15])
        print(f"  Sample numeric fields: {preview or '(none)'}")
        id_preview = {k: first_dict.get(k) for k in ("id", "slug", "name", "shortName") if k in first_dict}
        print(f"  Sample ID fields: {id_preview}\n")


def compute_base_thresholds(rows: list[dict[str, Any]], config: AppConfig) -> dict[str, float]:
    return {
        "min_accuracy_percentage": compute_quantile(
            [r["accuracy_percentage"] for r in rows], config.min_accuracy_quantile
        ),
        "max_hallucination_rate_percentage": compute_quantile(
            [r["hallucination_rate_percentage"] for r in rows], config.max_hallucination_rate_quantile
        ),
        "max_eval_time_per_task_seconds": compute_quantile(
            [r["eval_time_per_task"] for r in rows], config.max_eval_time_quantile
        ),
    }


def match_model_entries(rows: list[dict[str, Any]], entries: list[str], filename: str) -> tuple[set[int], list[str]]:
    warnings: list[str] = []
    matched_indices: set[int] = set()

    for entry in entries:
        norm_entry = normalize_text(entry)
        slug_entry = entry.strip().lower()
        id_entry = entry.strip()

        hits = []
        for idx, row in enumerate(rows):
            if (
                (row["id"] is not None and row["id"] == id_entry)
                or (row["slug"] is not None and row["slug"].lower() == slug_entry)
                or normalize_text(row["model_name"]) == norm_entry
            ):
                hits.append(idx)

        if not hits:
            warnings.append(f"Unmatched entry in {filename}: '{entry}'")
        else:
            matched_indices.update(hits)

    return matched_indices, warnings


def ranking_sort_key(row: dict[str, Any]) -> tuple:
    return (
        row["hallucination_rate_percentage"],
        row["eval_time_per_task"],
        -row["accuracy_percentage"],
        row["model_name"].lower(),
        row["model_name"],
    )


def enrich_and_sort(
    rows: list[dict[str, Any]],
    base_thresholds: dict[str, float],
    eval_configs: tuple[EvalConfig, ...],
    eval_sources: dict[str, dict[str, Any]],
    free_entries: list[str],
    recommended_entries: list[str],
    exclude_anthropic: bool = False,
    max_failed_evals: int = 0,
) -> tuple[list[dict[str, Any]], list[str]]:
    free_indices, free_warnings = match_model_entries(rows, free_entries, FREE_MODELS_PATH.name)
    rec_indices, rec_warnings = match_model_entries(rows, recommended_entries, RECOMMENDED_MODELS_PATH.name)
    warnings = free_warnings + rec_warnings

    active_evals = [
        ev for ev in eval_configs if ev.enabled and eval_sources.get(ev.key, {}).get("threshold") is not None
    ]

    enriched: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        failed_rules: list[str] = []
        base_failed_count = 0
        if row["hallucination_rate_percentage"] > base_thresholds["max_hallucination_rate_percentage"]:
            failed_rules.append("Hallucination Rate (%)")
            base_failed_count += 1
        if row["accuracy_percentage"] < base_thresholds["min_accuracy_percentage"]:
            failed_rules.append("Right Response (%)")
            base_failed_count += 1
        if row["eval_time_per_task"] > base_thresholds["max_eval_time_per_task_seconds"]:
            failed_rules.append("Eval Time per Task (s)")
            base_failed_count += 1

        normalized_scores: dict[str, float | None] = {}
        evals_scored = 0
        evals_passed = 0
        eval_failed_count = 0
        for ev in eval_configs:
            if not ev.enabled:
                continue
            score = row["eval_scores"].get(ev.key)
            normalized_scores[ev.key] = score
            if ev not in active_evals or score is None:
                continue
            evals_scored += 1
            threshold = float(eval_sources[ev.key]["threshold"])
            if ev.direction == "high":
                passed = score >= threshold
            else:
                passed = score <= threshold
            if passed:
                evals_passed += 1
            else:
                failed_rules.append(ev.label)
                eval_failed_count += 1

        if exclude_anthropic and "claude" in row["model_name"].lower():
            failed_rules.append("Being made by Anthropic")
            base_failed_count += 1

        is_recommended = idx in rec_indices
        is_free = (idx in free_indices) or is_recommended
        highlight = "recommended" if is_recommended else ("free" if is_free else "none")

        enriched.append(
            {
                **row,
                "eval_scores": normalized_scores,
                "evals_scored": evals_scored,
                "evals_passed": evals_passed,
                "evals_available": len(active_evals),
                "is_free": is_free,
                "is_recommended": is_recommended,
                "highlight": highlight,
                "passes_all": base_failed_count == 0 and eval_failed_count <= max_failed_evals,
                "failed_rules": failed_rules,
            }
        )

    all_sorted = sorted(enriched, key=ranking_sort_key)
    for rank, row in enumerate(all_sorted, start=1):
        row["rank"] = rank
    return all_sorted, warnings


def build_source_fingerprint(
    raw_api_bytes: bytes,
    eval_payload_bytes: list[tuple[str, bytes]],
    config_bytes: bytes,
    free_bytes: bytes,
    recommended_bytes: bytes,
    script_bytes: bytes,
) -> str:
    hasher = hashlib.sha256()
    for label, payload in (
        ("api", raw_api_bytes),
        ("config", config_bytes),
        ("free", free_bytes),
        ("recommended", recommended_bytes),
        ("script", script_bytes),
    ):
        hasher.update(label.encode("utf-8"))
        hasher.update(b":")
        hasher.update(hashlib.sha256(payload).digest())
        hasher.update(b"\n")
    for key, payload in sorted(eval_payload_bytes, key=lambda pair: pair[0]):
        hasher.update(f"eval:{key}:".encode("utf-8"))
        hasher.update(hashlib.sha256(payload).digest())
        hasher.update(b"\n")
    return hasher.hexdigest()


def read_existing_fingerprint(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data.get("metadata")
        if isinstance(meta, dict) and isinstance(meta.get("source_fingerprint"), str):
            return meta["source_fingerprint"]
    except (OSError, json.JSONDecodeError):
        return None
    return None


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=path.suffix,
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def write_csv(rows: list[dict[str, Any]], eval_defs: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=path.suffix,
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            writer = csv.writer(tmp_file)
            headers = [
                "Rank",
                "Model",
                "Slug",
                "Hallucination Rate (%)",
                "Right Response (%)",
                "Eval Time per Task (s)",
                "Evals Scored",
                "Evals Active",
            ] + [ev["label"] for ev in eval_defs] + [
                "Highlight",
                "Free",
                "Recommended",
            ]
            writer.writerow(headers)
            for row in rows:
                eval_cells = []
                for ev in eval_defs:
                    val = row["eval_scores"].get(ev["key"])
                    eval_cells.append(f"{val:.2f}" if is_real_number(val) else "")
                writer.writerow(
                    [
                        row["rank"],
                        row["model_name"],
                        row["slug"] or "",
                        f"{row['hallucination_rate_percentage']:.2f}",
                        f"{row['accuracy_percentage']:.2f}",
                        f"{row['eval_time_per_task']:.2f}",
                        row["evals_scored"],
                        row["evals_available"],
                    ]
                    + eval_cells
                    + [
                        row["highlight"],
                        str(row["is_free"]).lower(),
                        str(row["is_recommended"]).lower(),
                    ]
                )
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def run(force: bool = False, strict: bool = False) -> None:
    config, warnings, config_bytes = load_config(CONFIG_PATH)
    free_entries, free_bytes, free_list_warnings = load_model_list(FREE_MODELS_PATH)
    rec_entries, rec_bytes, rec_list_warnings = load_model_list(RECOMMENDED_MODELS_PATH)
    warnings.extend(free_list_warnings)
    warnings.extend(rec_list_warnings)

    raw_omni_data, raw_omni_bytes = fetch_json(OMNISCIENCE_API_URL)
    raw_omni_items = extract_items_list(raw_omni_data, OMNISCIENCE_API_URL)
    if not raw_omni_items:
        raise RuntimeError(f"Expected a non-empty list from {OMNISCIENCE_API_URL}.")

    fetched_evals: dict[str, Any] = {}
    eval_fetch_errors: dict[str, str] = {}
    eval_payload_bytes: list[tuple[str, bytes]] = []

    for ev in config.evals:
        if not ev.enabled:
            continue
        try:
            payload, raw_bytes = fetch_json(ev.url)
            fetched_evals[ev.key] = payload
            eval_payload_bytes.append((ev.key, b"OK:" + raw_bytes))
        except Exception as exc:
            err_msg = str(exc)
            eval_fetch_errors[ev.key] = err_msg
            eval_payload_bytes.append((ev.key, f"ERR:{err_msg}".encode("utf-8")))
            if strict:
                raise RuntimeError(f"Strict mode: failed fetching '{ev.key}' ({ev.url}): {err_msg}") from exc
            warnings.append(f"[{ev.key}] Fetch failed (skipped this run): {err_msg}")

    script_bytes = Path(__file__).read_bytes()
    fingerprint = build_source_fingerprint(
        raw_api_bytes=raw_omni_bytes,
        eval_payload_bytes=eval_payload_bytes,
        config_bytes=config_bytes,
        free_bytes=free_bytes,
        recommended_bytes=rec_bytes,
        script_bytes=script_bytes,
    )

    outputs_exist = (
        POURIBENCH_JSON_PATH.exists()
        and ALL_MODELS_JSON_PATH.exists()
        and POURIBENCH_CSV_PATH.exists()
    )
    if not force and outputs_exist and read_existing_fingerprint(POURIBENCH_JSON_PATH) == fingerprint:
        print("No changes in API data, config, model lists, or script. Skipped writing outputs.")
        return

    parsed_rows, stats, parse_warnings = parse_models(raw_omni_items, config.include_deprecated)
    warnings.extend(parse_warnings)

    if not parsed_rows:
        raise RuntimeError("No valid AA-Omniscience models remained after validation.")

    by_id, by_slug, by_name = build_row_lookup(parsed_rows)
    eval_sources: dict[str, dict[str, Any]] = {}
    for ev in config.evals:
        if not ev.enabled:
            continue
        if ev.key in eval_fetch_errors:
            eval_sources[ev.key] = {
                "key": ev.key,
                "label": ev.label,
                "url": ev.url,
                "direction": ev.direction,
                "quantile": ev.quantile,
                "enabled": True,
                "raw_count": 0,
                "matched_count": 0,
                "detected_score_field": None,
                "detected_scale": None,
                "threshold": None,
                "status": "fetch_error",
                "error": eval_fetch_errors[ev.key],
            }
            continue
        try:
            source_info, eval_warnings = collect_eval_scores(
                rows=parsed_rows,
                eval_cfg=ev,
                raw_payload=fetched_evals[ev.key],
                by_id=by_id,
                by_slug=by_slug,
                by_name=by_name,
            )
            eval_sources[ev.key] = source_info
            warnings.extend(eval_warnings)
            if strict and source_info["status"] != "ok":
                raise RuntimeError(
                    f"Strict mode: eval '{ev.key}' ended with status '{source_info['status']}'."
                )
        except Exception as exc:
            err_msg = str(exc)
            eval_sources[ev.key] = {
                "key": ev.key,
                "label": ev.label,
                "url": ev.url,
                "direction": ev.direction,
                "quantile": ev.quantile,
                "enabled": True,
                "raw_count": 0,
                "matched_count": 0,
                "detected_score_field": None,
                "detected_scale": None,
                "threshold": None,
                "status": "parse_error",
                "error": err_msg,
            }
            if strict:
                raise RuntimeError(f"Strict mode: failed parsing '{ev.key}': {err_msg}") from exc
            warnings.append(f"[{ev.key}] Parse failed (skipped this run): {err_msg}")

    base_thresholds = compute_base_thresholds(parsed_rows, config)
    all_models, match_warnings = enrich_and_sort(
        rows=parsed_rows,
        base_thresholds=base_thresholds,
        eval_configs=config.evals,
        eval_sources=eval_sources,
        free_entries=free_entries,
        recommended_entries=rec_entries,
        exclude_anthropic=config.exclude_anthropic,
        max_failed_evals=config.max_failed_evals,
    )
    warnings.extend(match_warnings)

    filtered_models = []
    for idx, row in enumerate((r for r in all_models if r["passes_all"]), start=1):
        filtered_models.append({**row, "rank": idx})

    eval_defs = [
        {
            "key": ev.key,
            "label": ev.label,
            "direction": ev.direction,
            "quantile": ev.quantile,
            "status": eval_sources[ev.key]["status"],
            "threshold": eval_sources[ev.key]["threshold"],
            "matched_count": eval_sources[ev.key]["matched_count"],
        }
        for ev in config.evals
        if ev.enabled
    ]

    computed_thresholds = {
        **base_thresholds,
        "evals": {ev["key"]: ev["threshold"] for ev in eval_defs},
    }

    updated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    metadata = {
        "updated_at_utc": updated_at_utc,
        "source_url": OMNISCIENCE_API_URL,
        "attribution": "Artificial Analysis",
        "attribution_url": "https://artificialanalysis.ai/",
        "source_fingerprint": fingerprint,
        "sort_order": "hallucination_rate_percentage_asc",
        "quantiles": {
            "min_accuracy_quantile": config.min_accuracy_quantile,
            "max_hallucination_rate_quantile": config.max_hallucination_rate_quantile,
            "max_eval_time_quantile": config.max_eval_time_quantile,
        },
        "include_deprecated": config.include_deprecated,
        "exclude_anthropic": config.exclude_anthropic,
        "max_failed_evals": config.max_failed_evals,
        "computed_thresholds": computed_thresholds,
        "eval_definitions": eval_defs,
        "eval_sources": eval_sources,
        "counts": {
            "raw_total": stats.raw_total,
            "valid_total": len(all_models),
            "deprecated_total": stats.deprecated_total,
            "deprecated_skipped": stats.deprecated_skipped,
            "missing_metrics_skipped": stats.missing_metrics_skipped,
            "invalid_skipped": stats.invalid_skipped,
            "duplicates_skipped": stats.duplicates_skipped,
            "conflicts_ignored": stats.conflicts_ignored,
            "filtered_total": len(filtered_models),
            "excluded_total": len(all_models) - len(filtered_models),
            "free_filtered": sum(1 for r in filtered_models if r["is_free"]),
            "recommended_filtered": sum(1 for r in filtered_models if r["is_recommended"]),
            "free_all": sum(1 for r in all_models if r["is_free"]),
            "recommended_all": sum(1 for r in all_models if r["is_recommended"]),
            "evals_enabled": len(eval_defs),
            "evals_active": sum(1 for ev in eval_defs if ev["threshold"] is not None),
        },
        "warnings": warnings,
    }

    pouribench_payload = {
        "metadata": metadata,
        "models": filtered_models,
    }
    all_models_payload = {
        "metadata": metadata,
        "models": all_models,
    }

    atomic_write_text(POURIBENCH_JSON_PATH, json.dumps(pouribench_payload, indent=2) + "\n")
    atomic_write_text(ALL_MODELS_JSON_PATH, json.dumps(all_models_payload, indent=2) + "\n")
    write_csv(filtered_models, eval_defs, POURIBENCH_CSV_PATH)

    print(
        f"Updated PouriBench outputs ({updated_at_utc}): "
        f"{len(filtered_models)} passing / {len(all_models)} valid models "
        f"({metadata['counts']['evals_active']}/{metadata['counts']['evals_enabled']} evals active)."
    )
    print(f"Computed thresholds: {json.dumps(computed_thresholds)}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PouriBench leaderboard data from Artificial Analysis.")
    parser.add_argument("--force", action="store_true", help="Regenerate outputs even if source fingerprint matches.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Abort if any enabled eval endpoint fails or matches zero models.",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Inspect live eval endpoint URLs and JSON field names without writing output files.",
    )
    args = parser.parse_args()

    try:
        if args.probe:
            config, _, _ = load_config(CONFIG_PATH)
            probe_evals(config)
            return
        run(force=args.force, strict=args.strict)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
