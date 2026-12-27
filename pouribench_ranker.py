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

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "pouribench_config.json"
FREE_MODELS_PATH = SCRIPT_DIR / "free_models.txt"
RECOMMENDED_MODELS_PATH = SCRIPT_DIR / "recommended_models.txt"

DATA_DIR = SCRIPT_DIR / "docs" / "data"
POURIBENCH_JSON_PATH = DATA_DIR / "pouribench.json"
ALL_MODELS_JSON_PATH = DATA_DIR / "all_models.json"
POURIBENCH_CSV_PATH = DATA_DIR / "pouribench.csv"

OMNISCIENCE_API_URL = "https://artificialanalysis.ai/api/evaluations/omniscience/models"

DEFAULT_CONFIG = {
    "min_intelligence_index_quantile": 0.5,
    "min_accuracy_quantile": 0.5,
    "max_hallucination_rate_quantile": 0.5,
    "max_eval_time_quantile": 0.5,
    "include_deprecated": True,
}

REQUEST_TIMEOUT_SECONDS = 30
REQUEST_RETRIES = 2
JSON_EPSILON = 1e-6


@dataclass(frozen=True)
class AppConfig:
    min_intelligence_index_quantile: float
    min_accuracy_quantile: float
    max_hallucination_rate_quantile: float
    max_eval_time_quantile: float
    include_deprecated: bool


@dataclass
class ParseStats:
    raw_total: int = 0
    deprecated_total: int = 0
    deprecated_skipped: int = 0
    missing_metrics_skipped: int = 0
    invalid_skipped: int = 0
    duplicates_skipped: int = 0
    conflicts_ignored: int = 0


def is_real_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def clean_slug(value) -> str | None:
    if not isinstance(value, str):
        return None
    slug = value.strip()
    if not slug or " " in slug or "/" in slug:
        return None
    return slug


def extract_model_id(obj: dict) -> str | None:
    raw_id = obj.get("id")
    if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool):
        text = str(raw_id).strip()
        return text or None
    return None


def validate_quantile(name: str, value) -> float:
    if not is_real_number(value):
        raise ValueError(f"Config '{name}' must be a finite number between 0 and 1.")
    num = float(value)
    if num < 0.0 or num > 1.0:
        raise ValueError(f"Config '{name}' must be between 0 and 1 (got {num}).")
    return num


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

        unknown_keys = sorted(set(loaded) - set(DEFAULT_CONFIG))
        if unknown_keys:
            warnings.append(f"Ignoring unknown config key(s) in {path.name}: {', '.join(unknown_keys)}")

        missing_keys = sorted(set(DEFAULT_CONFIG) - set(loaded))
        if missing_keys:
            warnings.append(
                f"Using default value(s) for missing config key(s) in {path.name}: {', '.join(missing_keys)}"
            )

        raw = {**DEFAULT_CONFIG, **loaded}

    include_deprecated = raw["include_deprecated"]
    if not isinstance(include_deprecated, bool):
        raise ValueError("Config 'include_deprecated' must be a boolean (true or false).")

    config = AppConfig(
        min_intelligence_index_quantile=validate_quantile(
            "min_intelligence_index_quantile", raw["min_intelligence_index_quantile"]
        ),
        min_accuracy_quantile=validate_quantile(
            "min_accuracy_quantile", raw["min_accuracy_quantile"]
        ),
        max_hallucination_rate_quantile=validate_quantile(
            "max_hallucination_rate_quantile", raw["max_hallucination_rate_quantile"]
        ),
        max_eval_time_quantile=validate_quantile(
            "max_eval_time_quantile", raw["max_eval_time_quantile"]
        ),
        include_deprecated=include_deprecated,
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


def fetch_omniscience_models(url: str) -> tuple[list, bytes]:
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

    if not isinstance(data, list) or not data:
        raise RuntimeError(f"Expected a non-empty JSON list from {url}, got {type(data).__name__}.")
    return data, raw_bytes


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


def parse_models(raw_items: list, include_deprecated: bool) -> tuple[list[dict], ParseStats, list[str]]:
    stats = ParseStats(raw_total=len(raw_items))
    warnings: list[str] = []
    rows: list[dict] = []

    seen_by_id: dict[str, dict] = {}
    seen_slug_names: dict[tuple[str, str], dict] = {}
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

        raw_intel = item.get("intelligenceIndex")
        raw_eval_time = item.get("evalTimePerTask")
        raw_halluc = item.get("hallucinationRate")
        if raw_intel is None or raw_eval_time is None or raw_halluc is None:
            stats.missing_metrics_skipped += 1
            missing = []
            if raw_intel is None:
                missing.append("intelligenceIndex")
            if raw_eval_time is None:
                missing.append("evalTimePerTask")
            if raw_halluc is None:
                missing.append("hallucinationRate")
            warn_once(f"Skipped '{model_name}': missing {', '.join(missing)}.")
            continue

        if not is_real_number(raw_intel):
            stats.invalid_skipped += 1
            warn_once(f"Skipped '{model_name}': invalid intelligenceIndex ({raw_intel!r}).")
            continue

        if not is_real_number(raw_eval_time) or float(raw_eval_time) < 0.0:
            stats.invalid_skipped += 1
            warn_once(f"Skipped '{model_name}': invalid evalTimePerTask ({raw_eval_time!r}).")
            continue

        if not is_real_number(raw_halluc) or float(raw_halluc) < 0.0 or float(raw_halluc) > 1.0:
            stats.invalid_skipped += 1
            warn_once(f"Skipped '{model_name}': invalid hallucinationRate ({raw_halluc!r}).")
            continue

        intelligence_index = float(raw_intel)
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
                abs(existing["hallucination_rate_percentage"] - hallucination_rate_pct) > 0.05
                or abs(existing["accuracy_percentage"] - acc_pct) > 0.05
                or abs(existing["intelligence_index"] - intelligence_index) > 0.05
                or abs(existing["eval_time_per_task"] - eval_time_per_task) > 0.05
            ):
                stats.conflicts_ignored += 1
                warn_once(
                    f"Conflicting duplicate for '{model_name}' "
                    f"(kept index={existing['intelligence_index']:.2f}, "
                    f"halluc={existing['hallucination_rate_percentage']:.2f}, "
                    f"right={existing['accuracy_percentage']:.2f}, time={existing['eval_time_per_task']:.2f}s; "
                    f"ignored index={intelligence_index:.2f}, halluc={hallucination_rate_pct:.2f}, "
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
            "intelligence_index": intelligence_index,
            "hallucination_rate_percentage": hallucination_rate_pct,
            "accuracy_percentage": acc_pct,
            "eval_time_per_task": eval_time_per_task,
        }
        rows.append(row)
        if model_id:
            seen_by_id[model_id] = row
        if slug:
            seen_slug_names[(slug.lower(), norm_name)] = row
        seen_names.add(norm_name)

    return rows, stats, warnings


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


def compute_thresholds(rows: list[dict], config: AppConfig) -> dict[str, float]:
    return {
        "min_intelligence_index": compute_quantile(
            [r["intelligence_index"] for r in rows], config.min_intelligence_index_quantile
        ),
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


def match_model_entries(rows: list[dict], entries: list[str], filename: str) -> tuple[set[int], list[str]]:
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


def ranking_sort_key(row: dict) -> tuple:
    return (
        -row["intelligence_index"],
        row["hallucination_rate_percentage"],
        row["eval_time_per_task"],
        -row["accuracy_percentage"],
        row["model_name"].lower(),
        row["model_name"],
    )


def enrich_and_sort(
    rows: list[dict],
    thresholds: dict[str, float],
    free_entries: list[str],
    recommended_entries: list[str],
) -> tuple[list[dict], list[str]]:
    free_indices, free_warnings = match_model_entries(rows, free_entries, FREE_MODELS_PATH.name)
    rec_indices, rec_warnings = match_model_entries(rows, recommended_entries, RECOMMENDED_MODELS_PATH.name)
    warnings = free_warnings + rec_warnings

    enriched: list[dict] = []
    for idx, row in enumerate(rows):
        failed_rules: list[str] = []
        if row["intelligence_index"] < thresholds["min_intelligence_index"]:
            failed_rules.append("Intelligence Index")
        if row["hallucination_rate_percentage"] > thresholds["max_hallucination_rate_percentage"]:
            failed_rules.append("Hallucination Rate (%)")
        if row["accuracy_percentage"] < thresholds["min_accuracy_percentage"]:
            failed_rules.append("Right Response (%)")
        if row["eval_time_per_task"] > thresholds["max_eval_time_per_task_seconds"]:
            failed_rules.append("Eval Time per Task (s)")

        is_recommended = idx in rec_indices
        is_free = (idx in free_indices) or is_recommended
        highlight = "recommended" if is_recommended else ("free" if is_free else "none")

        enriched.append(
            {
                **row,
                "is_free": is_free,
                "is_recommended": is_recommended,
                "highlight": highlight,
                "passes_all": len(failed_rules) == 0,
                "failed_rules": failed_rules,
            }
        )

    all_sorted = sorted(enriched, key=ranking_sort_key)
    for rank, row in enumerate(all_sorted, start=1):
        row["rank"] = rank
    return all_sorted, warnings


def build_source_fingerprint(
    raw_api_bytes: bytes,
    config_bytes: bytes,
    free_bytes: bytes,
    recommended_bytes: bytes,
    script_bytes: bytes,
) -> str:
    hasher = hashlib.sha256()
    for label, payload in (
        (b"api", raw_api_bytes),
        (b"config", config_bytes),
        (b"free", free_bytes),
        (b"recommended", recommended_bytes),
        (b"script", script_bytes),
    ):
        hasher.update(label)
        hasher.update(b":")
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


def write_csv(rows: list[dict], path: Path) -> None:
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
            writer.writerow(
                [
                    "Rank",
                    "Model",
                    "Slug",
                    "Intelligence Index",
                    "Hallucination Rate (%)",
                    "Right Response (%)",
                    "Eval Time per Task (s)",
                    "Highlight",
                    "Free",
                    "Recommended",
                ]
            )
            for row in rows:
                writer.writerow(
                    [
                        row["rank"],
                        row["model_name"],
                        row["slug"] or "",
                        f"{row['intelligence_index']:.2f}",
                        f"{row['hallucination_rate_percentage']:.2f}",
                        f"{row['accuracy_percentage']:.2f}",
                        f"{row['eval_time_per_task']:.2f}",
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


def run(force: bool = False) -> None:
    config, warnings, config_bytes = load_config(CONFIG_PATH)
    free_entries, free_bytes, free_list_warnings = load_model_list(FREE_MODELS_PATH)
    rec_entries, rec_bytes, rec_list_warnings = load_model_list(RECOMMENDED_MODELS_PATH)
    warnings.extend(free_list_warnings)
    warnings.extend(rec_list_warnings)

    raw_items, raw_api_bytes = fetch_omniscience_models(OMNISCIENCE_API_URL)
    script_bytes = Path(__file__).read_bytes()
    fingerprint = build_source_fingerprint(
        raw_api_bytes=raw_api_bytes,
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

    parsed_rows, stats, parse_warnings = parse_models(raw_items, config.include_deprecated)
    warnings.extend(parse_warnings)

    if not parsed_rows:
        raise RuntimeError("No valid AA-Omniscience models remained after validation.")

    thresholds = compute_thresholds(parsed_rows, config)
    all_models, match_warnings = enrich_and_sort(
        rows=parsed_rows,
        thresholds=thresholds,
        free_entries=free_entries,
        recommended_entries=rec_entries,
    )
    warnings.extend(match_warnings)

    filtered_models = []
    for idx, row in enumerate((r for r in all_models if r["passes_all"]), start=1):
        filtered_models.append({**row, "rank": idx})

    updated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    metadata = {
        "updated_at_utc": updated_at_utc,
        "source_url": OMNISCIENCE_API_URL,
        "attribution": "Artificial Analysis",
        "attribution_url": "https://artificialanalysis.ai/",
        "source_fingerprint": fingerprint,
        "quantiles": {
            "min_intelligence_index_quantile": config.min_intelligence_index_quantile,
            "min_accuracy_quantile": config.min_accuracy_quantile,
            "max_hallucination_rate_quantile": config.max_hallucination_rate_quantile,
            "max_eval_time_quantile": config.max_eval_time_quantile,
        },
        "include_deprecated": config.include_deprecated,
        "computed_thresholds": thresholds,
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
    write_csv(filtered_models, POURIBENCH_CSV_PATH)

    print(
        f"Updated PouriBench outputs ({updated_at_utc}): "
        f"{len(filtered_models)} passing / {len(all_models)} valid models."
    )
    print(f"Computed thresholds: {json.dumps(thresholds)}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PouriBench leaderboard data from Artificial Analysis.")
    parser.add_argument("--force", action="store_true", help="Regenerate outputs even if source fingerprint matches.")
    args = parser.parse_args()

    try:
        run(force=args.force)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
