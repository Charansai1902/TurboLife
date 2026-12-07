import json
import math
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from django.conf import settings
from django.db import transaction
from django.db.models import Max
from rest_framework.exceptions import ValidationError

import config as ml_config
from apps.engines.models import Engine
from .models import SensorReading


def get_required_feature_columns() -> List[str]:
    """Reads the authoritative ordered feature_columns list from model_metadata.json."""
    meta_path = settings.TURBOLIFE_METADATA_FILE
    try:
        with open(meta_path, "r") as fh:
            meta = json.load(fh)
        cols = meta.get("feature_columns")
        if cols:
            return list(cols)
    except FileNotFoundError:
        pass
    # Fallback matching fd001 trained metadata
    return [
        "sensor_2",
        "sensor_3",
        "sensor_4",
        "sensor_7",
        "sensor_8",
        "sensor_9",
        "sensor_11",
        "sensor_12",
        "sensor_13",
        "sensor_14",
        "sensor_15",
        "sensor_17",
        "sensor_20",
        "sensor_21",
    ]


ALL_TELEMETRY_VALUE_COLUMNS = ml_config.SETTING_COLUMNS + ml_config.SENSOR_COLUMNS


def validate_reading_values(record: Dict[str, Any], required_features: List[str]) -> Dict[str, Any]:
    """Validates cycle and finite numeric values for all required C-MAPSS sensor channels."""
    cycle = record.get("cycle")
    try:
        cycle_int = int(cycle)
    except (TypeError, ValueError):
        raise ValidationError({"cycle": f"Invalid cycle value: {cycle}"})
    if cycle_int < 1:
        raise ValidationError({"cycle": "Cycle must be a positive integer (>= 1)."})

    cleaned: Dict[str, Any] = {"cycle": cycle_int}

    for col in required_features:
        if col not in record or record[col] is None:
            raise ValidationError({col: f"Missing required model feature '{col}'."})
        try:
            val = float(record[col])
        except (TypeError, ValueError):
            raise ValidationError({col: f"Sensor '{col}' must be a valid number."})
        if not math.isfinite(val):
            raise ValidationError({col: f"Sensor '{col}' must be finite (not NaN/Inf)."})
        cleaned[col] = val

    for col in ALL_TELEMETRY_VALUE_COLUMNS:
        if col in cleaned:
            continue
        raw_val = record.get(col, 0.0)
        if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
            raw_val = 0.0
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            raise ValidationError({col: f"Telemetry field '{col}' must be numeric."})
        if not math.isfinite(val):
            raise ValidationError({col: f"Telemetry field '{col}' must be finite."})
        cleaned[col] = val

    return cleaned


def parse_telemetry_bytes(
    raw_bytes: bytes,
    default_engine_number: Optional[int] = None,
) -> pd.DataFrame:
    """
    Parses uploaded C-MAPSS space-delimited (.txt) or CSV (.csv) telemetry bytes
    into a validated DataFrame matching the C-MAPSS schema.
    """
    if not raw_bytes or not raw_bytes.strip():
        raise ValidationError({"file": "Uploaded telemetry file is empty."})

    try:
        text_sample = raw_bytes[:4096].decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValidationError({"file": f"File must be UTF-8 encoded text or CSV: {exc}"})

    first_non_empty = next(
        (line.strip() for line in text_sample.splitlines() if line.strip()),
        "",
    )
    has_header = any(ch.isalpha() for ch in first_non_empty)

    try:
        if has_header:
            df = pd.read_csv(BytesIO(raw_bytes), sep=None, engine="python")
            df.columns = [str(c).strip().lower() for c in df.columns]
            if "engine" in df.columns and "engine_id" not in df.columns:
                df = df.rename(columns={"engine": "engine_id"})
            if "engine_number" in df.columns and "engine_id" not in df.columns:
                df = df.rename(columns={"engine_number": "engine_id"})
        else:
            sep = "," if "," in first_non_empty else r"\s+"
            df = pd.read_csv(BytesIO(raw_bytes), sep=sep, header=None)
            df = df.dropna(axis=1, how="all")
            if df.shape[1] < 16:
                raise ValidationError(
                    {
                        "file": (
                            f"Expected 26 C-MAPSS columns (or CSV with column headers), "
                            f"got {df.shape[1]} columns."
                        )
                    }
                )
            if df.shape[1] > len(ml_config.ALL_COLUMNS):
                df = df.iloc[:, : len(ml_config.ALL_COLUMNS)]
            df.columns = ml_config.ALL_COLUMNS[: df.shape[1]]
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError({"file": f"Failed to parse telemetry file: {exc}"})

    if df.empty:
        raise ValidationError({"file": "Uploaded telemetry file contains no data rows."})

    if "engine_id" not in df.columns:
        if default_engine_number is None:
            raise ValidationError(
                {"file": "Missing 'engine_id' column and no target engine was provided."}
            )
        df["engine_id"] = int(default_engine_number)

    if "cycle" not in df.columns:
        raise ValidationError({"file": "Missing required 'cycle' column."})

    required_features = get_required_feature_columns()
    missing_cols = [col for col in required_features if col not in df.columns]
    if missing_cols:
        raise ValidationError(
            {"file": f"Missing required sensor columns: {', '.join(missing_cols)}"}
        )

    # Validate numeric types and finiteness cleanly across the dataframe
    numeric_cols = ["engine_id", "cycle"] + [
        c for c in ALL_TELEMETRY_VALUE_COLUMNS if c in df.columns
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any() or not np.isfinite(df[col].to_numpy()).all():
            raise ValidationError(
                {"file": f"Column '{col}' contains non-numeric, NaN, or infinite values."}
            )

    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)

    if (df["engine_id"] < 1).any():
        raise ValidationError({"file": "All 'engine_id' values must be positive integers."})
    if (df["cycle"] < 1).any():
        raise ValidationError({"file": "All 'cycle' values must be positive integers (>= 1)."})

    # Ensure optional setting/static sensor columns exist
    for col in ALL_TELEMETRY_VALUE_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0

    return df


def ingest_dataframe_for_engines(
    df: pd.DataFrame,
    user=None,
    dataset_source: str = Engine.SOURCE_CUSTOM,
    replace_existing: bool = True,
) -> Tuple[List[Engine], int]:
    """
    Persists parsed telemetry DataFrame rows into Engine and SensorReading tables
    inside a single atomic transaction and updates each engine's current_cycle.
    """
    required_features = get_required_feature_columns()
    touched_engines: List[Engine] = []
    total_saved = 0

    with transaction.atomic():
        for eng_num, group in df.groupby("engine_id"):
            eng_num_int = int(eng_num)
            engine, created = Engine.objects.get_or_create(
                engine_number=eng_num_int,
                defaults={
                    "name": f"Unit #{eng_num_int}",
                    "dataset_source": dataset_source,
                    "owner": user if (user and user.is_authenticated) else None,
                },
            )
            if not created and dataset_source and engine.dataset_source == Engine.SOURCE_MANUAL:
                engine.dataset_source = dataset_source
                engine.save(update_fields=["dataset_source", "updated_at"])

            # Deduplicate within the uploaded group keeping the latest row per cycle
            group = group.sort_values("cycle").drop_duplicates(subset=["cycle"], keep="last")

            cycles_in_upload = [int(c) for c in group["cycle"].tolist()]
            existing_map = {
                r.cycle: r
                for r in SensorReading.objects.filter(
                    engine=engine, cycle__in=cycles_in_upload
                )
            }

            to_create: List[SensorReading] = []
            to_update: List[SensorReading] = []
            update_fields = list(ALL_TELEMETRY_VALUE_COLUMNS)

            for _, row in group.iterrows():
                cleaned = validate_reading_values(row.to_dict(), required_features)
                cyc = cleaned["cycle"]
                if cyc in existing_map:
                    if not replace_existing:
                        raise ValidationError(
                            {
                                "cycle": (
                                    f"Reading for Engine #{eng_num_int} at cycle {cyc} already exists."
                                )
                            }
                        )
                    obj = existing_map[cyc]
                    for field in ALL_TELEMETRY_VALUE_COLUMNS:
                        setattr(obj, field, cleaned[field])
                    to_update.append(obj)
                else:
                    payload = {
                        field: cleaned[field] for field in ALL_TELEMETRY_VALUE_COLUMNS
                    }
                    to_create.append(
                        SensorReading(engine=engine, cycle=cyc, **payload)
                    )

            if to_create:
                SensorReading.objects.bulk_create(to_create, batch_size=500)
                total_saved += len(to_create)
            if to_update:
                SensorReading.objects.bulk_update(to_update, update_fields, batch_size=500)
                total_saved += len(to_update)

            max_cycle = (
                SensorReading.objects.filter(engine=engine).aggregate(m=Max("cycle"))["m"] or 0
            )
            if max_cycle != engine.current_cycle:
                engine.current_cycle = max_cycle
                engine.save(update_fields=["current_cycle", "updated_at"])

            touched_engines.append(engine)

    return touched_engines, total_saved
