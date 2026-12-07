import logging
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from django.conf import settings
from django.db import transaction
from rest_framework.exceptions import ValidationError

import config as ml_config
import model as model_module
import predict as predict_module
import preprocess
from apps.engines.models import Engine
from apps.sensors.models import SensorReading
from apps.sensors.services import ALL_TELEMETRY_VALUE_COLUMNS
from .models import Prediction

logger = logging.getLogger("turbolife.ml")


class MLInferenceService:
    """
    Thread-safe singleton service wrapping the existing TurboLife Deep LSTM model,
    MinMaxScaler, preprocessing pipeline, and risk classification logic.
    Reuses root config.py, preprocess.py, model.py, and predict.py without
    changing feature order, sequence shape (30x14), RUL cap (125), or risk thresholds.
    """

    _lock = threading.Lock()
    _model: Optional[Any] = None
    _scaler: Optional[Any] = None
    _metadata: Optional[Dict[str, Any]] = None

    @classmethod
    def get_artifacts(cls) -> Tuple[Any, Any, Dict[str, Any]]:
        if cls._model is not None and cls._scaler is not None and cls._metadata is not None:
            return cls._model, cls._scaler, cls._metadata

        with cls._lock:
            if cls._model is None:
                logger.info("Loading TurboLife LSTM model from %s", settings.TURBOLIFE_MODEL_FILE)
                cls._model = model_module.load_trained_model(settings.TURBOLIFE_MODEL_FILE)
            if cls._scaler is None:
                logger.info("Loading MinMaxScaler from %s", settings.TURBOLIFE_SCALER_FILE)
                cls._scaler = preprocess.load_scaler(settings.TURBOLIFE_SCALER_FILE)
            if cls._metadata is None:
                logger.info("Loading model metadata from %s", settings.TURBOLIFE_METADATA_FILE)
                cls._metadata = model_module.load_model_metadata(settings.TURBOLIFE_METADATA_FILE)

        return cls._model, cls._scaler, cls._metadata

    @classmethod
    def get_model_info(cls) -> Dict[str, Any]:
        """Returns model metadata, feature order, thresholds, and architecture details."""
        metadata = model_module.load_model_metadata(settings.TURBOLIFE_METADATA_FILE)
        return {
            "model_version": settings.TURBOLIFE_MODEL_VERSION,
            "model_loaded": cls._model is not None,
            "rul_cap": metadata.get("rul_cap", ml_config.RUL_CAP),
            "sequence_length": metadata.get("sequence_length", ml_config.SEQUENCE_LENGTH),
            "feature_columns": metadata.get("feature_columns", []),
            "input_shape": metadata.get("input_shape", [ml_config.SEQUENCE_LENGTH, 14]),
            "model_type": metadata.get("model_type", "2-Layer Deep LSTM Regressor"),
            "hyperparameters": metadata.get("hyperparameters", {}),
            "metrics": metadata.get("metrics", {}),
            "risk_thresholds": {
                "healthy_gt": ml_config.HEALTHY_THRESHOLD,
                "monitor_min": ml_config.MONITOR_THRESHOLD + 1,
                "monitor_max": ml_config.HEALTHY_THRESHOLD,
                "high_risk_lte": ml_config.MONITOR_THRESHOLD,
            },
            "recommendations": ml_config.RECOMMENDATIONS,
            "created_at": metadata.get("created_at"),
        }

    @classmethod
    def _readings_queryset_to_dataframe(cls, engines: Iterable[Engine]) -> pd.DataFrame:
        engine_ids = [e.id for e in engines]
        columns = ["engine__engine_number", "cycle"] + list(ALL_TELEMETRY_VALUE_COLUMNS)
        rows = list(
            SensorReading.objects.filter(engine_id__in=engine_ids)
            .order_by("engine__engine_number", "cycle")
            .values(*columns)
        )
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows).rename(columns={"engine__engine_number": "engine_id"})
        return df

    @classmethod
    def predict_for_engines(
        cls,
        engines: List[Engine],
        user=None,
        save_to_db: bool = True,
    ) -> List[Prediction]:
        """
        Executes real LSTM batch/single inference over persisted SensorReading rows
        for the given engines using the exact existing preprocessing & predict pipeline.
        """
        if not engines:
            raise ValidationError({"engines": "At least one engine is required for prediction."})

        df = cls._readings_queryset_to_dataframe(engines)
        if df.empty:
            raise ValidationError(
                {"readings": "No sensor readings found for the selected engine(s)."}
            )

        trained_model, scaler, metadata = cls.get_artifacts()
        feature_cols = metadata["feature_columns"]
        sequence_length = int(metadata.get("sequence_length", ml_config.SEQUENCE_LENGTH))

        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise ValidationError(
                {"readings": f"Missing required model sensor channels: {', '.join(missing)}"}
            )

        # Preserve exact preprocessing behavior: scale using fitted MinMaxScaler and extract 30x14 sequences
        scaled_df = preprocess.scale_features(df, scaler, feature_cols)
        X_test, engine_numbers, current_cycles = preprocess.extract_test_sequences(
            scaled_df,
            sequence_length=sequence_length,
            feature_cols=feature_cols,
        )

        # Execute real LSTM forward pass (zero dummy/random predictions)
        raw_predictions = trained_model.predict(X_test, verbose=0).flatten()
        predicted_ruls = np.clip(raw_predictions, a_min=0, a_max=None)

        engine_by_number = {e.engine_number: e for e in engines}
        req_user = user if (user and getattr(user, "is_authenticated", False)) else None

        predictions_to_create: List[Prediction] = []
        for idx, eng_num in enumerate(engine_numbers):
            engine_obj = engine_by_number[int(eng_num)]
            pred_rul = float(np.round(predicted_ruls[idx], 1))
            health_status, recommendation = predict_module.classify_risk(pred_rul)

            actual_rul = engine_obj.ground_truth_rul
            error = (
                round(pred_rul - float(actual_rul), 1)
                if actual_rul is not None
                else None
            )

            predictions_to_create.append(
                Prediction(
                    engine=engine_obj,
                    predicted_rul=pred_rul,
                    actual_rul=actual_rul,
                    error=error,
                    health_status=health_status,
                    recommendation=recommendation,
                    engine_cycle=int(current_cycles[idx]),
                    model_version=settings.TURBOLIFE_MODEL_VERSION,
                    sequence_length=sequence_length,
                    requested_by=req_user,
                )
            )

        if save_to_db:
            with transaction.atomic():
                created = Prediction.objects.bulk_create(predictions_to_create, batch_size=250)
            return created

        return predictions_to_create
