import os
from django.core.management.base import BaseCommand
from django.db import transaction

import config as ml_config
import preprocess
from apps.engines.models import Engine
from apps.predictions.models import Prediction
from apps.predictions.services import MLInferenceService
from apps.sensors.services import ingest_dataframe_for_engines


class Command(BaseCommand):
    help = (
        "Seeds the database with the NASA C-MAPSS FD001 test fleet, ground truth RULs, "
        "sensor telemetry cycles, and initial Deep LSTM RUL predictions."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--force",
            action="store_true",
            help="Re-run ingestion and regenerate initial predictions even if already seeded.",
        )

    def handle(self, *args, **options):
        force = options["force"]
        existing_cmapss = Engine.objects.filter(dataset_source=Engine.SOURCE_CMAPSS).count()
        if existing_cmapss >= 100 and not force:
            self.stdout.write(
                self.style.SUCCESS(
                    f"Database already contains {existing_cmapss} C-MAPSS FD001 engines. "
                    "Skipping (use --force to refresh)."
                )
            )
            return

        preprocess.ensure_dataset_available()
        test_df = preprocess.load_cmapss_file(ml_config.TEST_DATA_FILE)
        truth_series = (
            preprocess.load_rul_ground_truth(ml_config.RUL_DATA_FILE)
            if os.path.exists(ml_config.RUL_DATA_FILE)
            else None
        )

        self.stdout.write("Ingesting C-MAPSS FD001 sensor cycles into database...")
        engines, saved_rows = ingest_dataframe_for_engines(
            df=test_df,
            user=None,
            dataset_source=Engine.SOURCE_CMAPSS,
            replace_existing=True,
        )

        if truth_series is not None:
            with transaction.atomic():
                for idx, engine in enumerate(sorted(engines, key=lambda e: e.engine_number)):
                    if idx < len(truth_series):
                        engine.ground_truth_rul = float(truth_series.iloc[idx])
                        engine.model_variant = "NASA C-MAPSS FD001"
                        engine.save(
                            update_fields=["ground_truth_rul", "model_variant", "updated_at"]
                        )

        engines_needing_preds = (
            engines
            if force
            else [e for e in engines if not Prediction.objects.filter(engine=e).exists()]
        )

        if engines_needing_preds:
            self.stdout.write(
                f"Running Deep LSTM inference for {len(engines_needing_preds)} engines..."
            )
            preds = MLInferenceService.predict_for_engines(
                engines=engines_needing_preds,
                user=None,
                save_to_db=True,
            )
            self.stdout.write(
                self.style.SUCCESS(
                    f"Seeded {len(engines)} engines, {saved_rows} sensor rows, and {len(preds)} LSTM predictions."
                )
            )
        else:
            self.stdout.write(
                self.style.SUCCESS(
                    f"Seeded {len(engines)} engines and {saved_rows} sensor rows."
                )
            )
