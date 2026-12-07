import django_filters
from django.db import transaction
from django.db.models import Max
from django.shortcuts import get_object_or_404
from drf_spectacular.utils import extend_schema
import pandas as pd
from rest_framework import generics, status
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

import config as ml_config
from apps.engines.models import Engine
from .models import SensorReading
from .serializers import (
    BulkSensorUploadSerializer,
    SensorReadingSerializer,
    TelemetryFileUploadSerializer,
)
from .services import (
    get_required_feature_columns,
    ingest_dataframe_for_engines,
    parse_telemetry_bytes,
)


class SensorReadingFilter(django_filters.FilterSet):
    engine_number = django_filters.NumberFilter(field_name="engine__engine_number")
    cycle_min = django_filters.NumberFilter(field_name="cycle", lookup_expr="gte")
    cycle_max = django_filters.NumberFilter(field_name="cycle", lookup_expr="lte")

    class Meta:
        model = SensorReading
        fields = ["engine", "engine_number", "cycle", "cycle_min", "cycle_max"]


@extend_schema(tags=["Sensors"], summary="List and filter sensor readings")
class SensorReadingListView(generics.ListAPIView):
    """Paginated, filterable list of engine telemetry readings."""

    queryset = SensorReading.objects.select_related("engine").order_by("engine__engine_number", "cycle")
    serializer_class = SensorReadingSerializer
    permission_classes = [IsAuthenticated]
    filterset_class = SensorReadingFilter
    ordering_fields = ["cycle", "created_at", "engine__engine_number"]


class SensorUploadView(APIView):
    """
    Unified sensor upload endpoint:
    - Multipart file upload (.txt space-delimited C-MAPSS or .csv)
    - Single JSON sensor reading payload
    """

    permission_classes = [IsAuthenticated]
    parser_classes = [MultiPartParser, FormParser, JSONParser]

    @extend_schema(
        tags=["Sensors"],
        summary="Upload sensor reading (JSON) or telemetry file (.txt/.csv)",
        request=TelemetryFileUploadSerializer,
        responses={201: dict},
    )
    def post(self, request):
        if "file" in request.FILES:
            serializer = TelemetryFileUploadSerializer(data=request.data)
            serializer.is_valid(raise_exception=True)
            uploaded_file = serializer.validated_data["file"]
            df = parse_telemetry_bytes(
                uploaded_file.read(),
                default_engine_number=serializer.validated_data.get("engine_number"),
            )
            engines, total_saved = ingest_dataframe_for_engines(
                df=df,
                user=request.user,
                dataset_source=serializer.validated_data["dataset_source"],
                replace_existing=serializer.validated_data["replace_existing"],
            )
            return Response(
                {
                    "message": f"Uploaded {total_saved} sensor cycle rows across {len(engines)} engine(s).",
                    "engines_count": len(engines),
                    "engine_ids": [e.id for e in engines],
                    "engine_numbers": [e.engine_number for e in engines],
                    "rows_saved": total_saved,
                },
                status=status.HTTP_201_CREATED,
            )

        # Single JSON sensor reading upload
        serializer = SensorReadingSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        with transaction.atomic():
            reading = serializer.save()
            engine = reading.engine
            max_cyc = SensorReading.objects.filter(engine=engine).aggregate(m=Max("cycle"))["m"] or 0
            if max_cyc != engine.current_cycle:
                engine.current_cycle = max_cyc
                engine.save(update_fields=["current_cycle", "updated_at"])

        return Response(SensorReadingSerializer(reading).data, status=status.HTTP_201_CREATED)


class BulkSensorUploadView(APIView):
    """Bulk JSON sensor readings upload for an engine with atomic upsert and cycle tracking."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        tags=["Sensors"],
        summary="Bulk upload sensor readings for an engine",
        request=BulkSensorUploadSerializer,
        responses={201: dict},
    )
    def post(self, request):
        serializer = BulkSensorUploadSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        engine = serializer.validated_data.get("engine")
        engine_number = (
            engine.engine_number if engine else serializer.validated_data["engine_number"]
        )
        rows = []
        for item in serializer.validated_data["readings"]:
            row = dict(item)
            row["engine_id"] = engine_number
            rows.append(row)

        df = pd.DataFrame(rows)
        engines, total_saved = ingest_dataframe_for_engines(
            df=df,
            user=request.user,
            dataset_source=engine.dataset_source if engine else Engine.SOURCE_MANUAL,
            replace_existing=serializer.validated_data["replace_existing"],
        )
        target_engine = engines[0]
        return Response(
            {
                "message": f"Bulk saved {total_saved} sensor cycle readings for Unit #{target_engine.engine_number}.",
                "engine_id": target_engine.id,
                "engine_number": target_engine.engine_number,
                "current_cycle": target_engine.current_cycle,
                "rows_saved": total_saved,
            },
            status=status.HTTP_201_CREATED,
        )


@extend_schema(tags=["Sensors"], summary="Retrieve sensor readings for a specific engine")
class EngineSensorListView(generics.ListAPIView):
    """
    Retrieves ordered sensor telemetry for an engine (lookup by Engine PK or ?by_number=true).
    Supports ?cycle_min=, ?cycle_max=, and pagination.
    """

    serializer_class = SensorReadingSerializer
    permission_classes = [IsAuthenticated]
    filterset_class = SensorReadingFilter

    def get_queryset(self):
        engine_param = self.kwargs["engine_id"]
        by_number = self.request.query_params.get("by_number", "").lower() in {"1", "true", "yes"}
        if by_number:
            engine = get_object_or_404(Engine, engine_number=engine_param)
        else:
            engine = Engine.objects.filter(pk=engine_param).first()
            if engine is None:
                engine = get_object_or_404(Engine, engine_number=engine_param)
        return SensorReading.objects.filter(engine=engine).select_related("engine").order_by("cycle")


class SensorMetadataView(APIView):
    """Returns NASA C-MAPSS sensor engineering labels, units, and model feature order."""

    permission_classes = [IsAuthenticated]

    @extend_schema(tags=["Sensors"], summary="Get C-MAPSS sensor metadata & active feature order")
    def get(self, request):
        return Response(
            {
                "feature_columns": get_required_feature_columns(),
                "all_columns": ml_config.ALL_COLUMNS,
                "sensor_metadata": ml_config.SENSOR_METADATA,
            }
        )
