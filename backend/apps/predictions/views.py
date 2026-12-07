import django_filters
import pandas as pd
from django.db.models import Max
from django.shortcuts import get_object_or_404
from drf_spectacular.utils import extend_schema
from rest_framework import generics, status
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.engines.models import Engine
from apps.sensors.services import ingest_dataframe_for_engines
from .models import Prediction
from .serializers import (
    PredictBatchInputSerializer,
    PredictionSerializer,
    PredictSingleInputSerializer,
)
from .services import MLInferenceService


class PredictionFilter(django_filters.FilterSet):
    engine_number = django_filters.NumberFilter(field_name="engine__engine_number")
    created_after = django_filters.IsoDateTimeFilter(field_name="created_at", lookup_expr="gte")
    created_before = django_filters.IsoDateTimeFilter(field_name="created_at", lookup_expr="lte")

    class Meta:
        model = Prediction
        fields = ["engine", "engine_number", "health_status", "model_version"]


class PredictRULView(APIView):
    """
    Runs actual Deep LSTM inference for a specified engine (using stored DB telemetry
    or inline sensor readings), persists the prediction, and returns structured JSON.
    """

    permission_classes = [IsAuthenticated]

    @extend_schema(
        tags=["Predictions"],
        summary="Generate LSTM RUL prediction for an engine",
        request=PredictSingleInputSerializer,
        responses={201: PredictionSerializer},
    )
    def post(self, request):
        serializer = PredictSingleInputSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        engine_id = serializer.validated_data.get("engine_id")
        engine_number = serializer.validated_data.get("engine_number")
        inline_readings = serializer.validated_data.get("readings")
        save_readings = serializer.validated_data.get("save_readings", True)

        if engine_id is not None:
            engine = get_object_or_404(Engine, pk=engine_id)
        else:
            engine = Engine.objects.filter(engine_number=engine_number).first()
            if engine is None:
                if not inline_readings:
                    engine = get_object_or_404(Engine, engine_number=engine_number)
                else:
                    engine = Engine.objects.create(
                        engine_number=engine_number,
                        name=f"Unit #{engine_number}",
                        owner=request.user,
                    )

        if inline_readings and save_readings:
            rows = []
            for item in inline_readings:
                row = dict(item)
                row["engine_id"] = engine.engine_number
                rows.append(row)
            df_inline = pd.DataFrame(rows)
            ingest_dataframe_for_engines(
                df=df_inline,
                user=request.user,
                dataset_source=engine.dataset_source,
                replace_existing=True,
            )
            engine.refresh_from_db()

        predictions = MLInferenceService.predict_for_engines(
            engines=[engine],
            user=request.user,
            save_to_db=True,
        )
        return Response(PredictionSerializer(predictions[0]).data, status=status.HTTP_201_CREATED)


class PredictBatchRULView(APIView):
    """
    Runs batch Deep LSTM inference across multiple engines (or all active engines
    with telemetry) and stores each prediction in the database.
    """

    permission_classes = [IsAuthenticated]

    @extend_schema(
        tags=["Predictions"],
        summary="Run batch LSTM RUL predictions across multiple engines",
        request=PredictBatchInputSerializer,
        responses={201: dict},
    )
    def post(self, request):
        serializer = PredictBatchInputSerializer(data=request.data or {})
        serializer.is_valid(raise_exception=True)

        qs = Engine.objects.filter(is_active=True, sensor_readings__isnull=False).distinct()
        eng_ids = serializer.validated_data.get("engine_ids")
        eng_nums = serializer.validated_data.get("engine_numbers")
        ds_source = serializer.validated_data.get("dataset_source")

        if eng_ids:
            qs = qs.filter(pk__in=eng_ids)
        if eng_nums:
            qs = qs.filter(engine_number__in=eng_nums)
        if ds_source:
            qs = qs.filter(dataset_source=ds_source)

        engines = list(qs.order_by("engine_number"))
        predictions = MLInferenceService.predict_for_engines(
            engines=engines,
            user=request.user,
            save_to_db=True,
        )
        return Response(
            {
                "message": f"Generated {len(predictions)} LSTM RUL predictions.",
                "count": len(predictions),
                "results": PredictionSerializer(predictions, many=True).data,
            },
            status=status.HTTP_201_CREATED,
        )


@extend_schema(tags=["Predictions"], summary="Retrieve prediction history")
class PredictionHistoryListView(generics.ListAPIView):
    """Paginated and filterable prediction history."""

    queryset = Prediction.objects.select_related("engine", "requested_by").order_by("-created_at", "-id")
    serializer_class = PredictionSerializer
    permission_classes = [IsAuthenticated]
    filterset_class = PredictionFilter
    ordering_fields = ["created_at", "predicted_rul", "engine_cycle", "engine__engine_number"]


@extend_schema(tags=["Predictions"], summary="Retrieve latest prediction per active engine")
class LatestPredictionsListView(generics.ListAPIView):
    """Returns the most recent RUL prediction for each active engine."""

    serializer_class = PredictionSerializer
    permission_classes = [IsAuthenticated]
    filterset_class = PredictionFilter

    def get_queryset(self):
        latest_ids = (
            Prediction.objects.filter(engine__is_active=True)
            .values("engine_id")
            .annotate(latest_id=Max("id"))
            .values_list("latest_id", flat=True)
        )
        qs = (
            Prediction.objects.filter(id__in=list(latest_ids))
            .select_related("engine", "requested_by")
            .order_by("predicted_rul", "engine__engine_number")
        )
        ds_source = self.request.query_params.get("dataset_source")
        if ds_source:
            qs = qs.filter(engine__dataset_source=ds_source)
        return qs


@extend_schema(tags=["Predictions"], summary="Retrieve individual prediction details")
class PredictionDetailView(generics.RetrieveAPIView):
    """Retrieve a single RUL prediction record by ID."""

    queryset = Prediction.objects.select_related("engine", "requested_by")
    serializer_class = PredictionSerializer
    permission_classes = [IsAuthenticated]


class ModelInfoView(APIView):
    """Returns trained LSTM metadata, exact feature columns, metrics, and risk rules."""

    permission_classes = [IsAuthenticated]

    @extend_schema(tags=["Predictions"], summary="Get trained LSTM model metadata and thresholds")
    def get(self, request):
        return Response(MLInferenceService.get_model_info())
