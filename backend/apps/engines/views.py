from django.db.models import Count
from django.shortcuts import get_object_or_404
from drf_spectacular.utils import extend_schema, extend_schema_view
from rest_framework import status, viewsets
from rest_framework.decorators import action
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from apps.common.permissions import IsOwnerOrAdmin
from .models import Engine
from .serializers import EngineCreateUpdateSerializer, EngineSerializer


@extend_schema_view(
    list=extend_schema(tags=["Engines"], summary="List engines"),
    create=extend_schema(tags=["Engines"], summary="Register a new engine"),
    retrieve=extend_schema(tags=["Engines"], summary="Retrieve engine details"),
    update=extend_schema(tags=["Engines"], summary="Update engine details"),
    partial_update=extend_schema(tags=["Engines"], summary="Partially update engine details"),
    destroy=extend_schema(tags=["Engines"], summary="Deactivate or delete an engine"),
)
class EngineViewSet(viewsets.ModelViewSet):
    """
    Manage turbofan aircraft engines: create, list, inspect, update,
    activate/deactivate, and inspect engine-wise prediction history.
    """

    queryset = (
        Engine.objects.select_related("owner")
        .annotate(reading_count=Count("sensor_readings"))
        .order_by("engine_number")
    )
    filterset_fields = ["status", "is_active", "model_variant", "dataset_source", "engine_number"]
    search_fields = ["name", "serial_code", "notes"]
    ordering_fields = ["engine_number", "current_cycle", "created_at", "status"]

    def get_serializer_class(self):
        if self.action in {"create", "update", "partial_update"}:
            return EngineCreateUpdateSerializer
        return EngineSerializer

    def get_permissions(self):
        if self.action in {"update", "partial_update", "destroy", "deactivate", "activate"}:
            return [IsAuthenticated(), IsOwnerOrAdmin()]
        return [IsAuthenticated()]

    def perform_create(self, serializer):
        serializer.save(owner=self.request.user)

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        self.perform_create(serializer)
        engine = self.get_queryset().get(pk=serializer.instance.pk)
        return Response(EngineSerializer(engine).data, status=status.HTTP_201_CREATED)

    def update(self, request, *args, **kwargs):
        partial = kwargs.pop("partial", False)
        instance = self.get_object()
        serializer = self.get_serializer(instance, data=request.data, partial=partial)
        serializer.is_valid(raise_exception=True)
        self.perform_update(serializer)
        engine = self.get_queryset().get(pk=instance.pk)
        return Response(EngineSerializer(engine).data)

    def destroy(self, request, *args, **kwargs):
        instance = self.get_object()
        hard_delete = request.query_params.get("hard", "").lower() in {"1", "true", "yes"}
        if hard_delete:
            if not getattr(request.user, "is_admin_role", False):
                return Response(
                    {"detail": "Only administrators may permanently delete an engine."},
                    status=status.HTTP_403_FORBIDDEN,
                )
            instance.delete()
            return Response(status=status.HTTP_204_NO_CONTENT)

        instance.is_active = False
        instance.status = Engine.STATUS_DEACTIVATED
        instance.save(update_fields=["is_active", "status", "updated_at"])
        return Response(
            {"message": f"Engine Unit #{instance.engine_number} deactivated.", "id": instance.id},
            status=status.HTTP_200_OK,
        )

    @extend_schema(tags=["Engines"], summary="Deactivate an engine")
    @action(detail=True, methods=["post"])
    def deactivate(self, request, pk=None):
        engine = self.get_object()
        engine.is_active = False
        engine.status = Engine.STATUS_DEACTIVATED
        engine.save(update_fields=["is_active", "status", "updated_at"])
        return Response(EngineSerializer(self.get_queryset().get(pk=engine.pk)).data)

    @extend_schema(tags=["Engines"], summary="Activate an engine")
    @action(detail=True, methods=["post"])
    def activate(self, request, pk=None):
        engine = self.get_object()
        engine.is_active = True
        if engine.status == Engine.STATUS_DEACTIVATED:
            engine.status = Engine.STATUS_ACTIVE
        engine.save(update_fields=["is_active", "status", "updated_at"])
        return Response(EngineSerializer(self.get_queryset().get(pk=engine.pk)).data)

    @extend_schema(tags=["Engines"], summary="Get engine by engine_number")
    @action(detail=False, methods=["get"], url_path=r"by-number/(?P<engine_number>[0-9]+)")
    def by_number(self, request, engine_number=None):
        engine = get_object_or_404(self.get_queryset(), engine_number=int(engine_number))
        return Response(EngineSerializer(engine).data)

    @extend_schema(tags=["Engines"], summary="Get prediction history for an engine")
    @action(detail=True, methods=["get"])
    def predictions(self, request, pk=None):
        engine = self.get_object()
        if not hasattr(engine, "predictions"):
            return Response({"results": [], "count": 0})
        from apps.predictions.serializers import PredictionSerializer

        qs = engine.predictions.order_by("-created_at", "-id")
        page = self.paginate_queryset(qs)
        if page is not None:
            serializer = PredictionSerializer(page, many=True)
            return self.get_paginated_response(serializer.data)
        serializer = PredictionSerializer(qs, many=True)
        return Response(serializer.data)
