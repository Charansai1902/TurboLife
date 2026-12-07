from rest_framework import serializers

from .models import Engine


class EngineSerializer(serializers.ModelSerializer):
    """Serializer for turbofan Engine CRUD and status representation."""

    owner_username = serializers.ReadOnlyField(source="owner.username")
    sensor_reading_count = serializers.SerializerMethodField()
    latest_prediction = serializers.SerializerMethodField()

    class Meta:
        model = Engine
        fields = (
            "id",
            "engine_number",
            "name",
            "serial_code",
            "model_variant",
            "status",
            "is_active",
            "current_cycle",
            "ground_truth_rul",
            "dataset_source",
            "notes",
            "owner",
            "owner_username",
            "sensor_reading_count",
            "latest_prediction",
            "created_at",
            "updated_at",
        )
        read_only_fields = ("id", "owner", "owner_username", "created_at", "updated_at")

    def get_sensor_reading_count(self, obj) -> int:
        annotated = getattr(obj, "reading_count", None)
        if annotated is not None:
            return int(annotated)
        return obj.sensor_readings.count()

    def get_latest_prediction(self, obj):
        if not hasattr(obj, "predictions"):
            return None
        latest = obj.predictions.order_by("-created_at", "-id").first()
        if not latest:
            return None
        return {
            "id": latest.id,
            "predicted_rul": latest.predicted_rul,
            "actual_rul": latest.actual_rul,
            "error": latest.error,
            "health_status": latest.health_status,
            "recommendation": latest.recommendation,
            "engine_cycle": latest.engine_cycle,
            "model_version": latest.model_version,
            "created_at": latest.created_at.isoformat(),
        }


class EngineCreateUpdateSerializer(serializers.ModelSerializer):
    """Input serializer for creating or updating engine metadata and operational status."""

    class Meta:
        model = Engine
        fields = (
            "id",
            "engine_number",
            "name",
            "serial_code",
            "model_variant",
            "status",
            "is_active",
            "current_cycle",
            "ground_truth_rul",
            "dataset_source",
            "notes",
        )
        read_only_fields = ("id",)
        extra_kwargs = {
            "serial_code": {"required": False},
            "name": {"required": False},
        }
