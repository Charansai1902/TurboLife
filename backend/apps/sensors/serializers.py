from rest_framework import serializers

from apps.engines.models import Engine
from .models import SensorReading
from .services import get_required_feature_columns, validate_reading_values


class SensorReadingSerializer(serializers.ModelSerializer):
    """Serializer for retrieving and creating validated per-cycle sensor readings."""

    engine_number = serializers.ReadOnlyField(source="engine.engine_number")

    class Meta:
        model = SensorReading
        fields = (
            "id",
            "engine",
            "engine_number",
            "cycle",
            "setting_1",
            "setting_2",
            "setting_3",
            "sensor_1",
            "sensor_2",
            "sensor_3",
            "sensor_4",
            "sensor_5",
            "sensor_6",
            "sensor_7",
            "sensor_8",
            "sensor_9",
            "sensor_10",
            "sensor_11",
            "sensor_12",
            "sensor_13",
            "sensor_14",
            "sensor_15",
            "sensor_16",
            "sensor_17",
            "sensor_18",
            "sensor_19",
            "sensor_20",
            "sensor_21",
            "created_at",
        )
        read_only_fields = ("id", "engine_number", "created_at")
        extra_kwargs = {
            "setting_1": {"required": False, "default": 0.0},
            "setting_2": {"required": False, "default": 0.0},
            "setting_3": {"required": False, "default": 0.0},
            "sensor_1": {"required": False, "default": 0.0},
            "sensor_5": {"required": False, "default": 0.0},
            "sensor_6": {"required": False, "default": 0.0},
            "sensor_10": {"required": False, "default": 0.0},
            "sensor_16": {"required": False, "default": 0.0},
            "sensor_18": {"required": False, "default": 0.0},
            "sensor_19": {"required": False, "default": 0.0},
        }

    def validate(self, attrs):
        validate_reading_values(attrs, get_required_feature_columns())
        return attrs


class SensorReadingItemInputSerializer(serializers.Serializer):
    """Single cycle sensor payload inside a bulk JSON upload request."""

    cycle = serializers.IntegerField(min_value=1)
    setting_1 = serializers.FloatField(required=False, default=0.0)
    setting_2 = serializers.FloatField(required=False, default=0.0)
    setting_3 = serializers.FloatField(required=False, default=0.0)
    sensor_1 = serializers.FloatField(required=False, default=0.0)
    sensor_2 = serializers.FloatField()
    sensor_3 = serializers.FloatField()
    sensor_4 = serializers.FloatField()
    sensor_5 = serializers.FloatField(required=False, default=0.0)
    sensor_6 = serializers.FloatField(required=False, default=0.0)
    sensor_7 = serializers.FloatField()
    sensor_8 = serializers.FloatField()
    sensor_9 = serializers.FloatField()
    sensor_10 = serializers.FloatField(required=False, default=0.0)
    sensor_11 = serializers.FloatField()
    sensor_12 = serializers.FloatField()
    sensor_13 = serializers.FloatField()
    sensor_14 = serializers.FloatField()
    sensor_15 = serializers.FloatField()
    sensor_16 = serializers.FloatField(required=False, default=0.0)
    sensor_17 = serializers.FloatField()
    sensor_18 = serializers.FloatField(required=False, default=0.0)
    sensor_19 = serializers.FloatField(required=False, default=0.0)
    sensor_20 = serializers.FloatField()
    sensor_21 = serializers.FloatField()

    def validate(self, attrs):
        return validate_reading_values(attrs, get_required_feature_columns())


class BulkSensorUploadSerializer(serializers.Serializer):
    """Validates bulk JSON upload of sensor cycles for a single engine."""

    engine = serializers.PrimaryKeyRelatedField(
        queryset=Engine.objects.all(), required=False
    )
    engine_number = serializers.IntegerField(min_value=1, required=False)
    replace_existing = serializers.BooleanField(default=True)
    readings = SensorReadingItemInputSerializer(many=True, allow_empty=False)

    def validate(self, attrs):
        if not attrs.get("engine") and not attrs.get("engine_number"):
            raise serializers.ValidationError(
                "Provide either 'engine' (ID) or 'engine_number'."
            )
        return attrs


class TelemetryFileUploadSerializer(serializers.Serializer):
    """Multipart .txt/.csv C-MAPSS telemetry file upload serializer."""

    file = serializers.FileField(required=True)
    engine_number = serializers.IntegerField(min_value=1, required=False)
    dataset_source = serializers.ChoiceField(
        choices=Engine.SOURCE_CHOICES,
        default=Engine.SOURCE_CUSTOM,
    )
    replace_existing = serializers.BooleanField(default=True)
