from rest_framework import serializers

from apps.engines.models import Engine
from apps.sensors.serializers import SensorReadingItemInputSerializer
from .models import Prediction


class PredictionSerializer(serializers.ModelSerializer):
    """Serializer for stored RUL predictions."""

    engine_number = serializers.ReadOnlyField(source="engine.engine_number")
    engine_name = serializers.ReadOnlyField(source="engine.name")
    serial_code = serializers.ReadOnlyField(source="engine.serial_code")
    requested_by_username = serializers.ReadOnlyField(source="requested_by.username")

    class Meta:
        model = Prediction
        fields = (
            "id",
            "engine",
            "engine_number",
            "engine_name",
            "serial_code",
            "predicted_rul",
            "actual_rul",
            "error",
            "health_status",
            "recommendation",
            "engine_cycle",
            "model_version",
            "sequence_length",
            "requested_by",
            "requested_by_username",
            "created_at",
        )
        read_only_fields = fields


class PredictSingleInputSerializer(serializers.Serializer):
    """
    Input serializer to generate a real LSTM RUL prediction for an engine.
    Accepts either stored DB readings (via engine_id or engine_number) or
    inline sensor readings (optionally saved to the DB before inference).
    """

    engine_id = serializers.IntegerField(min_value=1, required=False)
    engine_number = serializers.IntegerField(min_value=1, required=False)
    readings = SensorReadingItemInputSerializer(many=True, required=False)
    save_readings = serializers.BooleanField(default=True)

    def validate(self, attrs):
        if not attrs.get("engine_id") and not attrs.get("engine_number"):
            raise serializers.ValidationError(
                "Provide either 'engine_id' or 'engine_number'."
            )
        return attrs


class PredictBatchInputSerializer(serializers.Serializer):
    """Input serializer for batch LSTM inference across multiple engines."""

    engine_ids = serializers.ListField(
        child=serializers.IntegerField(min_value=1),
        required=False,
        allow_empty=True,
    )
    engine_numbers = serializers.ListField(
        child=serializers.IntegerField(min_value=1),
        required=False,
        allow_empty=True,
    )
    dataset_source = serializers.ChoiceField(
        choices=Engine.SOURCE_CHOICES,
        required=False,
    )
