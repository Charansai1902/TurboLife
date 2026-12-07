from django.contrib import admin

from .models import Prediction


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "engine",
        "engine_cycle",
        "predicted_rul",
        "actual_rul",
        "error",
        "health_status",
        "model_version",
        "created_at",
    )
    list_filter = ("health_status", "model_version")
    search_fields = ("engine__engine_number", "engine__serial_code")
    ordering = ("-created_at", "-id")
