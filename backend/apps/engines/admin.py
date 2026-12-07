from django.contrib import admin

from .models import Engine


@admin.register(Engine)
class EngineAdmin(admin.ModelAdmin):
    list_display = (
        "engine_number",
        "serial_code",
        "name",
        "model_variant",
        "status",
        "is_active",
        "current_cycle",
        "dataset_source",
        "owner",
    )
    list_filter = ("status", "is_active", "dataset_source", "model_variant")
    search_fields = ("engine_number", "name", "serial_code")
    ordering = ("engine_number",)
