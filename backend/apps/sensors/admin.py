from django.contrib import admin

from .models import SensorReading


@admin.register(SensorReading)
class SensorReadingAdmin(admin.ModelAdmin):
    list_display = (
        "engine",
        "cycle",
        "sensor_2",
        "sensor_3",
        "sensor_4",
        "sensor_7",
        "sensor_11",
        "created_at",
    )
    list_filter = ("engine",)
    search_fields = ("engine__engine_number", "engine__serial_code")
    ordering = ("engine", "cycle")
