from django.core.validators import MinValueValidator
from django.db import models

from apps.common.models import TimestampedModel
from apps.engines.models import Engine


class SensorReading(TimestampedModel):
    """
    Stores per-cycle operating settings and 21 turbofan thermodynamic sensors
    aligned with the NASA C-MAPSS schema in root config.py.
    """

    engine = models.ForeignKey(
        Engine,
        on_delete=models.CASCADE,
        related_name="sensor_readings",
    )
    cycle = models.PositiveIntegerField(
        validators=[MinValueValidator(1)],
        db_index=True,
    )

    # Operational settings
    setting_1 = models.FloatField(default=0.0)
    setting_2 = models.FloatField(default=0.0)
    setting_3 = models.FloatField(default=0.0)

    # 21 C-MAPSS sensor channels
    sensor_1 = models.FloatField(default=0.0)
    sensor_2 = models.FloatField()
    sensor_3 = models.FloatField()
    sensor_4 = models.FloatField()
    sensor_5 = models.FloatField(default=0.0)
    sensor_6 = models.FloatField(default=0.0)
    sensor_7 = models.FloatField()
    sensor_8 = models.FloatField()
    sensor_9 = models.FloatField()
    sensor_10 = models.FloatField(default=0.0)
    sensor_11 = models.FloatField()
    sensor_12 = models.FloatField()
    sensor_13 = models.FloatField()
    sensor_14 = models.FloatField()
    sensor_15 = models.FloatField()
    sensor_16 = models.FloatField(default=0.0)
    sensor_17 = models.FloatField()
    sensor_18 = models.FloatField(default=0.0)
    sensor_19 = models.FloatField(default=0.0)
    sensor_20 = models.FloatField()
    sensor_21 = models.FloatField()

    class Meta:
        ordering = ["engine", "cycle"]
        constraints = [
            models.UniqueConstraint(
                fields=["engine", "cycle"],
                name="unique_engine_cycle_reading",
            )
        ]
        indexes = [
            models.Index(fields=["engine", "cycle"]),
        ]

    def __str__(self) -> str:
        return f"Engine {self.engine.engine_number} @ Cycle {self.cycle}"
