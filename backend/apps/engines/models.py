from django.conf import settings
from django.db import models

from apps.common.models import TimestampedModel


class Engine(TimestampedModel):
    """
    Represents a monitored turbofan aircraft engine unit.
    """

    STATUS_ACTIVE = "active"
    STATUS_MAINTENANCE = "maintenance"
    STATUS_DEACTIVATED = "deactivated"
    STATUS_CHOICES = (
        (STATUS_ACTIVE, "Active"),
        (STATUS_MAINTENANCE, "In Maintenance"),
        (STATUS_DEACTIVATED, "Deactivated"),
    )

    SOURCE_CMAPSS = "nasa_cmapss_fd001"
    SOURCE_CUSTOM = "custom_upload"
    SOURCE_DEMO = "demo"
    SOURCE_MANUAL = "manual"
    SOURCE_CHOICES = (
        (SOURCE_CMAPSS, "NASA C-MAPSS FD001"),
        (SOURCE_CUSTOM, "Custom Upload"),
        (SOURCE_DEMO, "Demo Generator"),
        (SOURCE_MANUAL, "Manual Entry"),
    )

    engine_number = models.PositiveIntegerField(unique=True, db_index=True)
    name = models.CharField(max_length=120, blank=True, default="")
    serial_code = models.CharField(max_length=64, unique=True, blank=True)
    model_variant = models.CharField(max_length=80, default="NASA C-MAPSS FD001")
    status = models.CharField(
        max_length=20, choices=STATUS_CHOICES, default=STATUS_ACTIVE, db_index=True
    )
    is_active = models.BooleanField(default=True, db_index=True)
    current_cycle = models.PositiveIntegerField(default=0)
    ground_truth_rul = models.FloatField(null=True, blank=True)
    dataset_source = models.CharField(
        max_length=32, choices=SOURCE_CHOICES, default=SOURCE_MANUAL, db_index=True
    )
    notes = models.TextField(blank=True, default="")
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="engines",
    )

    class Meta:
        ordering = ["engine_number"]

    def save(self, *args, **kwargs):
        if not self.name:
            self.name = f"Unit #{self.engine_number}"
        if not self.serial_code:
            self.serial_code = f"TL-ENG-{self.engine_number:04d}"
        if not self.is_active and self.status != self.STATUS_DEACTIVATED:
            self.status = self.STATUS_DEACTIVATED
        elif self.status == self.STATUS_DEACTIVATED and self.is_active:
            self.is_active = False
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"Unit #{self.engine_number} ({self.serial_code})"
