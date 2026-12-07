from django.contrib.auth.models import AbstractUser
from django.db import models


class User(AbstractUser):
    """
    Custom TurboLife user model supporting standard engineering users and admin roles.
    """

    ROLE_USER = "user"
    ROLE_ADMIN = "admin"
    ROLE_CHOICES = (
        (ROLE_USER, "Standard User"),
        (ROLE_ADMIN, "Administrator"),
    )

    email = models.EmailField(unique=True)
    role = models.CharField(max_length=20, choices=ROLE_CHOICES, default=ROLE_USER)
    organization = models.CharField(max_length=120, blank=True, default="")
    job_title = models.CharField(max_length=120, blank=True, default="")
    updated_at = models.DateTimeField(auto_now=True)

    @property
    def is_admin_role(self) -> bool:
        return bool(self.is_superuser or self.is_staff or self.role == self.ROLE_ADMIN)

    def __str__(self) -> str:
        return f"{self.username} ({self.role})"
