from django.contrib import admin
from django.contrib.auth.admin import UserAdmin

from .models import User


@admin.register(User)
class CustomUserAdmin(UserAdmin):
    list_display = ("username", "email", "role", "organization", "is_active", "is_staff")
    list_filter = ("role", "is_active", "is_staff")
    fieldsets = UserAdmin.fieldsets + (
        ("TurboLife Profile", {"fields": ("role", "organization", "job_title")}),
    )
    add_fieldsets = UserAdmin.add_fieldsets + (
        ("TurboLife Profile", {"fields": ("email", "role", "organization", "job_title")}),
    )
