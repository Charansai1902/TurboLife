from rest_framework import permissions


class IsAdminRole(permissions.BasePermission):
    """Allows access only to authenticated users with admin role or staff/superuser flags."""

    def has_permission(self, request, view):
        user = request.user
        if not user or not user.is_authenticated:
            return False
        return bool(
            user.is_superuser
            or user.is_staff
            or getattr(user, "role", None) == "admin"
        )


class IsAdminOrReadOnly(permissions.BasePermission):
    """Allows read access to any authenticated user and write access only to admin role."""

    def has_permission(self, request, view):
        user = request.user
        if not user or not user.is_authenticated:
            return False
        if request.method in permissions.SAFE_METHODS:
            return True
        return bool(
            user.is_superuser
            or user.is_staff
            or getattr(user, "role", None) == "admin"
        )


class IsOwnerOrAdmin(permissions.BasePermission):
    """Object-level permission allowing access to the resource owner or admin users."""

    def has_object_permission(self, request, view, obj):
        user = request.user
        if not user or not user.is_authenticated:
            return False
        if user.is_superuser or user.is_staff or getattr(user, "role", None) == "admin":
            return True
        owner = getattr(obj, "owner", None) or getattr(obj, "created_by", None)
        if owner is None and hasattr(obj, "engine"):
            owner = getattr(obj.engine, "owner", None)
        return owner == user
