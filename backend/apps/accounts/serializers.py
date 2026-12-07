from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import validate_password
from rest_framework import serializers
from rest_framework_simplejwt.serializers import TokenObtainPairSerializer

User = get_user_model()


class UserSerializer(serializers.ModelSerializer):
    """Serializer for reading and updating the authenticated user's profile."""

    class Meta:
        model = User
        fields = (
            "id",
            "username",
            "email",
            "first_name",
            "last_name",
            "role",
            "organization",
            "job_title",
            "is_active",
            "date_joined",
            "last_login",
        )
        read_only_fields = ("id", "username", "role", "is_active", "date_joined", "last_login")


class AdminUserManageSerializer(serializers.ModelSerializer):
    """Admin-only serializer allowing role and active status updates."""

    class Meta:
        model = User
        fields = (
            "id",
            "username",
            "email",
            "first_name",
            "last_name",
            "role",
            "organization",
            "job_title",
            "is_active",
            "date_joined",
            "last_login",
        )
        read_only_fields = ("id", "username", "date_joined", "last_login")


class RegisterSerializer(serializers.ModelSerializer):
    """Registers a new standard user and enforces Django password validation."""

    password = serializers.CharField(
        write_only=True, required=True, style={"input_type": "password"}
    )
    password_confirm = serializers.CharField(
        write_only=True, required=True, style={"input_type": "password"}
    )

    class Meta:
        model = User
        fields = (
            "id",
            "username",
            "email",
            "password",
            "password_confirm",
            "first_name",
            "last_name",
            "organization",
            "job_title",
        )
        read_only_fields = ("id",)

    def validate_email(self, value: str) -> str:
        normalized = value.strip().lower()
        if User.objects.filter(email__iexact=normalized).exists():
            raise serializers.ValidationError("A user with this email already exists.")
        return normalized

    def validate(self, attrs):
        if attrs["password"] != attrs["password_confirm"]:
            raise serializers.ValidationError(
                {"password_confirm": "Password confirmation does not match."}
            )
        user_candidate = User(
            username=attrs.get("username", ""),
            email=attrs.get("email", ""),
            first_name=attrs.get("first_name", ""),
            last_name=attrs.get("last_name", ""),
        )
        validate_password(attrs["password"], user=user_candidate)
        return attrs

    def create(self, validated_data):
        validated_data.pop("password_confirm")
        password = validated_data.pop("password")
        # Enforce standard user role on public registration to prevent privilege escalation
        user = User.objects.create_user(
            password=password,
            role=User.ROLE_USER,
            **validated_data,
        )
        return user


class CustomTokenObtainPairSerializer(TokenObtainPairSerializer):
    """
    JWT login serializer supporting authentication via username or email
    and returning the serialized user profile alongside access/refresh tokens.
    """

    def validate(self, attrs):
        username_or_email = attrs.get(self.username_field, "").strip()
        if "@" in username_or_email:
            matched_user = User.objects.filter(email__iexact=username_or_email).first()
            if matched_user:
                attrs[self.username_field] = matched_user.username

        data = super().validate(attrs)
        data["user"] = UserSerializer(self.user).data
        return data


class LogoutSerializer(serializers.Serializer):
    """Validates refresh token passed for server-side JWT invalidation."""

    refresh = serializers.CharField(required=True)


class ChangePasswordSerializer(serializers.Serializer):
    """Validates password rotation for the authenticated user."""

    old_password = serializers.CharField(write_only=True, required=True)
    new_password = serializers.CharField(write_only=True, required=True)

    def validate_old_password(self, value: str) -> str:
        user = self.context["request"].user
        if not user.check_password(value):
            raise serializers.ValidationError("Current password is incorrect.")
        return value

    def validate_new_password(self, value: str) -> str:
        validate_password(value, user=self.context["request"].user)
        return value
