from django.contrib.auth import get_user_model
from drf_spectacular.utils import extend_schema
from rest_framework import generics, status
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.exceptions import TokenError
from rest_framework_simplejwt.tokens import RefreshToken
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView

from apps.common.permissions import IsAdminRole
from .serializers import (
    AdminUserManageSerializer,
    ChangePasswordSerializer,
    CustomTokenObtainPairSerializer,
    LogoutSerializer,
    RegisterSerializer,
    UserSerializer,
)

User = get_user_model()


class RegisterView(generics.CreateAPIView):
    """Public endpoint to register a new TurboLife AI standard user account."""

    queryset = User.objects.all()
    permission_classes = [AllowAny]
    serializer_class = RegisterSerializer

    @extend_schema(tags=["Authentication"], summary="Register a new user account")
    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.save()
        refresh = RefreshToken.for_user(user)
        return Response(
            {
                "message": "User registered successfully.",
                "user": UserSerializer(user).data,
                "access": str(refresh.access_token),
                "refresh": str(refresh),
            },
            status=status.HTTP_201_CREATED,
        )


@extend_schema(tags=["Authentication"], summary="Obtain JWT access and refresh tokens")
class LoginView(TokenObtainPairView):
    """Authenticates a user by username or email and returns JWT access/refresh tokens."""

    permission_classes = [AllowAny]
    serializer_class = CustomTokenObtainPairSerializer


@extend_schema(tags=["Authentication"], summary="Refresh JWT access token")
class RefreshTokenView(TokenRefreshView):
    """Issues a fresh access token (and rotated refresh token) from a valid refresh token."""

    permission_classes = [AllowAny]


class LogoutView(APIView):
    """Blacklists the supplied refresh token to invalidate the active session."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        tags=["Authentication"],
        summary="Logout and blacklist refresh token",
        request=LogoutSerializer,
        responses={200: dict, 400: dict},
    )
    def post(self, request):
        serializer = LogoutSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        try:
            token = RefreshToken(serializer.validated_data["refresh"])
            token.blacklist()
        except TokenError as exc:
            return Response(
                {"detail": f"Invalid or expired refresh token: {exc}"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        return Response({"message": "Successfully logged out."}, status=status.HTTP_200_OK)


class UserProfileView(generics.RetrieveUpdateAPIView):
    """Retrieve or update the currently authenticated user's profile."""

    permission_classes = [IsAuthenticated]
    serializer_class = UserSerializer

    def get_object(self):
        return self.request.user

    @extend_schema(tags=["Authentication"], summary="Get current user profile")
    def get(self, request, *args, **kwargs):
        return super().get(request, *args, **kwargs)

    @extend_schema(tags=["Authentication"], summary="Update current user profile")
    def patch(self, request, *args, **kwargs):
        return super().patch(request, *args, **kwargs)

    @extend_schema(tags=["Authentication"], summary="Replace current user profile fields")
    def put(self, request, *args, **kwargs):
        return super().put(request, *args, **kwargs)


class ChangePasswordView(APIView):
    """Allows the authenticated user to rotate their password."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        tags=["Authentication"],
        summary="Change current user password",
        request=ChangePasswordSerializer,
        responses={200: dict},
    )
    def post(self, request):
        serializer = ChangePasswordSerializer(data=request.data, context={"request": request})
        serializer.is_valid(raise_exception=True)
        request.user.set_password(serializer.validated_data["new_password"])
        request.user.save(update_fields=["password"])
        return Response({"message": "Password updated successfully."}, status=status.HTTP_200_OK)


@extend_schema(tags=["Authentication"], summary="Admin user list")
class AdminUserListView(generics.ListAPIView):
    """Admin-only view listing all registered TurboLife users."""

    queryset = User.objects.all().order_by("id")
    permission_classes = [IsAdminRole]
    serializer_class = AdminUserManageSerializer


@extend_schema(tags=["Authentication"], summary="Admin retrieve/update user role")
class AdminUserDetailView(generics.RetrieveUpdateAPIView):
    """Admin-only view to inspect or update a user's role or active status."""

    queryset = User.objects.all()
    permission_classes = [IsAdminRole]
    serializer_class = AdminUserManageSerializer
