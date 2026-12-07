import os
from django.conf import settings
from django.db import connection
from drf_spectacular.utils import extend_schema
from rest_framework import status
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView


class HealthCheckView(APIView):
    """
    Public health-check endpoint verifying API, database connectivity,
    and ML artifact availability.
    """

    permission_classes = [AllowAny]
    authentication_classes = []

    @extend_schema(
        tags=["Health"],
        summary="System health and ML readiness check",
        responses={200: dict, 503: dict},
    )
    def get(self, request):
        db_ok = False
        db_error = None
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1;")
                cursor.fetchone()
            db_ok = True
        except Exception as exc:  # pragma: no cover
            db_error = str(exc)

        model_exists = os.path.exists(settings.TURBOLIFE_MODEL_FILE)
        scaler_exists = os.path.exists(settings.TURBOLIFE_SCALER_FILE)
        metadata_exists = os.path.exists(settings.TURBOLIFE_METADATA_FILE)
        ml_artifacts_ready = model_exists and scaler_exists and metadata_exists

        overall_ok = db_ok and ml_artifacts_ready
        payload = {
            "status": "ok" if overall_ok else "degraded",
            "database": "connected" if db_ok else f"error: {db_error}",
            "ml_artifacts": {
                "ready": ml_artifacts_ready,
                "model_file": model_exists,
                "scaler_file": scaler_exists,
                "metadata_file": metadata_exists,
                "model_version": settings.TURBOLIFE_MODEL_VERSION,
            },
        }
        http_status = status.HTTP_200_OK if db_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        return Response(payload, status=http_status)
