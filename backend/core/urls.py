from django.contrib import admin
from django.urls import include, path
from drf_spectacular.views import (
    SpectacularAPIView,
    SpectacularRedocView,
    SpectacularSwaggerView,
)

from apps.common.views import HealthCheckView

urlpatterns = [
    path("admin/", admin.site.urls),
    # Preserve original health endpoint
    path("api/", include("api.urls")),
    # Versioned TurboLife API v1
    path("api/v1/health/", HealthCheckView.as_view(), name="v1_health"),
    path("api/v1/auth/", include("apps.accounts.urls")),
    path("api/v1/engines/", include("apps.engines.urls")),
    path("api/v1/sensors/", include("apps.sensors.urls")),
    path("api/v1/predictions/", include("apps.predictions.urls")),
    # OpenAPI / Swagger Documentation
    path("api/schema/", SpectacularAPIView.as_view(), name="schema"),
    path("api/docs/", SpectacularSwaggerView.as_view(url_name="schema"), name="swagger-ui"),
    path("api/redoc/", SpectacularRedocView.as_view(url_name="schema"), name="redoc"),
]
