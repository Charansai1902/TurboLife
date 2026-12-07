from django.apps import AppConfig
from django.conf import settings


class PredictionsConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "apps.predictions"

    def ready(self):
        if getattr(settings, "TURBOLIFE_EAGER_LOAD_MODEL", False):
            from .services import MLInferenceService

            MLInferenceService.get_artifacts()
