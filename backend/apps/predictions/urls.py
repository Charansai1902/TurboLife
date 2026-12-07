from django.urls import path

from .views import (
    LatestPredictionsListView,
    ModelInfoView,
    PredictBatchRULView,
    PredictionDetailView,
    PredictionHistoryListView,
    PredictRULView,
)

app_name = "predictions"

urlpatterns = [
    path("predict/", PredictRULView.as_view(), name="predict"),
    path("predict-batch/", PredictBatchRULView.as_view(), name="predict_batch"),
    path("history/", PredictionHistoryListView.as_view(), name="history"),
    path("latest/", LatestPredictionsListView.as_view(), name="latest"),
    path("model-info/", ModelInfoView.as_view(), name="model_info"),
    path("<int:pk>/", PredictionDetailView.as_view(), name="detail"),
]
