from django.urls import path

from .views import (
    BulkSensorUploadView,
    EngineSensorListView,
    SensorMetadataView,
    SensorReadingListView,
    SensorUploadView,
)

app_name = "sensors"

urlpatterns = [
    path("", SensorReadingListView.as_view(), name="sensor_list"),
    path("upload/", SensorUploadView.as_view(), name="sensor_upload"),
    path("bulk-upload/", BulkSensorUploadView.as_view(), name="sensor_bulk_upload"),
    path("metadata/", SensorMetadataView.as_view(), name="sensor_metadata"),
    path("engine/<int:engine_id>/", EngineSensorListView.as_view(), name="engine_sensors"),
]
