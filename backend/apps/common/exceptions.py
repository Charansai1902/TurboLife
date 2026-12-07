from rest_framework.views import exception_handler


def custom_exception_handler(exc, context):
    """
    Wraps DRF exception responses with consistent structure while preserving
    standard field-level validation error details for clients.
    """
    response = exception_handler(exc, context)
    if response is None:
        return None

    data = response.data
    if isinstance(data, dict):
        if "detail" in data and len(data) == 1:
            message = str(data["detail"])
        else:
            message = "Validation or request error."
        response.data = {
            "status_code": response.status_code,
            "error": message,
            "details": data,
        }
    elif isinstance(data, list):
        response.data = {
            "status_code": response.status_code,
            "error": str(data[0]) if data else "Request error.",
            "details": data,
        }
    return response
