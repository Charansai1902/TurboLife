from rest_framework.pagination import PageNumberPagination


class StandardResultsSetPagination(PageNumberPagination):
    """Configurable standard pagination across TurboLife API list endpoints."""

    page_size = 25
    page_size_query_param = "page_size"
    max_page_size = 500
