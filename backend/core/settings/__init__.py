"""
Default settings package entry point.
Selects development or production settings based on DJANGO_ENV (defaults to dev).
"""

import os

env = os.getenv("DJANGO_ENV", "development").lower()
if env in {"prod", "production"}:
    from .prod import *  # noqa: F401, F403
else:
    from .dev import *  # noqa: F401, F403
