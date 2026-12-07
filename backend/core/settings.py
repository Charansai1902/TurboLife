"""
Compatibility shim: Django settings have been split into core/settings/ (base.py, dev.py, prod.py).
"""

from .settings import *  # noqa: F401, F403
