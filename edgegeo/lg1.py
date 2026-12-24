"""Compatibility alias for edgegeo.components.lg1."""

import sys
from .components import lg1 as _impl

sys.modules[__name__] = _impl
