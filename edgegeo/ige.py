"""Compatibility alias for edgegeo.components.ige."""

import sys
from .components import ige as _impl

sys.modules[__name__] = _impl
