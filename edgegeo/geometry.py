"""Compatibility alias for edgegeo.components.geometry."""

import sys
from .components import geometry as _impl

sys.modules[__name__] = _impl
