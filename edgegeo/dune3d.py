"""Compatibility alias for edgegeo.components.dune3d."""

import sys
from .components import dune3d as _impl

sys.modules[__name__] = _impl
