"""Compatibility alias for edgegeo.components.progress."""

import sys
from .components import progress as _impl

sys.modules[__name__] = _impl
