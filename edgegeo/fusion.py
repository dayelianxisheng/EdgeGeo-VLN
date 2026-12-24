"""Compatibility alias for edgegeo.components.fusion."""

import sys
from .components import fusion as _impl

sys.modules[__name__] = _impl
