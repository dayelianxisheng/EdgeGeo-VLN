"""Compatibility alias for edgegeo.methods.move."""

import sys
from .methods import move as _impl

sys.modules[__name__] = _impl
