"""Compatibility alias for edgegeo.methods.local_global."""

import sys
from .methods import local_global as _impl

sys.modules[__name__] = _impl
