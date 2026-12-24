"""Compatibility alias for edgegeo.engine.etp_r1."""

import sys
from .engine import etp_r1 as _impl

sys.modules[__name__] = _impl
