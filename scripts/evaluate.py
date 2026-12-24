"""Evaluate a released ETP-R1 policy or an EdgeGeo adapter."""

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edgegeo.cli import entrypoint, initialize_upstream

if __name__ == "__mp_main__":
    initialize_upstream(os.environ["EDGEGEO_ETP_R1_ROOT"])
elif __name__ == "__main__":
    entrypoint("evaluate")
