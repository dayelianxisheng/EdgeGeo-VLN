"""Train an EdgeGeo adapter using one of the VLN-CE task configs."""

import os

from edgegeo.cli import entrypoint, initialize_upstream

if __name__ == "__mp_main__":
    initialize_upstream(os.environ["EDGEGEO_ETP_R1_ROOT"])
elif __name__ == "__main__":
    entrypoint("train")
