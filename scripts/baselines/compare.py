"""Compare two result files for one model and protocol."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edgegeo.experiments.results import main

if __name__ == "__main__":
    main()
