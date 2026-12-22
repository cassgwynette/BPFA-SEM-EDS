import sys
from pathlib import Path

# Allow running the tests without installing the package.  The tests
# directory itself is also inserted so cross-test imports
# (``from test_h5oina import make_h5oina``) work under any pytest
# import mode, not just the default prepend mode.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
