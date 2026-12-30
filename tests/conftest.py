"""Configuration for pytest test collection."""

import sys
from pathlib import Path

# Add project root and src directory to path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
if str(project_root / "src") not in sys.path:
    sys.path.insert(0, str(project_root / "src"))
if str(project_root / "utils") not in sys.path:
    sys.path.insert(0, str(project_root / "utils"))
