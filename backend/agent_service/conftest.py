"""Root-level conftest — ensures the agent_service package is importable during test collection."""

import sys
import os

# The outer directory backend/agent_service/ has its own __init__.py which makes Python
# think *this directory* is an `agent_service` package (without the db subpackage).
# We forcefully insert the correct parent so the inner agent_service/ package wins.
_this_dir = os.path.dirname(os.path.abspath(__file__))

# Guard: if the correct path isn't first, insert it
if _this_dir not in sys.path or sys.path.index(_this_dir) != 0:
    sys.path.insert(0, _this_dir)

# Remove any path that would cause the outer __init__.py to shadow the inner package.
# Specifically remove the *parent* of this directory if it sneaked in via pytest's ini discovery.
_parent = os.path.dirname(_this_dir)
if _parent in sys.path:
    sys.path.remove(_parent)
