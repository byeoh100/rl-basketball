"""Output paths (audit, Dec 31): every script writes into models/, media/, eval/ or runs/,
which a clean checkout may not have yet."""
import os


def out(path: str) -> str:
    """Make sure the folder for `path` exists, and return `path` (wrap every file a script writes)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return path
