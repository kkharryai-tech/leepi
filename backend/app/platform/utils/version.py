"""
Git version tracking utilities.

Provides git commit hash detection for tracking code versions
alongside evaluation runs, enabling correlation between code changes
and RAG performance metrics.
"""

import subprocess
from functools import lru_cache
from typing import Optional

from app.platform.logging import get_logger

logger = get_logger(__name__)


def get_git_commit_hash(
    short: bool = True,
    fallback: Optional[str] = None,
) -> Optional[str]:
    """
    Get current git commit hash using subprocess.

    Args:
        short: If True, return 7-char hash. If False, return 40-char hash.
        fallback: Value to return if git unavailable (default: None)

    Returns:
        Git commit hash or fallback value

    Examples:
        >>> get_git_commit_hash(short=True)
        'a3f12b7'
        >>> get_git_commit_hash(short=False)
        'a3f12b7c8d4e5f6a1b2c3d4e5f6a7b8c9d0e1f2'

    Handles:
        - Git not installed (FileNotFoundError)
        - Not a git repo (CalledProcessError)
        - Timeout (TimeoutExpired after 2 seconds)
        - Empty output
    """
    try:
        cmd = ["git", "rev-parse"]
        if short:
            cmd.append("--short=7")
        cmd.append("HEAD")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )

        commit_hash = result.stdout.strip()
        if commit_hash:
            logger.debug(f"Detected git commit: {commit_hash}")
            return commit_hash
        else:
            logger.warning("Git command returned empty output")
            return fallback

    except FileNotFoundError:
        logger.warning("Git not installed")
        return fallback
    except subprocess.TimeoutExpired:
        logger.warning("Git command timed out after 2 seconds")
        return fallback
    except subprocess.CalledProcessError as e:
        logger.warning(f"Git command failed: {e}")
        return fallback
    except Exception as e:
        logger.error(f"Unexpected error getting git commit: {e}")
        return fallback


@lru_cache(maxsize=1)
def get_cached_git_commit() -> Optional[str]:
    """
    Get git commit with caching for repeated access.

    This is useful for startup/initialization where the same commit
    will be used across multiple operations. The cache is invalidated
    when the process restarts.

    Returns:
        7-character git commit hash or None

    Example:
        >>> commit = get_cached_git_commit()
        >>> # Subsequent calls return cached value
        >>> same_commit = get_cached_git_commit()
    """
    return get_git_commit_hash(short=True, fallback=None)


def get_git_branch() -> Optional[str]:
    """
    Get current git branch name.

    Returns:
        Branch name or None if unavailable

    Example:
        >>> get_git_branch()
        'main'
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        branch = result.stdout.strip()
        if branch:
            return branch
        return None
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return None


def is_git_dirty() -> bool:
    """
    Check if there are uncommitted changes.

    Returns:
        True if there are uncommitted changes, False otherwise

    Example:
        >>> is_git_dirty()
        False  # Clean working directory
    """
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        return bool(result.stdout.strip())
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return False


def get_version_info() -> dict:
    """
    Get comprehensive version information.

    Returns:
        Dictionary with git commit, branch, and dirty status

    Example:
        >>> get_version_info()
        {
            'commit': 'a3f12b7',
            'commit_full': 'a3f12b7c8d4e5f6a1b2c3d4e5f6a7b8c9d0e1f2',
            'branch': 'main',
            'dirty': False
        }
    """
    return {
        "commit": get_git_commit_hash(short=True),
        "commit_full": get_git_commit_hash(short=False),
        "branch": get_git_branch(),
        "dirty": is_git_dirty(),
    }
