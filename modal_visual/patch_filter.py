"""Variance-based patch filtering for ColPali embeddings.

Drops low-variance patches (background/whitespace) and keeps top-K by variance.
This reduces storage ~10x while retaining ~90% retrieval quality.

Copied from visual-service/app/patch_filter.py to keep Modal app self-contained.
"""

import numpy as np
from numpy.typing import NDArray


def filter_patches(
    patch_vectors: NDArray[np.float32],
    top_k: int = 100,
    drop_percentile: float = 0.25,
) -> tuple[NDArray[np.float32], NDArray[np.intp]]:
    """Filter patch vectors by variance, keeping top-K most informative patches.

    Args:
        patch_vectors: Array of shape (N, D) where N is number of patches, D is dimension.
        top_k: Maximum number of patches to retain.
        drop_percentile: Bottom fraction of patches to drop by variance (0.0-1.0).

    Returns:
        Tuple of (filtered_vectors, original_indices) where:
            - filtered_vectors: shape (M, D) with M <= top_k
            - original_indices: shape (M,) mapping back to input positions
    """
    if patch_vectors.size == 0:
        return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.intp)

    n_patches = patch_vectors.shape[0]
    if n_patches <= top_k and drop_percentile <= 0.0:
        return patch_vectors, np.arange(n_patches, dtype=np.intp)

    variances = np.var(patch_vectors, axis=1)

    # Drop bottom percentile by variance (background/whitespace patches)
    if drop_percentile > 0.0:
        threshold = np.percentile(variances, drop_percentile * 100)
        keep_mask = variances > threshold
        if not np.any(keep_mask):
            return np.empty((0, patch_vectors.shape[1]), dtype=np.float32), np.empty(
                0, dtype=np.intp
            )
        surviving_indices = np.where(keep_mask)[0]
        surviving_variances = variances[surviving_indices]
    else:
        surviving_indices = np.arange(n_patches, dtype=np.intp)
        surviving_variances = variances

    # Keep top-K by variance
    if len(surviving_indices) > top_k:
        top_k_positions = np.argsort(surviving_variances)[-top_k:]
        final_indices = surviving_indices[top_k_positions]
    else:
        final_indices = surviving_indices

    # Sort by original index for deterministic output
    final_indices = np.sort(final_indices)

    return patch_vectors[final_indices], final_indices
