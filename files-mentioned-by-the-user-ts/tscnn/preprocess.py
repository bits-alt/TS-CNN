from __future__ import annotations

import numpy as np


def landmark_heatmap(
    landmarks: np.ndarray,
    size: int = 64,
    radius: float = 6.0,
    covariance: np.ndarray | None = None,
) -> np.ndarray:
    """Create the head-pose landmark heatmap described by Eqs. 1-2.

    landmarks should contain normalized or pixel coordinates with shape [N,2].
    Normalized coordinates in [0,1] are scaled to the requested heatmap size.
    """

    points = np.asarray(landmarks, dtype=np.float32)
    if points.size == 0:
        return np.zeros((size, size), dtype=np.float32)
    if points.max(initial=0) <= 1.0:
        points = points * (size - 1)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    grid = np.stack([xx, yy], axis=-1)
    deltas = grid[..., None, :] - points[None, None, :, :]
    distances = np.linalg.norm(deltas, axis=-1)
    nearest = distances.min(axis=-1)
    inverse_distance = 1.0 / (1.0 + nearest)
    inverse_distance[nearest > radius] = 0.0

    center = points.mean(axis=0)
    if covariance is None:
        covariance = np.cov(points.T) if len(points) > 1 else np.eye(2, dtype=np.float32) * radius
        covariance = covariance + np.eye(2, dtype=np.float32) * 1e-3
    inv_cov = np.linalg.pinv(covariance)
    centered = grid - center
    exponent = np.einsum("...i,ij,...j->...", centered, inv_cov, centered)
    gaussian = np.exp(-0.5 * exponent)
    heatmap = np.maximum(inverse_distance, gaussian)
    heatmap = heatmap / max(float(heatmap.max()), 1e-6)
    return heatmap.astype(np.float32)

