"""Gray-level histogram features."""

import numpy as np
import cv2


def htg_func(segmentImage: np.ndarray) -> np.ndarray:
    """Six statistics of the 256-bin gray-level histogram of a BGR image."""
    if segmentImage.ndim == 3:
        I2 = cv2.cvtColor(segmentImage, cv2.COLOR_BGR2GRAY)
    else:
        I2 = segmentImage.astype(np.uint8)

    hist = cv2.calcHist([I2], [0], None, [256], [0, 256])
    counts = hist.flatten().astype(np.float64)
    bins   = np.arange(256, dtype=np.float64)

    total = counts.sum()
    if total == 0:
        return np.zeros((1, 6))

    mean = np.dot(counts, bins) / total

    variance = np.dot(counts, (bins - mean) ** 2) / total

    abs_dev = np.dot(counts, np.abs(bins - mean)) / total

    n_eff = total
    std = np.sqrt(np.dot(counts, (bins - mean) ** 2) / max(n_eff - 1, 1))

    if std > 0:
        skewness = np.dot(counts, ((bins - mean) / std) ** 3) / total
    else:
        skewness = 0.0

    if std > 0:
        kurtosis = np.dot(counts, ((bins - mean) / std) ** 4) / total - 3.0
    else:
        kurtosis = 0.0

    ozV = np.zeros((1, 6))
    ozV[0, 0] = mean
    ozV[0, 1] = variance
    ozV[0, 2] = abs_dev
    ozV[0, 3] = std
    ozV[0, 4] = skewness
    ozV[0, 5] = kurtosis

    return ozV