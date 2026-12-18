"""Feature extraction: texture (GLCM, GLRLM, NGTDM), histogram, shape and frequency-domain features."""

import numpy as np
import cv2
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis, skew as scipy_skew
from matlab2python.GLCM_func import GLCM_func
from matlab2python.GLRLM_func import GLRLM_func
from matlab2python.NGTDM_func import NGTDM_func
from matlab2python.htg_func import htg_func


def leveling(image: np.ndarray, k: int) -> np.ndarray:
    """Colour quantization of an image to k levels with k-means."""
    pixel_vals = image.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.85)
    _, labels, centers = cv2.kmeans(
        pixel_vals, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )
    centers = np.uint8(centers)
    return centers[labels.flatten()].reshape(image.shape)


def _shape_features(image: np.ndarray) -> list:
    """Shape features of an image."""
    img_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    img2 = cv2.normalize(img_gray.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)

    m, n = img2.shape

    area = float(np.count_nonzero(img2))

    BW3 = cv2.Canny(img_gray.astype(np.uint8), 0, 255) / 255.0
    peri = float(np.sum(BW3))

    coords = np.argwhere(BW3 > 0)

    if len(coords) == 0:
        x0, y0 = 1e-4, 1e-4
    else:
        x0 = float((coords[:, 0].max() - coords[:, 0].min()) / 2)
        y0 = float((coords[:, 1].max() - coords[:, 1].min()) / 2)

    if len(coords) > 0:
        rds = np.abs(coords[:, 0] - x0) + np.abs(coords[:, 1] - y0)
    else:
        rds = np.array([1e-4])

    rdsMn = float(rds.min())
    rdsMx = float(rds.max()) if rds.max() > 0 else 1e-4

    Etc = np.sqrt(max(1.0 - (rdsMn / rdsMx) ** 2, 0.0))
    Eqd = np.sqrt(4.0 * area / np.pi) if area > 0 else 0.0
    En  = area / max((2 * rdsMx) ** 2, 1e-12)
    C1  = np.sqrt(area / max(np.pi * rdsMx ** 2, 1e-12))
    C2  = np.sqrt(rdsMn / rdsMx)
    CN  = (2 * np.sqrt(area * np.pi)) / max(peri, 1e-12)
    Dp  = rdsMx / max(area, 1e-12)
    TR  = (4 * np.pi * area) / max(peri ** 2, 1e-12)

    SD = float(np.var(img2))

    SI = peri / max(2 * rdsMx, 1e-12)

    return [area, peri, rdsMn, rdsMx, Etc, Eqd, En, C1, C2, CN, Dp, TR, SD, SI]


def feat_ext_doku(img_d: np.ndarray) -> pd.DataFrame:
    """Texture features: GLCM (28) + GLRLM (22) + NGTDM (5) = 55 features."""
    img_gray = cv2.cvtColor(img_d, cv2.COLOR_BGR2GRAY)

    GLCM_features  = GLCM_func(img_gray)
    GLRLM_features = GLRLM_func(img_gray)
    NGTDM_features = NGTDM_func(img_gray)

    glrlm = GLRLM_features[0]

    names_glcm = [
        'meanASM',
        'rangeASM',
        'meanContrast',
        'rangeContrast',
        'meanCorrelation',
        'rangeCorrelation',
        'meanSumofSqVariance',
        'rangeSumofSqVariance',
        'meanIDM',
        'rangeIDM',
        'meanSumEntropy',
        'rangeSumEntropy',
        'meanSumAverage',
        'rangeSumAverage',
        'meanSumVariance',
        'rangeSumVariance',
        'meanEntropy',
        'rangeEntropy',
        'meanDiffVariance',
        'rangeDiffVariance',
        'meanDiffEntropy',
        'rangeDiffEntropy',
        'meanIMCorrelation1',
        'rangeIMCorrelation1',
        'meanIMCorrelation2',
        'rangeIMCorrelation2',
        'meanMaxCorrCoeff',
        'rangeMaxCorrCoeff',
    ]
    names_glrlm = [
        'meanSRE',
        'rangeSRE',
        'meanLRE',
        'rangeLRE',
        'meanGLN',
        'rangeGLN',
        'meanRLN',
        'rangeRLN',
        'meanRP',
        'rangeRP',
        'meanLGRE',
        'rangeLGRE',
        'meanHGRE',
        'rangeHGRE',
        'meanSRLGE',
        'rangeSRLGE',
        'meanSRHGE',
        'rangeSRHGE',
        'meanLRLGE',
        'rangeLRLGE',
        'meanLRHGE',
        'rangeLRHGE',
    ]
    names_ngtdm = [
        'Contrast',
        'Coarseness',
        'Busyness',
        'Complexity',
        'Strength'
    ]

    data = {}
    for name, val in zip(names_glcm,  GLCM_features.real):
        data[name] = [float(val)]
    for name, val in zip(names_glrlm, glrlm.real):
        data[name] = [float(val)]
    for name, val in zip(names_ngtdm, NGTDM_features.real):
        data[name] = [float(val)]

    return pd.DataFrame(data)


def feat_ext_shape(img_s: np.ndarray) -> pd.DataFrame:
    """Shape features (14)."""
    features = _shape_features(img_s)
    cols = [
        'Area',
        'Per',
        'rdsMn',
        'rdsMx',
        'Etc',
        'Eqd',
        'En',
        'C1',
        'C2',
        'CN',
        'DP',
        'TR',
        'STD',
        'SI'
    ]
    return pd.DataFrame({c: [v] for c, v in zip(cols, features)})


def feat_ext_hist(img_h: np.ndarray) -> pd.DataFrame:
    """Histogram features (6)."""
    HTG_features = htg_func(img_h)
    cols = [
        'Hmean',
        'Hvar',
        'Habd',
        'Hstd',
        'Hskew',
        'Hkurt'
    ]
    return pd.DataFrame({c: [float(HTG_features[0, i])] for i, c in enumerate(cols)})


def feat_ext_freq(img_f: np.ndarray) -> pd.DataFrame:
    """Frequency-domain features (9)."""
    img_gray = cv2.cvtColor(img_f, cv2.COLOR_RGB2GRAY)
    img_spec = np.abs(np.fft.fftshift(np.fft.fft2(img_gray, norm="forward")))

    mean_bp  = float(np.mean(img_spec))
    max_bp   = float(np.max(img_spec))
    sum_bp   = float(np.sum(img_spec))
    marg_bp  = int(np.argmax(img_spec))
    var_bp   = float(np.var(img_spec))
    std_bp   = float(np.std(img_spec))

    flat = img_spec.ravel()
    skew_bp = float(scipy_skew(flat))
    kurt_bp = float(scipy_kurtosis(flat, fisher=True))

    rsp_bp = max_bp / (mean_bp + 1e-12)

    cols = [
        'MeanBP',
        'MaxBP',
        'SumBP',
        'MArgBP',
        'VarBP',
        'StdBP',
        'SkewBP',
        'KurtBP',
        'RSPBP'
    ]
    vals = [mean_bp, max_bp, sum_bp, marg_bp, var_bp,
            std_bp, skew_bp, kurt_bp, rsp_bp]
    return pd.DataFrame({c: [v] for c, v in zip(cols, vals)})
