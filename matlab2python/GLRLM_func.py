"""Gray-level run-length matrix (GLRLM) features (Galloway, 1975; Chu et al., 1990)."""

import numpy as np
from matlab2python.grayrlmatrix import grayrlmatrix


def GLRLM_func(segmentImage: np.ndarray) -> np.ndarray:
    """GLRLM features of a gray-level image: mean and range over four directions, 22 values."""
    I = np.floor(segmentImage / 255.0 * 32).astype(np.uint8)
    eS = int(len(np.unique(I)))

    GLRLMS, _ = grayrlmatrix(I, NumLevels=eS)

    n_rows = GLRLMS[0].shape[0]
    max_cols = max(m.shape[1] for m in GLRLMS)
    GRLM = np.zeros((n_rows, max_cols, 4), dtype=np.float64)
    for k in range(4):
        cols_k = GLRLMS[k].shape[1]
        GRLM[:, :cols_k, k] = GLRLMS[k]

    nr = GRLM.sum(axis=(0, 1))
    nr = np.where(nr == 0, 1.0, nr)

    m, n = n_rows, max_cols
    nnp = m * n

    p = GRLM / nr[np.newaxis, np.newaxis, :]

    Pg = p.sum(axis=1)
    Pr = p.sum(axis=0)

    gi = np.arange(1, m + 1, dtype=np.float64)
    ri = np.arange(1, n + 1, dtype=np.float64)

    GI, RI = np.meshgrid(gi, ri, indexing='ij')

    ozV = np.zeros((1, 22))

    SRE = (Pr / ri[:, np.newaxis] ** 2).sum(axis=0) / nr
    ozV[0, 0] = SRE.mean()
    ozV[0, 1] = (SRE.max() - SRE.min())

    LRE = (Pr * ri[:, np.newaxis] ** 2).sum(axis=0) / nr
    ozV[0, 2] = LRE.mean()
    ozV[0, 3] = (LRE.max() - LRE.min())

    GLN = (Pg ** 2).sum(axis=0) / nr
    ozV[0, 4] = GLN.mean()
    ozV[0, 5] = (GLN.max() - GLN.min())

    RLN = (Pr ** 2).sum(axis=0) / nr
    ozV[0, 6] = RLN.mean()
    ozV[0, 7] = (RLN.max() - RLN.min())

    RP = nr / nnp
    ozV[0, 8] = RP.mean()
    ozV[0, 9] = (RP.max() - RP.min())

    LGRE = (Pg / gi[:, np.newaxis] ** 2).sum(axis=0) / nr
    ozV[0, 10] = LGRE.mean()
    ozV[0, 11] = (LGRE.max() - LGRE.min())

    HGRE = (Pg * gi[:, np.newaxis] ** 2).sum(axis=0) / nr
    ozV[0, 12] = HGRE.mean()
    ozV[0, 13] = (HGRE.max() - HGRE.min())

    p3 = p

    SRLGE = (p3 / (GI[:, :, np.newaxis] ** 2 * RI[:, :, np.newaxis] ** 2)).sum(axis=(0, 1)) / nr
    ozV[0, 14] = SRLGE.mean()
    ozV[0, 15] = (SRLGE.max() - SRLGE.min())

    SRHGE = (p3 * GI[:, :, np.newaxis] ** 2 / RI[:, :, np.newaxis] ** 2).sum(axis=(0, 1)) / nr
    ozV[0, 16] = SRHGE.mean()
    ozV[0, 17] = (SRHGE.max() - SRHGE.min())

    LRLGE = (p3 * RI[:, :, np.newaxis] ** 2 / GI[:, :, np.newaxis] ** 2).sum(axis=(0, 1)) / nr
    ozV[0, 18] = LRLGE.mean()
    ozV[0, 19] = (LRLGE.max() - LRLGE.min())

    LRHGE = (p3 * GI[:, :, np.newaxis] ** 2 * RI[:, :, np.newaxis] ** 2).sum(axis=(0, 1)) / nr
    ozV[0, 20] = LRHGE.mean()
    ozV[0, 21] = (LRHGE.max() - LRHGE.min())

    return ozV