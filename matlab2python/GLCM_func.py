"""Gray-level co-occurrence matrix (GLCM) features (Haralick et al., 1973)."""

import numpy as np
from skimage.feature import graycomatrix, graycoprops
from scipy.linalg import eigvals


def GLCM_func(segmentImage: np.ndarray) -> np.ndarray:
    """GLCM features of a gray-level image (distance 1; 0, 45, 90 and 135 degrees): mean and range over the four directions, 28 values."""
    I = np.floor(segmentImage / 255.0 * 32).astype(np.uint8)
    eS = int(I.max()) + 1
    if eS < 2:
        return np.zeros(28)

    glcms = graycomatrix(
        I,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=eS,
        symmetric=True,
        normed=False,
    )

    glcms = glcms[:, :, 0, :]

    R = glcms.sum(axis=(0, 1))
    R = np.where(R == 0, 1, R)

    P = glcms / R[np.newaxis, np.newaxis, :]

    idx = np.arange(1, eS + 1, dtype=np.float64)
    I_mat, J_mat = np.meshgrid(idx, idx, indexing='ij')

    ozV = np.zeros(28)

    ASM = (P ** 2).sum(axis=(0, 1))
    ozV[0] = ASM.mean()
    ozV[1] = (ASM.max() - ASM.min())

    diff2 = (I_mat - J_mat) ** 2
    CN = (diff2[:, :, np.newaxis] * P).sum(axis=(0, 1))
    ozV[2] = CN.mean()
    ozV[3] = (CN.max() - CN.min())

    PX = P.sum(axis=1)
    PY = P.sum(axis=0)

    muX = (idx[:, np.newaxis] * PX).sum(axis=0)
    muY = (idx[:, np.newaxis] * PY).sum(axis=0)

    varX = ((idx[:, np.newaxis] - muX[np.newaxis, :]) ** 2 * PX).sum(axis=0)
    varY = ((idx[:, np.newaxis] - muY[np.newaxis, :]) ** 2 * PY).sum(axis=0)
    sigX = np.sqrt(np.maximum(varX, 1e-12))
    sigY = np.sqrt(np.maximum(varY, 1e-12))

    ij_P = (I_mat[:, :, np.newaxis] * J_mat[:, :, np.newaxis] * P).sum(axis=(0, 1))
    CR = (ij_P - muX * muY) / (sigX * sigY)
    ozV[4] = CR.mean()
    ozV[5] = (CR.max() - CR.min())

    mu = ij_P
    SOS = (((I_mat[:, :, np.newaxis] - mu[np.newaxis, np.newaxis, :]) ** 2) * P).sum(axis=(0, 1))
    ozV[6] = SOS.mean()
    ozV[7] = (SOS.max() - SOS.min())

    denom = 1.0 + (I_mat - J_mat) ** 2
    IDM = (P / denom[:, :, np.newaxis]).sum(axis=(0, 1))
    ozV[8] = IDM.mean()
    ozV[9] = (IDM.max() - IDM.min())

    sum_idx = (I_mat + J_mat).astype(int)
    n_sum = 2 * eS + 1
    PXAY = np.zeros((n_sum, 4))
    for k in range(4):
        np.add.at(PXAY[:, k], sum_idx.ravel(), P[:, :, k].ravel())
    l_vals = np.arange(n_sum, dtype=np.float64)

    PXAY_safe = np.maximum(PXAY, 1e-12)

    SE = -(PXAY_safe * np.log10(PXAY_safe)).sum(axis=0)
    ozV[10] = SE.mean()
    ozV[11] = (SE.max() - SE.min())

    SA = (l_vals[:, np.newaxis] * PXAY).sum(axis=0)
    ozV[12] = SA.mean()
    ozV[13] = (SA.max() - SA.min())

    SV = (((l_vals[:, np.newaxis] - SA[np.newaxis, :]) ** 2) * PXAY).sum(axis=0)
    ozV[14] = SV.mean()
    ozV[15] = (SV.max() - SV.min())

    P_safe = np.maximum(P, 1e-12)
    ET = -(P_safe * np.log10(P_safe)).sum(axis=(0, 1))
    ozV[16] = ET.mean()
    ozV[17] = (ET.max() - ET.min())

    diff_idx = np.abs(I_mat - J_mat).astype(int)
    PXEY = np.zeros((eS, 4))
    for k in range(4):
        np.add.at(PXEY[:, k], diff_idx.ravel(), P[:, :, k].ravel())

    l_diff = np.arange(eS, dtype=np.float64)
    PXEY_safe = np.maximum(PXEY, 1e-12)

    DE = -(PXEY_safe * np.log10(PXEY_safe)).sum(axis=0)
    ozV[20] = DE.mean()
    ozV[21] = (DE.max() - DE.min())

    ML = (l_diff[:, np.newaxis] * PXEY).sum(axis=0)
    VR = (((l_diff[:, np.newaxis] - ML[np.newaxis, :]) ** 2) * PXEY).sum(axis=0)
    ozV[18] = VR.mean()
    ozV[19] = (VR.max() - VR.min())

    PX_safe = np.maximum(PX, 1e-12)
    PY_safe = np.maximum(PY, 1e-12)

    HX = -(PX_safe * np.log10(PX_safe)).sum(axis=0)
    HY = -(PY_safe * np.log10(PY_safe)).sum(axis=0)

    HXY = ET

    log_PxPy = np.log10(
        PX_safe[:, np.newaxis, :] * PY_safe[np.newaxis, :, :]
        + 1e-12
    )
    HXY1 = -(P * log_PxPy).sum(axis=(0, 1))

    PxPy = PX_safe[:, np.newaxis, :] * PY_safe[np.newaxis, :, :]
    HXY2 = -(PxPy * np.log10(PxPy + 1e-12)).sum(axis=(0, 1))

    H_max = np.maximum(HX, HY)
    H_max = np.where(H_max == 0, 1e-12, H_max)

    IMC1 = (HXY - HXY1) / H_max
    ozV[22] = IMC1.mean()
    ozV[23] = (IMC1.max() - IMC1.min())

    diff_H = HXY2 - HXY
    IMC2 = np.sqrt(np.maximum(1.0 - np.exp(-2.0 * diff_H), 0.0))
    ozV[24] = IMC2.mean()
    ozV[25] = (IMC2.max() - IMC2.min())

    MCC = np.zeros(4)
    for k in range(4):
        px_k = PX_safe[:, k]
        py_k = PY_safe[:, k]
        Q = (P[:, :, k] @ P[:, :, k].T) / (
            np.outer(px_k, py_k) + 1e-12
        )
        eigs = np.sort(np.abs(eigvals(Q)))[::-1]
        MCC[k] = np.sqrt(float(np.abs(eigs[1]))) if len(eigs) > 1 else 0.0

    ozV[26] = MCC.mean()
    ozV[27] = (MCC.max() - MCC.min())

    return ozV
