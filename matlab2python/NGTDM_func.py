"""Neighbourhood gray-tone difference matrix (NGTDM) features (Amadasun and King, 1989)."""

import numpy as np
from scipy.ndimage import uniform_filter


def NGTDM_func(segmentImage: np.ndarray) -> np.ndarray:
    """NGTDM features of a gray-level image: contrast, coarseness, busyness, complexity and strength."""
    I = np.floor(segmentImage / 255.0 * 32).astype(np.float64)
    s, g = I.shape
    N = s * g

    vals = np.unique(I).astype(np.float64)
    mx = len(vals)

    I_int = I.astype(int)
    ni_full = np.bincount(I_int.ravel(), minlength=int(vals.max()) + 1)
    ni = np.array([ni_full[int(v)] for v in vals], dtype=np.float64)

    pi = ni / N

    neighbor_sum = uniform_filter(I, size=3, mode='reflect') * 9.0
    count_map = np.ones((s, g), dtype=np.float64) * 8.0
    count_map[0, :] -= 3; count_map[-1, :] -= 3
    count_map[:, 0] -= 3; count_map[:, -1] -= 3
    count_map[0, 0] += 1; count_map[0, -1] += 1
    count_map[-1, 0] += 1; count_map[-1, -1] += 1

    neighbor_avg = (neighbor_sum - I) / count_map

    si = np.zeros(mx, dtype=np.float64)
    diff_map = np.abs(I - neighbor_avg)
    for k in range(mx):
        mask = (I == vals[k])
        si[k] = diff_map[mask].sum()

    nonzero = pi > 0
    py  = pi[nonzero]
    sy  = si[nonzero]
    Ngp = len(py)
    Nvp = ni[nonzero].sum()

    ozV = np.zeros(5)

    if Ngp < 2:
        return ozV

    i_idx = np.arange(Ngp, dtype=np.float64)
    dij2 = (i_idx[:, np.newaxis] - i_idx[np.newaxis, :]) ** 2
    tp1 = (np.outer(py, py) * dij2).sum() / (Ngp * (Ngp - 1))
    tp2 = sy.sum() / Nvp
    ozV[0] = tp1 * tp2

    denom = np.dot(py, sy)
    ozV[1] = 1.0 / (denom + 1e-12)

    tp1 = np.dot(py, sy)
    ipy = (i_idx + 1) * py
    tp2 = np.abs(ipy[:, np.newaxis] - ipy[np.newaxis, :]).sum()
    ozV[2] = tp1 / (tp2 + 1e-12)

    pisi = py * sy
    abs_ij = np.abs(i_idx[:, np.newaxis] - i_idx[np.newaxis, :])
    pisi_sum = pisi[:, np.newaxis] + pisi[np.newaxis, :]
    py_sum   = py[:, np.newaxis]   + py[np.newaxis, :]
    tp = (abs_ij * pisi_sum / (py_sum + 1e-12)).sum()
    ozV[3] = tp / Nvp

    ij_diff2 = (i_idx[:, np.newaxis] - i_idx[np.newaxis, :]) ** 2
    py_sum_outer = py[:, np.newaxis] + py[np.newaxis, :]
    tp  = (py_sum_outer * ij_diff2).sum()
    tp1 = sy.sum()
    ozV[4] = tp / (tp1 + 1e-12)

    return ozV