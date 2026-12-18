import numpy as np
from  matlab2python.rle_0 import rle_0
from matlab2python.rle_45 import rle_45
from matlab2python.zigzag import zigzag


def grayrlmatrix(I, Offset=[1, 2, 3, 4], NumLevels=8, GrayLimits=None):
    """Gray-level run-length matrices of image I for the given directions."""
    if GrayLimits is None:
        GrayLimits = [np.min(I), np.max(I)]

    if GrayLimits[1] == GrayLimits[0]:
        SI = np.ones_like(I)
    else:
        slope = (NumLevels - 1) / (GrayLimits[1] - GrayLimits[0])
        intercept = 1 - (slope * GrayLimits[0])
        SI = np.round(slope * I + intercept).astype(int)

    SI[SI > NumLevels] = NumLevels
    SI[SI < 1] = 1

    GLRLMS = []
    for offset in Offset:
        GLRLMS.append(computeGLRLM(SI, offset, NumLevels))

    return GLRLMS, SI


def computeGLRLM(SI, offset, NumLevels):
    """Run-length matrix of one direction."""
    if offset == 1:
        return rle_0(SI, NumLevels)
    elif offset == 2:
        seq = zigzag(SI)
        return rle_45(seq, NumLevels)
    elif offset == 3:
        return rle_0(SI.T, NumLevels)
    elif offset == 4:
        seq = zigzag(np.fliplr(SI))
        return rle_45(seq, NumLevels)
    else:
        raise ValueError("Only 4 directions supported")

