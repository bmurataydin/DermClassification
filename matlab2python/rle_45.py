import numpy as np
from matlab2python.findmaxnum import findmaxnum

def rle_45(seq, NL):
    m = len(seq)

    n = findmaxnum(seq)

    oneglrlm = np.zeros((NL, n))

    for i in range(m):
        x = seq[i]

        index = np.append(np.where(np.array(x[:-1]) != np.array(x[1:]))[0] + 1, len(x))
        lengths = np.diff(np.concatenate(([0], index)))
        values = np.array(x)[index - 1]

        temp = np.zeros((NL, n))
        for j in range(len(values)):
            if 0 < values[j] <= NL and 0 < lengths[j] <= n:
                temp[(values[j] - 1).astype(int), lengths[j] - 1] += 1

        oneglrlm += temp

    return oneglrlm
