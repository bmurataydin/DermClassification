import numpy as np

def rle_0(si, NL):
    m, n = si.shape

    oneglrlm = np.zeros((NL, n))

    for i in range(m):
        x = si[i, :]

        index = np.append(np.where(x[:-1] != x[1:])[0] + 1, len(x))
        lengths = np.diff(np.concatenate(([0], index)))
        values = x[index - 1]

        temp = np.zeros((NL, n))
        for j in range(len(values)):
            if values[j] <= NL and lengths[j] <= n:
                temp[values[j] - 1, lengths[j] - 1] += 1

        oneglrlm += temp

    return oneglrlm
