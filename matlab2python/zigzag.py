import numpy as np


def zigzag(SI):
    r, c = 0, 0
    rmin, cmin = 0, 0
    rmax, cmax = SI.shape
    i, j = 0, 0

    output = np.zeros(rmax * cmax)
    seq = []

    sq_up_begin, sq_down_begin = 0, 0

    while r < rmax and c < cmax:
        if (c + r) % 2 == 0:
            if r == rmin:
                output[i] = SI[r, c]
                if c == cmax - 1:
                    r += 1
                else:
                    c += 1
                sq_up_end = i
                seq.append(output[sq_up_begin:sq_up_end + 1])
                sq_down_begin = i + 1
                j += 1
            elif c == cmax - 1 and r < rmax - 1:
                output[i] = SI[r, c]
                r += 1
                sq_up_end = i
                seq.append(output[sq_up_begin:sq_up_end + 1])
                sq_down_begin = i + 1
                j += 1
            else:
                output[i] = SI[r, c]
                r -= 1
                c += 1
            i += 1
        else:
            if r == rmax - 1 and c < cmax:
                output[i] = SI[r, c]
                c += 1
                sq_down_end = i
                seq.append(output[sq_down_begin:sq_down_end + 1])
                sq_up_begin = i + 1
                j += 1
            elif c == cmin:
                output[i] = SI[r, c]
                if r == rmax - 1:
                    c += 1
                else:
                    r += 1
                sq_down_end = i
                seq.append(output[sq_down_begin:sq_down_end + 1])
                sq_up_begin = i + 1
                j += 1
            else:
                output[i] = SI[r, c]
                r += 1
                c -= 1
            i += 1

        if r == rmax - 1 and c == cmax - 1:
            output[i] = SI[r, c]
            seq.append([output[i]])
            break

    return seq
