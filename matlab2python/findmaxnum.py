def findmaxnum(seq):
    if isinstance(seq, list):
        numseq = len(seq)
        maxnum = 1
        for item in seq:
            temp = item
            numseq = len(temp)
            if numseq > maxnum:
                maxnum = numseq
        return maxnum
    else:
        raise ValueError("This function is designed to handle list sequences only.")