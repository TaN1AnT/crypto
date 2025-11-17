import pandas as pd

def time_slices(idx: pd.DatetimeIndex, val_ratio=0.15, test_ratio=0.15):
    n = len(idx)
    test_n = int(n * test_ratio)
    val_n  = int(n * val_ratio)
    train_end = n - (val_n + test_n)
    val_end   = n - test_n
    return slice(0, train_end), slice(train_end, val_end), slice(val_end, n)
