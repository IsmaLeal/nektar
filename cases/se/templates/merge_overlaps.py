"""
A copy of a run's measures file with the dataset O added: O[n, i, j] = <u_i(t_n), u_j(t_(n-1))>, (T, S, S), the rows of t.
The values come from the text file of DOModeOverlaps (one line per archive: step, step of the other archive, S*S values).
Row 0 holds <u_i(t_0), u_j(t_0)>. A row whose archive, or the archive one output before, is missing holds NaN.
The measures file is only read. Every dataset and attribute of the copy is compared with the original before the end.

Usage:
    python3 merge_overlaps.py series/measures.h5 overlaps.txt series/measures_with_O.h5
"""
import shutil
import sys
import h5py
import numpy as np

src, txt, dst = sys.argv[1:4]

with h5py.File(src, "r") as h:
    assert "O" not in h, f"{src} already has O"
    step = h["step"][:]
    S = int(h["header"].attrs["n_modes"])
    every = int(h["header"].attrs["output_frequency"])

O = np.full((len(step), S, S), np.nan)
row_of = {int(s): n for n, s in enumerate(step) if s >= 0}
filled = 0
with open(txt) as f:
    for line in f:
        parts = line.split()
        s, other = int(parts[0]), int(parts[1])
        values = np.array(parts[2:], dtype=float)
        assert values.size == S * S, f"step {s}: {values.size} values, expected {S * S}"
        n = row_of.get(s)
        if n is None:
            continue
        if other == s - every or (n == 0 and other == s):
            O[n] = values.reshape(S, S)
            filled += 1

shutil.copyfile(src, dst)
with h5py.File(dst, "r+") as h:
    h.create_dataset("O", data=O)

with h5py.File(src, "r") as a, h5py.File(dst, "r") as b:
    names = []
    a.visititems(lambda name, d: names.append(name) if isinstance(d, h5py.Dataset) else None)
    for name in names:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, f"{name}: type or shape differs"
        for lo in range(0, max(a[name].shape[0], 1) if a[name].shape else 1, 256):
            x = a[name][lo:lo + 256] if a[name].shape else a[name][()]
            y = b[name][lo:lo + 256] if b[name].shape else b[name][()]
            assert np.asarray(x).tobytes() == np.asarray(y).tobytes(), f"{name}: values differ"
    for group in ["/", "header"]:
        assert dict(a[group].attrs).keys() == dict(b[group].attrs).keys(), f"{group}: attributes differ"
        for key in a[group].attrs:
            assert np.array_equal(a[group].attrs[key], b[group].attrs[key]), f"{group}.{key} differs"
    assert np.array_equal(b["O"][:], O, equal_nan=True)

written = int((step >= 0).sum())
print(f"{dst}: O {O.shape}, {filled} rows filled of {written} written rows, {written - filled} NaN; "
      f"{len(names)} datasets identical to {src}")
