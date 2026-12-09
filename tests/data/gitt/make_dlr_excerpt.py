"""Cut the GITT test excerpt from the DLR BAK CG50 anode half-cell file.

Source: Mugisa et al., BAK CG50 full-cell and electrode characterization, Zenodo 10.5281/zenodo.18772167
(CC BY 4.0), file ``N21700-BAK-CG50-DLR-anode-01-GITT-lithiation.csv`` (MD5 8f85429c037e9ba02d6aea814da81be0).
The excerpt keeps four columns and the lines from the start to the end of the rest after the sixth lithiation
step; within each programme line it keeps the first line, the last line and every tenth line between. Lines
are copied as they are.

    python make_dlr_excerpt.py path/to/N21700-BAK-CG50-DLR-anode-01-GITT-lithiation.csv
"""

import csv
import gzip
import sys
from pathlib import Path

STEPS, LITHIATION_LINE = 6, "15"
COLUMNS = ("Time_h", "Line", "U_V", "I_A")

with open(sys.argv[1], newline="") as stream:
    rows = list(csv.DictReader(stream))
pieces = []  # [first, last] row of each run of one programme line
for n, row in enumerate(rows):
    if pieces and rows[pieces[-1][0]]["Line"] == row["Line"]:
        pieces[-1][1] = n
    else:
        pieces.append([n, n])
steps = [first for first, _ in pieces if rows[first]["Line"] == LITHIATION_LINE]
end = steps[STEPS]
keep = [
    n for first, last in pieces if first < end
    for n in range(first, min(last, end - 1) + 1)
    if n in (first, last) or (n - first) % 10 == 0
]
target = Path(__file__).with_name("dlr_anode_gitt_excerpt.csv.gz")
with gzip.open(target, "wt", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(COLUMNS)
    writer.writerows([rows[n][c] for c in COLUMNS] for n in keep)
print(target.name, len(keep), "lines")
