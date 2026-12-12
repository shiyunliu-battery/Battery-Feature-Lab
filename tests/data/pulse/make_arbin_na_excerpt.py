"""Cut the pulse test excerpt from the Arbin sodium-ion pulse file.

Source: Wang et al., Data for 10Ah sodium-ion batteries, Zenodo 10.5281/zenodo.13836819 (CC BY 4.0), archive
member ``1_Enhanced pulse test data/Pulse_data_temp35_bat3.CSV`` (SHA-256 a0ed2207...c657e). 10 Ah HiNa cell at
35 °C. The excerpt keeps five columns and data points 55400 to 57599: the rest before and the relaxation after two
5 s discharge pulses (-5 A and -12.5 A) near 80 % SOC. Lines are copied as they are.

    python make_arbin_na_excerpt.py path/to/Pulse_data_temp35_bat3.CSV
"""

import csv
import gzip
import sys
from pathlib import Path

FIRST, LAST = 55400, 57599
COLUMNS = ("Data Point", "Test Time (s)", "Step Time (s)", "Step Index", "Current (A)", "Voltage (V)")

with open(sys.argv[1], newline="", encoding="utf-8-sig") as stream:
    rows = [row for row in csv.DictReader(stream) if FIRST <= int(row["Data Point"]) <= LAST]
target = Path(__file__).with_name("arbin_na_pulse_excerpt.csv.gz")
with gzip.open(target, "wt", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(COLUMNS)
    writer.writerows([row[c] for c in COLUMNS] for row in rows)
print(target.name, len(rows), "lines")
