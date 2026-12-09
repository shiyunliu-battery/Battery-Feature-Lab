# GITT excerpt

`dlr_anode_gitt_excerpt.csv.gz` is cut from `N21700-BAK-CG50-DLR-anode-01-GITT-lithiation.csv` in
J. Mugisa, D. Kopljar, C. Schmitt, M. Philipp, M. Henle, B. Horstmann et al., *BAK CG50 full-cell and
electrode characterization*, Zenodo, https://doi.org/10.5281/zenodo.18772167, CC BY 4.0
(source MD5 `8f85429c037e9ba02d6aea814da81be0`).

It holds four columns (`Time_h`, `Line`, `U_V`, `I_A`) and a subset of the source lines, copied as they are:
from the start to the end of the rest after the sixth lithiation step, the first and last line of each programme
line and every tenth line between. `make_dlr_excerpt.py` recreates it from the source file.
