# Fixtures of the nitrogen day

Written for `tests/unit/test_day_dssat486_n.py` and `tests/unit/test_missing_inputs_refused.py` (the
pest switch of the nitrogen day and its refusals), in the DSSAT-CSM v4.8.6.0 formats.

* `NTST9101.PST`: a pest coefficient file in the columns `IPPARM` reads
  (`Plant/Generic-Pest/IPPARM.for`): number, then the five-character `PID`. Its title line is
  synthetic; its three rows are the rows 03 (`PLMD`), 04 (`PLAD`) and 11 (`NWPD`) of
  `Data/Pest/MZCER048.PST` of DSSAT-CSM v4.8.6.0 ([dssat-csm-os](https://github.com/DSSAT/dssat-csm-os)),
  renumbered 01-03 and otherwise unchanged, under the BSD-3-Clause licence reproduced in
  `../LICENSE-DSSAT.txt` (Copyright (c) 2021, DSSAT Foundation).
* `NTST9101.MZT` (synthetic): a time-series file (FILET) of two treatments: treatment 1 observes the
  pest column `PLAD` (leaf area destroyed) after planting, treatment 2 only a non-pest column (`HWAD`)
  and the pest column missing (`-99`).
* `NTST9102.MZT` (synthetic): a time-series file without any pest column.
