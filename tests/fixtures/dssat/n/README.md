# Nitrogen input fixtures

Small files for the data-free tests of the DSSAT-CSM nitrogen inputs
(`tests/unit/test_native_n.py`, `test_fert_place.py`, `test_soil_n_inputs.py`).

* `NTST9001.MZX`, `NTEST.SOL`, `RESCH_TEST.SDA` are synthetic: written for these tests in the DSSAT
  file layouts, with made-up values (missing and out-of-range entries on purpose).
* `FERCH_TEST.SDA` holds the `@CDE` header and the rows FE001, FE004, FE005, FE027, FE201, FE202 and
  FE203 copied unchanged from `Data/StandardData/FERCH048.SDA` of DSSAT-CSM v4.8.6.0
  ([dssat-csm-os](https://github.com/DSSAT/dssat-csm-os)), under the BSD-3-Clause licence reproduced
  in `../LICENSE-DSSAT.txt` (Copyright (c) 2021, DSSAT Foundation).
* `NTEST_NOOC.SOL` is synthetic as well: two profiles without an `SLOC` column (one also without `SLCL`
  and `SLSI`), for SOILDYN's texture estimate of organic carbon (`tests/unit/test_native_n.py`).
