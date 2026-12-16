# Nitrogen calibration fixtures

Small synthetic files for the data-free tests of the nitrogen day's free-run builder and of
`calibrate(nitrogen="ceres")` (`tests/unit/test_ceres_n_free_run.py`,
`tests/unit/test_calibrate_nitrogen_scope.py`). Every file is written for these tests in the DSSAT file
layouts, with made-up values; none is a DSSAT example or reference output.

* `NCAL9001.MZX`: one maize experiment (cultivar IB0035 of the committed `../MZCER048.CUL`), two
  treatments on one field, soil, planting and irrigation: treatment 1 fertilised twice (`FE001`, incorporated),
  treatment 2 unfertilised; both irrigated twice in the season and with the previous crop's residue
  incorporated at the start (`ICRES` with `ICRIP = 100`; an applied residue, an `MR` level, is refused by
  the native water side). `NITRO = Y`, `MESEV = R`, harvest at maturity.
* `NCAL9001.WTH`: one season of daily weather (1 March to 30 November 1990) with a complete header
  (`LAT`, `TAV`, `AMP`, `REFHT`, `WNDHT`).
* `NCAL.SOL`: the soil profile `NC00000001` with the nitrogen columns (`SLOC`, `SLNI`, `SLHW`, `SCEC`);
  the tests copy it as `SOIL.SOL` beside the FileX, where `dscsm048`'s lookup finds it.
* `FERCH_NCAL.SDA`: one fertiliser material in the `FERCH048.SDA` layout.
* `RESCH_NCAL.SDA`: one residue type (crop `MZ`) in the `RESCH048.SDA` layout.
