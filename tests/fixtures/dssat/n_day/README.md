# Fixtures of the nitrogen day (synthetic)

Written for `tests/unit/test_day_dssat486_n.py` (the pest switch of the nitrogen day): synthetic
files in the DSSAT-CSM v4.8.6.0 formats, no data copied from a DSSAT distribution.

* `NTST9101.PST`: a pest coefficient file with three pest identifiers in the columns `IPPARM`
  reads (`Plant/Generic-Pest/IPPARM.for`): number, then the five-character `PID`.
* `NTST9101.MZT`: a time-series file (FILET) of two treatments: treatment 1 observes the pest
  column `PLAD` (leaf area destroyed) after planting, treatment 2 only a non-pest column (`HWAD`)
  and the pest column missing (`-99`).
* `NTST9102.MZT`: a time-series file without any pest column.
