# Third-party notices

## DSSAT-CSM

Parts of Agri-JAX are translated from the source code of the DSSAT Cropping System Model
(DSSAT-CSM v4.8.6.0, https://github.com/DSSAT/dssat-csm-os) into JAX process functions. Each part is
listed with its directory here and its source directory in dssat-csm-os; every module names the
routines and lines it follows, and every coefficient DSSAT-CSM sets in its source code is declared
with its source location:

- the CERES-Maize phenology, growth and root routines and the CERES-Maize plant nitrogen (`MZ_NFACTO`,
  `MZ_NUPTAK`, the nitrogen terms of `MZ_GROSUB` and `MZ_ROOTS`) in
  `src/agrijax/processes/crop/ceres_maize/` (coefficients in `coefficients.py`, `n_coefficients.py`,
  `nfacto_coefficients.py`), from `Plant/CERES-Maize/`, `Plant/plant.for` and
  `Plant/Generic-Pest/PEST.for` (the pest-damage terms are not run: treatments with observed damage are
  refused);
- the soil-water balance `WATBAL` with its callees (`RNOFF`, `INFIL`, `SATFLO`, `UP_FLOW`,
  `SNOWFALL`, `MULCHWATER`) in `src/agrijax/processes/soil_water/bucket/`, from `Soil/SoilWater/` and
  `Soil/Mulch/`;
- the evapotranspiration of `SPAM` (`PET`, `TRANS`, the soil evaporation `SOILEV` / `ESR_SoilEvap`
  with the mulch evaporation) and the root water uptake `ROOTWU` in `src/agrijax/processes/pet/`,
  `src/agrijax/processes/soil_water/bucket_evap/` and `src/agrijax/processes/water_supply/`, from
  `SPAM/` and `Soil/Mulch/`;
- the soil temperature `STEMP` in `src/agrijax/processes/soil_heat/`, from `SPAM/STEMP.for`;
- the hourly weather `HMET` (with `SOLAR` and the daily weather of `WEATHR`) in
  `src/agrijax/forcing/`, from `Weather/`;
- the soil inorganic nitrogen `SoilNi` and its callees (`SoilNi_init`, `NFLUX`, `OXLAYER`, `EQUIL2`,
  the nitrification, the urea hydrolysis, `Denit_Ceres` and `diffusiv`) in
  `src/agrijax/processes/solutes/`, from `Soil/Inorganic_N/` and `Soil/GHG/`;
- the CERES soil organic matter `SoilOrg` and its initialisation `SoilOrg_init` in
  `src/agrijax/processes/soil_om/`, from `Soil/CERES_OrganicMatter/`, and the residue and fertiliser
  placement of `OM_Place` / `FertType_mod` in `src/agrijax/sites/` and `src/agrijax/io/dssat/`, from
  `Management/`;
- the daily soil properties `SOILDYN` in `src/agrijax/processes/soil_dyn/` and
  `src/agrijax/sites/dssat_soil_props.py`, from `Soil/SoilUtilities/`;
- the input readers that follow DSSAT's fixed formats (experiment, soil, weather, cultivar and
  standard data files, `DSSAT48.INP`) in `src/agrijax/io/dssat/`, from `InputModule/`, `Weather/`,
  `Management/` and `Utilities/`.

DSSAT-CSM is distributed under the BSD 3-Clause licence reproduced below.

DSSAT's data files are not part of the package: Agri-JAX reads them from a local DSSAT installation
or fetches them from the dssat-csm-os v4.8.6.0 archive, checked against pinned SHA-256 digests. The
test fixtures under `tests/fixtures/dssat/` hold a few DSSAT-CSM data files and excerpts under
the same licence (`tests/fixtures/dssat/LICENSE-DSSAT.txt`): `MZCER048.CUL`, `MZCER048.ECO` and
`MZCER048.SPE` unchanged, seven rows of `FERCH048.SDA`, three rows of `MZCER048.PST` (renumbered),
and the simulated columns of the `dscsm048` runs of the maize examples; each fixture directory's
README names its files. The example experiments, weather and soil files of dssat-csm-data are not
redistributed.

```
https://opensource.org/licenses/BSD-3-Clause
Copyright (c) 2021, DSSAT Foundation
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, 
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this 
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, 
   this list of conditions and the following disclaimer in the documentation 
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors 
   may be used to endorse or promote products derived from this software 
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND 
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED 
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE 
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE 
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL 
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR 
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER 
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, 
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE 
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
