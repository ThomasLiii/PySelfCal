# The Python API

A run is configured in Python: settings objects that are checked when they are built, a field
that holds the data, and actions that run on it. A run is a script or a notebook; the actions
lower the objects onto the run engine. TOML run configs are no longer run
([Migrating from TOML](migrating-from-toml.md)).

## In one screen

```python
import selfcal as sc

camera = sc.Camera((64, 64), chunks=(4, 4), dq_ext=2, tag="Sim")            # what took the data
field = sc.Field("quickstart_output/quickstart", camera, pixel_scale=10.0)   # one data set and its folder

if __name__ == "__main__":                 # worker processes import this file again: declarations only above
    field.reproject("quickstart_output/exposures/sim_*.fits", method="interp", padding=8)
    result = field.calibrate(sc.continuum(smooth=0.1), jobs=sc.Job("All"))   # one job: every chunk
    print(result)
```

- **Settings are checked when built.** A misspelt keyword names the closest setting
  (`sc.Fit(iteratons=100)` asks "did you mean 'iterations'?"), a value of the wrong type or
  outside its choices says what is expected, and rules across settings are checked
  (`sc.Coadd(clip=2.0, std=False)` is refused: the clip needs the std map). Objects are
  immutable: `recipe.replace(name="v2")` makes a checked copy. `repr` prints the Python that
  rebuilds an object.
- **Every action plans first.** `field.plan(recipe, jobs=...)` (and every action, before it
  starts) builds the instrument's geometry with the model's chunk maps on it, checks the model and
  the jobs against them, finds the frames and the
  existing products, and imports every function the run sends to the worker processes in a fresh
  worker. It takes seconds and computes nothing; `print(field.plan(...))` shows what would run.
- **Every action leaves a record**: `<field>/records/<action>_<time>_<pid>.json` (the resolved
  settings, what they lowered to, the code version, the products, the outcome); a script's console
  output goes to `<field>/logs/<script>_<time>_<pid>.log`.
- **A product is reused only when it was made by the same inputs**: every product carries a sidecar
  with what made it, and an existing product made by other inputs is refused (see
  [Products, records and reruns](#products-records-and-reruns)).

## The pieces

| object | what it is |
| --- | --- |
| `sc.Camera`, `sc.SPHEREx`, `sc.Euclid`, an `sc.Instrument` subclass | the instrument |
| `sc.Field(path, instrument, pixel_scale, compute=)` | one data set: `path` holds `ref.fits`, `reprojected/`, `calibration/`, `mosaic/`, `logs/`, `records/` |
| `field.reproject`, `.calibrate`, `.mosaic`, `.plan`, `.result` | the actions |
| `sc.Model(sky=, offsets=, ...)`, `sc.continuum()`, `sc.spectral()`, `sc.two_block()` | the model |
| `sc.ChunkMap(fn, tag=, **params)` in `sc.Model(chunk_maps=)`; `sc.Job(name, window=, strict=)` | the partitions of the detector the offsets live on; one solve and the chunks it covers |
| `sc.Recipe(model, fit=sc.Fit(), coadd=sc.Coadd(), numerics=sc.Numerics(), name=)` | everything that decides the numbers |
| `sc.Compute(scratch, workers=, ...)` | the machine (never changes a byte) |
| `sc.Tiles`, `sc.Passes` | big fields: tiling, the N-pass solve |
| `sc.Snapshots` | long solves: the solution every k iterations, as a cal file |
| `sc.Fit(method=, vectors=)` | the solver (CGLS by default) and the precision of its vectors |
| `sc.Fit(deflate=sc.Deflate(...))` | slow large scales: solve the smooth sky patterns directly |
| `sc.Fit(min_observations=2)`, `sc.Offsets(min_observations=2)` | leave out of the solve the sky pixels, or a term's offsets, a single observation covers |
| `sc.Fit(window_edge='inside')` | keep in the solve only the observations whose bilinear sampling lies wholly inside the job's window, so the solve reads no detector pixel outside it (default `'partial'`: also those straddling its edge, at the share of their sampling inside) |
| `sc.Fit(chi_squared=False)` | leave out of the cal the chi-squared of the solution per sky pixel (`sky_chi2`: the sum of the squared weighted residuals of the pixel's observations), which every calibration writes by default, for about one iteration's time |
| `sc.Result` | the products, with readers |

### Instruments

```python
nep = sc.Field(f"{OUTPUTS}/SPHEREx_NEP_2026W17_D3_6p2arcsec", sc.SPHEREx(3), 6.2)   # SPHEREx detector 3
edfn = sc.Field(f"{OUTPUTS}/EDFN_Y_1p5arcsec", sc.Euclid(band="Y"), 1.5)            # Euclid NISP, Y band
cam = sc.Field("quickstart_output/quickstart", sc.Camera((64, 64), chunks=(4, 4)), 10.0)
```

An instrument is what took the data: how its exposures are read, its detector and the detector's
per-pixel maps. `sc.SPHEREx(d)` is one SPHEREx detector, with its band-centre and band-width maps
and its LVF arc fit (`calib_dir=` and `lvf_dir=` choose their directories); `sc.Euclid` reads the 16
detectors of a NISP exposure; `sc.Camera` is a single-detector FITS imager, and takes a custom
exposure `reader`, per-pixel `detector_maps` and per-frame `headers` as data variables. Another
telescope is a subclass of `sc.Instrument` ([A new telescope](#a-new-telescope)).
`instrument.geometry(oversample)` is an instrument's detector geometry (its shape and its per-pixel
maps), without any data.

### Chunk maps and jobs

The chunk maps, the partitions of the detector that the offset terms live on, are part of the
model:

```python
from selfcal.instruments.camera import grid_chunks

def amplifiers(geometry, n):                          # n strips side by side, one per amplifier
    return sc.Chunks.rectangles(geometry.shape, (1, n), axes=("all", "amp"))

MODEL = sc.Model(chunk_maps={"grid": sc.ChunkMap(grid_chunks, tag="Chunks8x8", chunks=(8, 8)),   # primary
                             "amps": sc.ChunkMap(amplifiers, n=4)},
                 offsets=[sc.Offsets(smooth=0.1, exclude=sc.Poly(0)),       # on the primary map
                          sc.Offsets("amps", on="amps", exclude=sc.Poly(0)),
                          sc.Offsets("scalar", on="detector")])
```

- **A chunk map**, `sc.ChunkMap(fn, tag=, **params)`: `fn(geometry, **params)` returns the partition,
  an `sc.Chunks`: `det`, the chunk id of every detector pixel (`-1`: no chunk), and `axes`, the named
  coordinates of its chunk grid ([`ChunkAxes`][selfcal.models.offset_structure.ChunkAxes]);
  `sc.Chunks.rectangles(shape, chunks, axes=)` cuts the detector into rectangles. The run engine
  evaluates every map on the instrument's detector geometry and names it after its key. `fn` must
  be importable by the worker processes, like every function of a run.
- **The primary map** is the first: the map of an offset term that names none, the map the jobs
  name their chunks on, and the one whose `tag` joins the product names after the instrument's,
  `cal_<instrument tag>_<map tag>_<job>_<recipe name>.h5`.
- **A model that names no maps** gets the instrument's defaults (`instrument.default_chunk_maps()`):
  `sc.Camera`'s `grid` of `chunks` rectangles (tag `Chunks<ny>x<nx>`), `sc.Euclid`'s grid, stripes and
  tilted stripes. `sc.SPHEREx` has none: a SPHEREx model names its own (below).
- **A job**, `sc.Job(name, window=, strict=)`, is one solve, with its own cal file and mosaic: a `name`
  (part of every product name) and the chunks of the primary map it covers. `window` is a range of
  chunk indices per chunk axis (`{"col": range(0, 4)}`; an axis it does not name takes every value),
  `strict` the chunks whose pixels the coadd keeps (default: the window's). A window wider than its
  strict set overlaps the neighbouring jobs, for stitching. `sc.Job("All")` is every chunk: the one
  job of a camera run; a Euclid run names its job after the band, `sc.Job("Y")`.
- **Every action names its jobs**: `jobs=` (one job or several) is required by `plan`, `calibrate`,
  `mosaic`, `adopt`, `submit` and `result`. The plan checks each job against the primary map: the
  axes it names exist, and its ranges lie inside them.

**SPHEREx.** The partitions of a SPHEREx detector, its jobs and its model terms are choices of the
recipes, built from the API in `selfcal_scripts/spherex/` (`chunks.py`, `jobs.py`, `terms.py`):

```python
from selfcal_scripts.spherex import jobs
from selfcal_scripts.recipes.spherex import maps

MAPS = maps(num_sub=10, num_ch=17, num_col=1)          # the arcs: 17 channels of 10 subchannels, 1 column
RECIPE = sc.Recipe(sc.continuum(smooth=0.1).replace(chunk_maps=MAPS), name="v1")
nep.calibrate(RECIPE, jobs=jobs.channel(9))                         # one map: channel 9
nep.calibrate(RECIPE, jobs=jobs.channels(1, 17))                    # 17 maps, the frames staged once
nep.calibrate(RECIPE, jobs=jobs.group(16, 17))                      # one map over two channels
nep.calibrate(RECIPE, jobs=jobs.window("Aromatic"))                 # a preset window of subchannels
```

- `chunks.subchannels(geometry, num_sub, num_ch, num_col)` cuts the LVF arcs into `num_ch` channels of
  `num_sub` subchannels and into `num_col` columns: the axes `subchannel` (the spectral axis) and
  `column`, chunk id `subchannel · num_col + column`, `num_sub · num_ch + 2` subchannels (the first
  and the last lie beyond the band's edges). `chunks.subchannel_map(num_sub, num_ch, num_col)` is it
  as an `sc.ChunkMap`, tagged `NumSub<s>_NumCh<c>_NumCol<k>`. `chunks.detector_columns` (one chunk per
  detector column) and `chunks.readouts` (one per readout channel) are other partitions.
- `maps(num_sub, num_ch, num_col)` (`selfcal_scripts/recipes/spherex.py`) is the pair the recipes
  name: the arcs (`subchannel`, primary) and the detector columns (`detector_column`);
  `on_maps(recipe, num_sub, num_ch, num_col)` is a recipe on another partition.
- `jobs.channel(c)` is channel `c`, counted from 1 (job `Ch<c>`): its window the channel's
  subchannels padded by one on each side, its strict set the channel's own. `jobs.channels(first,
  last)` (or a list) makes one job per channel; `jobs.group(16, 17)` one job over consecutive
  channels (`Ch16-17`); `jobs.window(name, range(lo, hi))` a window of subchannels solved and kept as
  given, or a preset by its name (`jobs.WINDOWS`: `Aromatic`, `Aliphatic`). `channel`, `channels`
  and `group` take `num_sub=` (default 10), which must be the map's, and `num_ch=`, the map's channels:
  given, the padding stops at the band's edges, so the first and the last channel solve neither
  subchannel 0 nor `num_sub * num_ch + 1`, which lie beyond them (`jobs.solved_subchannels`).

### The model

```python
def above_80(temperature, t0=80.0):              # reads the data variable `temperature`
    return temperature - t0

def gradient(det_x, det_y):                      # two basis functions over the detector
    return [(det_x - 32) / 64, (det_y - 24) / 48]

MODEL = sc.Model(sky=[sc.Sky(damping=1e-4)],
                 offsets=[sc.Offsets("thermal", per="all", times=above_80, exclude=sc.Poly(0)),
                          sc.Offsets("gradient", on="detector", basis=gradient, n=2),
                          sc.Offsets("scalar", on="detector")],       # one constant per frame
                 variables={"temperature": sc.Header("TEMP")})
```

- `sc.Sky(name, times=, damping=)`: a sky map times a known function of data variables
  (`times`; none: a constant sky). `damping` pulls the map toward zero, weighted by coverage
  (default none: 0).
- `sc.Offsets(name, on=, per=, ...)`: an offset per chunk of the chunk map `on` (default the
  primary map; `"detector"`: the whole detector), shared by `per` (`"frame"`, `"all"`, or a
  frame variable such as `"detector"`), optionally times one function (`times=`) or `n` basis
  functions (`basis=`, `n=`; an offset that is a polynomial in a coordinate is a basis of that
  coordinate's polynomials, `n = degree + 1`). Priors: `smooth` along `smooth_along` (default the
  map's own axes), `damping`. A hard constraint, `exclude=sc.Poly(k, along=axis)`: the term carries no
  polynomial of degree ≤ `k` along the axis (per group of frames), imposed exactly in the solver,
  with no row and no weight; `exclude=sc.Poly(0)` needs no `along` (no constant over all of a
  group's chunks). A per-frame scalar is the term `sc.Offsets("scalar", on="detector")`: one chunk, one
  value per frame. `exclude=sc.SkySignature(k)` keeps a per-frame term from taking up the smooth sky
  fields (the polynomials of degree 1 to `k`, or `'all'` of the deflation's patterns but the
  constant); it needs `sc.Fit(deflate=...)`. `exclude=sc.Overlap("a", "b")` keeps a term from making
  any detector pattern that the offset terms `a` and `b` can make with the same coefficients in every
  frame (`weights="information"`: measured with each offset's information, so offsets the data barely
  see cannot carry the constraint for the others). `min_observations=2`: the term's offsets a single observation sees leave the solve (value 0),
  as `sc.Fit(min_observations=)` does for sky pixels. The cal holds a term shared by groups of frames
  once per group, with each frame's group (the readers expand it per frame)
  ([What the data cannot tell apart](concepts.md#what-the-data-cannot-tell-apart)).
- **Functions** are Python functions of data variables: their parameters without defaults name
  the variables they read. `sc.Function(np.cos, of="phase")` says it explicitly, and binds
  parameters (`sc.Function(above_80, t0=70.0)`). Built-in shapes: `sc.template(file)`,
  `sc.gaussian(center, sigma=)` (or `width=`, a data variable such as `"bandwidth"`),
  `sc.linear(center, halfwidth)`.
- **Data variables** beyond the built-in coordinates and the instrument's maps:
  `sc.Header(key)`, `sc.PerFrame(fn)`, `sc.DetectorMap(array | file | fn)`, `sc.SkyMap(...)`,
  `sc.SolvedSky(cal)`, `sc.Layer()`, `sc.Derived(fn, of=)`, `sc.FrameFunction(fn)`.
- **Priors**: `sc.priors.frame_smoothness(term, variable)`, `sc.priors.sky_smoothness(term)`,
  `sc.priors.toward(term, variable)`, or your own function wrapped in `sc.Prior(fn, terms)`.
- **Presets**: `sc.continuum(smooth=0.1)`, `sc.spectral(lines, smooth=None)`,
  `sc.two_block(second, along)`; `terms.line("aromatic", damping=5e-3)` (the SPHEREx model side, below)
  is a sky term with a shipped line template. `sc.continuum` and `sc.spectral` end their offset terms with the
  per-frame scalar; `sc.two_block` has none. A preset is a plain function that returns a `Model`;
  a calibration variant of your own is one too, or the `Model` itself.
- **The model side of an instrument is not the instrument.** What is intrinsic to a telescope (its
  exposure format, calibration maps, the LVF fit, shipped data) lives in `selfcal.instruments.<name>`;
  the chunk maps, the jobs and the terms a recipe applies to it are choices and live with the
  recipes: the SPHEREx ones in `selfcal_scripts/spherex/` (the chunk maps and jobs
  [above](#chunk-maps-and-jobs); in `terms.py`, `terms.frame_slope()`, a per-frame gradient along
  detector x per subchannel; `terms.spectral_offsets(subchannels)`, a per-frame offset continuous
  across the job's subchannels from hat functions of the position across the LVF arcs, read through
  the variable the model registers as `sc.DetectorMap(terms.arc_position)`; `terms.line(name)`, a sky
  term times a shipped line template; `terms.pah_3p29()`, the Gaussian of the 3.29 µm feature, its
  width the band width in quadrature with the feature's own). In every such call a data variable
  appears only inside an `of=`; a function's parameter names are never variable names.

### The recipe

```python
from selfcal.models.variables import identity
from selfcal_scripts.recipes.spherex import maps
from selfcal_scripts.spherex import terms as T

FINAL = sc.Recipe(
    sc.Model(chunk_maps=maps(num_ch=17, num_col=1),           # the LVF arcs (primary), the detector columns
             sky=[sc.Sky(damping=0.0)],                       # a constant sky, undamped
             offsets=[sc.Offsets(on="subchannel"),            # per frame, a constant per subchannel
                      T.frame_slope(exclude=sc.SkySignature("all")),   # and a gradient along x per subchannel
                      sc.Offsets("columns", on="detector_column", per="all",   # a constant per detector
                                 exclude=sc.Poly(1))],                         # column, shared by all frames
             variables={"variance": sc.Layer()},              # the frames' stored variance
             weight=sc.Variance(identity, of="variance")),    # inverse-variance weights
    fit=sc.Fit(600, clip=None, ignore_flags=[], tolerance=0.0, deflate=sc.Deflate(4),
               stop=sc.Stop(chi2=sc.ChiSquaredRule(0.1, window=50, every=10)),
               min_observations=2),                           # sky pixels one observation covers: not solved
    coadd=sc.Coadd(clip=2.0, std=True, ignore_flags=[21], instrument_maps=False),
    numerics=sc.Numerics(30, batch=40),
    name="subch_varweight_columns_final")                     # the products' suffix

SUBCHANNEL = sc.ChunkGroups.along("subchannel")              # chunks grouped by subchannel
BY_SUBCHANNEL = FINAL.replace(fit=FINAL.fit.replace(clip=sc.Clip(5.0, per=SUBCHANNEL)), name="subch_clip")
```

`FINAL` is `SUBCH_VARWEIGHT_COLUMNS_FINAL` of `selfcal_scripts/recipes/spherex.py`, spelled out.
A recipe can also be a function of the job: `continuous_final(channel)` there is this recipe for one
channel job, its per-frame subchannel constants replaced by `terms.spectral_offsets` of the job's
subchannels (a function continuous across the subchannels):
`nep.calibrate(continuous_final(9), jobs=jobs.channel(9, num_ch=17))`. `pixels_final(channel)`, the final channel recipe,
replaces its column constants with one constant per detector pixel shared by every frame
(`sc.Offsets("pixels", on="pixel", per="all", exclude=sc.Overlap("spectral", "xs_term", weights="information"),
min_observations=2)`), its deflation solving the per-frame terms' response alone
(`sc.Deflate(offsets=("spectral", "xs_term"))`). Both take their terms over the subchannels that
`jobs.channel(channel, num_ch=num_ch)` solves, within the band's edges.
`pixels_final_polynomial(detector, channel)` is `pixels_final` with the deflation's sky patterns the Legendre products of total degree at most `SKY_PATTERN_DEGREE[detector]`
(`sc.Deflate(n, basis="polynomial", total=True)`).

`sc.Fit` is the solve (iterations, the outlier clip, masks, weights, tolerance, solver, its
starting vector, per-frame hooks, the post-solve gauge `sc.Gauge` of a per-frame gradient model); `sc.Coadd` the
mosaic (`None`: no mosaic); `sc.Numerics` the summation
layout (threads and batch sizes). `Numerics` belongs to the recipe because it changes the last
bits of the products; its defaults are production's, so a recipe reproduces production on any
machine. A clip compares each observation with the robust spread of its group: its frame
(`per="frame"`, the default), its chunk (`per="chunk"`), or the chunk groups the run script
defines, `sc.ChunkGroups.along(axis)` (chunks with equal values of an axis of the primary chunk
map) or `sc.ChunkGroups.mapping(chunk_to_group)`. An observation belongs to the group of the chunk
that contributes most to it; along SPHEREx's spectral axis the groups are the subchannels, binned by
wavelength (the clip of the N-pass solve, whose passes group along that axis only).

**When the solve stops.** `sc.Fit(iterations=N, tolerance=t)` stops LSQR or LSMR at the first of
their tests: the residual or the least-squares gradient small enough for `t` (`atol = btol = t`;
`tolerance=(atol, btol)` sets them apart), the estimate of cond(A) above 1e8, or N iterations.
These tests read running estimates, and the weakest, largest-scale directions of a selfcal system
can keep converging long after they pass. **`sc.Fit(iterations=N, tolerance=0)` runs exactly N
iterations**: the tolerance tests and the condition-estimate stop are off (only machine precision
or an exact solution can end the solve earlier, and its record says so):

```python
fixed = recipe.replace(fit=sc.Fit(N, tolerance=0), name="fixed")   # any recipe: exactly N iterations
```

Every solve is recorded, whatever its tolerance: how it stopped and the solver's state at each
iteration (see [Records](#records)). Opt-in rules that may end a solve early, and checks of how it
converges, are in [Monitors and stop rules](#monitors-and-stop-rules).

### The machine

```python
ORCA = sc.Compute("/home/me/selfcal/cache", workers=48, coadd_workers=96)
field = sc.Field(path, sc.SPHEREx(3), 6.2, compute=ORCA)
```

`scratch` is fast local disk: frames are staged there (a verified copy into a directory the run
owns) and the solver and the coadd keep their intermediates there. Without it, frames are read
in place. Every action pins the BLAS and OpenMP threads to one per process before any worker
starts (the solver's thread pool is the parallelism).

`matrix` is how the solve keeps its matrix. `"stored"` (default) keeps its entries: 8 bytes each,
8 to 12 per observation. `"compact"` keeps the observations the rows are made from (the reference
pixel, the detector position, the weight: 16 bytes each) and makes the rows again at every pass,
with the build's arithmetic in compiled loops, so the products and the solution are the same bytes
as the stored matrix's for the same thread count: a matrix 4 to 6 times smaller for a slower pass
(the rows are computed instead of read). It needs the `numba` package (`pip install selfcal[compact]`),
holds data rows only (no per-frame adjacency rows) and asks that the model's functions read only the observation's
coordinates, the detector maps, the frame values, the sky maps and functions of them (not the
stored values, flag bits, layers or frame functions, which the build reads from the frame files).
With the table, `functions` says how the model's functions (the sky coefficients and the offset
bases at each observation) are served to the passes: `"computed"` (default) evaluates them at every
pass over a chunk of rows; `"stored"` evaluates them once, when the table is made, and keeps them
with it, 4 bytes per value and a basis that is mostly zero packed as (function, value) pairs: faster
passes for a larger table, the same values either way. Both are machine settings: a product's
fingerprint does not depend on them.

### Worker processes and functions

The pipeline's worker processes start fresh and import the run script again, so:

- the script's work goes under `if __name__ == "__main__":` (an action started outside it is
  refused);
- every function a run uses must be importable: defined with `def` at the top level of a module
  or of the run script; lambdas, nested functions and functions defined in a notebook cell are
  refused when the setting is built, with the fix (in a notebook: write the functions to a
  module, `%%writefile myfuncs.py`, and import them). A function of the run script is recorded as
  `<script stem>:<name>`.

### Big fields

```python
LINES = [terms.line(n, damping=5e-3) for n in ("aromatic", "aliphatic", "plateau")]
MODEL = sc.Model(chunk_maps=maps(num_ch=34, num_col=3), sky=[sc.Sky(), *LINES],
                 offsets=[terms.spectral_polynomial(range(200, 321), 2, on="detector_column")],
                 variables={"arc_position": sc.DetectorMap(terms.arc_position)})
MULTILINE = sc.Recipe(MODEL,
                      fit=sc.Fit(300, ignore_flags=[21], shot_noise_weights=True), coadd=None,
                      name="multiline3_SEP6")
result = sep.calibrate(MULTILINE, jobs=jobs.window("Multiline3", range(200, 321)),
                       tiles=sc.Tiles(boxes=SEP_BOXES),
                       passes=sc.Passes(5, sky_clip=sc.Clip(5.0, per=SUBCHANNEL),
                                        offset=sc.Refit(clip=sc.Clip(2.5, per=SUBCHANNEL))))
aromatic = result.sky("aromatic")               # from the last SKY pass
```

`sc.Tiles` solves the field tile by tile and stitches the tiles' skies; `sc.Passes` runs the
N-pass alternating solve (`order="offset_first"` by default; a schedule ending on an OFFSET pass
is refused unless `ends_on_offset=True`). `sc.Passes(2, order="sky_first")` is the joint solve
followed by one SKY pass: every pixel's sky terms solved in closed form with the joint solve's offsets
subtracted. The first pass can read other data-quality bits than the SKY pass
(`init_ignore_flags=`; the SKY and OFFSET passes read the fit's, `Fit(ignore_flags=)`), so the offsets
can be fitted on fewer pixels than the sky is made from: with `sc.Fit(ignore_flags=[21])` and
`sc.Passes(2, order="sky_first", init_ignore_flags=[])` the joint solve reads the pixels without any
flag and the SKY pass those and the ones flagged with bit 21 alone. An offset term tied across frames
(`exclude=sc.SkySignature(...)`) takes such a schedule and no OFFSET pass. The SKY and OFFSET passes
clip nothing unless given a clip (`sky_clip=`, `sc.Refit(clip=)`: a sigma or an `sc.Clip`); the first
pass has the fit's clip, or its own (`init_clip=`).

The first pass can also be an existing cal instead of a solve: `sc.Passes(2, order="sky_first",
init="cal_....h5")` makes the sky of the recipe's sky terms given that cal's offsets, on that cal's
frames, read in place from `frames=<directory>`. The recipe's sky model may differ from the one the cal was
solved with (a sky term added, for example), but its offset terms must be the ones the cal holds; the
plan checks the offsets (one row per frame of each term, the same chunk maps) and that every frame of
the cal is in the directory. A run with a given first pass has one job and no tiles, and takes no
`init_clip=` or `init_ignore_flags=`. Its pass products record the cal's identity and the recipe, so
either one changing makes them out of date.

### Results

`field.calibrate(...)` returns a `sc.Result`: `result.cal_paths`, `result.mosaic_paths`,
`result.final` (the cal holding the field's final sky), `result.sky(name)`,
`result.offsets(name)`, `result.cal()` / `result.mosaic()` (readers, in a `with` block),
`result.show()` (a mosaic with a colour bar), `result[job]`. `field.result(recipe, jobs=...)`
finds the products of an earlier run without running anything.

### Continuing a solve

```python
# recipe: any sc.Recipe; job: one of the field's jobs; N, M: iteration counts
first_n = recipe.replace(fit=sc.Fit(N, tolerance=0), name="first")       # exactly N iterations
first = field.calibrate(first_n, jobs=job)
more = field.calibrate(recipe.replace(fit=sc.Fit(M, tolerance=0), name="more"),
                       jobs=job, start=first)                            # M more iterations
```

`start=` starts each job's solve from the solution of an earlier cal instead of the default
start (`sc.Fit(seed=)`, [below](#the-solver)): a cal file, the `Result` of an earlier
calibration (each job from its cal), or `{job: cal}`. It continues a solve that has not
converged, or starts a variant (another fit, another clip) from an earlier solution. The cal must be a solution of the same system, or the
action is refused, saying what differs: the same frames in the same order, the same model (sky
terms, offset terms on the same chunk maps shared over the same groups of frames, the same basis
functions), the same reference grid and the same job (the plan checks most of it before the
solve is set up). A cal of an older layout that holds the per-frame scalar apart, in a dataset
`frame_scalar`, is refused too: its offsets miss each frame's level. Columns with data now that
the source left at zero start at zero; the log counts them. Plain calibrations only: `tiles=`
and `passes=` take no start. Give the continuation a name of its own: the
cal an action writes is never its start.

The start is part of the new cal's inputs: its fingerprint (see below) holds the start's
identity, and the cal's `solve` group records it (`start_from`, `start_identity`) with
`iterations_total`, the iterations of the solution across continuations (N + M above). A rerun
of the action's record starts from the same cal.

A continuation restarts the solver's Krylov space: LSQR and LSMR solve `A dx = b - A x0` from
`dx = 0`. So `M` more iterations after a solve of `N` are not one solve of `N + M` iterations: the
two differ (the search directions start again from the residual of the start), and the solver's
running estimates (‖A‖, cond(A), and LSQR's ‖x‖, which becomes ‖dx‖) start again too.

### Snapshots

```python
long = recipe.replace(fit=sc.Fit(700, tolerance=0), name="long")
result = field.calibrate(long, jobs=job, snapshots=sc.Snapshots(every=100, keep=3))
# calibration/snapshots/cal_<stem>_it0400.h5, _it0500.h5, _it0600.h5 (and the cal, at 700)
```

`snapshots=` writes each job's solution after every `every`-th iteration as a cal file,
`calibration/snapshots/<cal stem>_it<NNNN>.h5`, to watch a long solve converge and to keep a
usable state if it dies. `NNNN` is the cumulative iteration: a solve continued from a cal of N
iterations ([`start=`](#continuing-a-solve)) names its snapshots `_it<N + 100>`, `_it<N + 200>`,
... The iteration the solve stops at gets none (the cal holds it). `keep=m` keeps the last `m` (the solve
deletes its older ones as it goes; snapshots of earlier runs are never deleted); `keep=None` (the
default) keeps them all; `snapshots=100` is `sc.Snapshots(every=100)`.

A snapshot is a complete cal file, in the cal's schema, so whatever reads a cal reads it: the sky
terms with their coverage and Fisher information, the offsets, the chunk maps and the frame list.
Its sky and offset datasets are bit for bit those of a solve of exactly
that many iterations (`sc.Fit(iterations=400, tolerance=0)`). Its `solve` group says
`snapshot = True` and `iteration` (cumulative), with the solver's estimates at that iteration and
the system's identity:

```python
snap = "calibration/snapshots/cal_<stem>_it0400.h5"
field.mosaic(long.replace(name="at400"), jobs=job, cal=snap)                 # its own mosaic
more = field.calibrate(long.replace(fit=sc.Fit(300, tolerance=0), name="from400"),
                       jobs=job, start=snap)                                 # continue from it
from selfcal.io.calfile import CalFile
with CalFile(snap) as cal:                                                   # read it
    sky, it = cal.sky("continuum"), cal.solve["iteration"]
```

Snapshots do not change the solve: the cal is the same, byte for byte, with or without them.
They are an action's setting, not a recipe's: never part of a product's inputs (a cal made with
snapshots is current for the same recipe without them, and the other way round), recorded in the
action's record (`settings.snapshots`; per solve, `solves[].snapshots` lists the snapshots kept)
and replayed by a rerun. They are not products either: no sidecar, never reused or refused. A cal
that is current is reused without a solve and writes no snapshots (`overwrite=True` solves
again). Plain calibrations only: `tiles=` and `passes=` take none; `snapshots=None` or `False`
writes none.

Budget the disk: a snapshot is about as large as the cal. A 12k x 12k float32 sky map is ~600 MB
before compression. Writing one holds no second copy of the solution in memory (the sky maps go
out a band of HDF5 chunk rows at a time, a few hundred rows); the parts of the cal that do not
depend on the solution are written once, before the solve, and copied into each snapshot.
Snapshots are best effort: one that cannot be written (a full disk, or any other error) is logged
as an error, listed under `solves[].snapshots.failed` in the action's record, and skipped; the
solve goes on. When the template of these parts cannot be written, the solve writes no snapshots
(`failed` lists `["template", error]`) and goes on.

### Monitors and stop rules

```python
result = field.calibrate(long, jobs=job, monitor=sc.Monitor(every=10))
```

The weakest directions of a self-calibration system are usually its largest scales: a smooth sky
pattern that the offsets can nearly absorb (a near-null mode, such as a field-wide gradient)
barely changes the residual or the gradient while it moves. **Residual and gradient tests do not
see these directions**: they can pass while the large scales are still far from their
least-squares values. A monitor shows them; stop rules are opt-in, and every stop says which rule
fired and what it measured.

`monitor=` checks each solve at iterations 0, m, 2m, ... (`monitor=10` is
`sc.Monitor(every=10)`; `monitor=None` or `False`, none):

| `sc.Monitor(...)` | checks | cost per check |
| --- | --- | --- |
| `residual=True` | the true residual ‖b − A x‖, and the ratio of the solver's estimate (`r1norm`) to it | one product `A x` and one read of `b` |
| `gradient=False` | the true gradient ‖Aᵀ r‖, and the ratio of the estimate (`arnorm`) to it | one product `Aᵀ r` more |
| `large_scale=True` | each sky term's large-scale fit: the monomials of degree ≤ 2 (or the degree given) in the grid's coordinates scaled to [-1, 1] (1, x, y, x², xy, y²), fitted to the term's covered pixels on every `step`-th row and column (`step=None`: 4); its coefficients, the rms of the fitted surface without its mean, and the relative change of the surface since the previous check | a read of the sampled pixels |

The checks go to the solve's history file (`check_itn`, `check_iteration` counted across warm
starts, `true_residual`, `residual_ratio`, `true_gradient`, `gradient_ratio`,
`large_scale_coefficients`, `large_scale_change`, ...), one line each to the log, and the last to the
action's record. A ratio of estimate to truth away from 1 means the solver's recurrences drifted; a
large-scale change that is still large means the largest scales are still moving, whatever the
residual says. **Monitors do not change the solve**: the cal is the same, byte for byte, with or
without them; they are an action's setting like `snapshots=`, recorded in the action's record and
replayed by a rerun, never part of a product's inputs. Every calibration takes them (a tiled run
monitors each tile's solve). Monitor at the snapshots' period to have a check at each snapshot.

```python
with result.cal() as cal:
    h = np.load(cal.solve["history_file"])
plt.semilogy(h["check_itn"], h["large_scale_change"][:, 0])        # the first sky term
plt.plot(h["check_itn"], h["large_scale_coefficients"][:, 0, 1])    # its gradient along x
```

**Stop rules** are part of the fit, since they decide where the solve ends (and so its products'
inputs), and are off unless given:

```python
fit = sc.Fit(1000, tolerance=0, stop=sc.Stop(gradient=1e-3, large_scale=1e-3, min_iterations=40))
```

| rule | holds when | parameters |
| --- | --- | --- |
| `residual=sc.ResidualRule(below)` | ‖r‖ fell by less than `below` (relative) over the last `window` iterations | `window=10`; `every=None` (the estimate, every iteration) or `m` (the true residual every m iterations) |
| `gradient=sc.GradientRule(below)` | the largest ‖Aᵀ r‖ over the last `window` iterations is at most `below` times its value at the start of the solve | `window=10`; `every` as above |
| `large_scale=sc.LargeScaleRule(below)` | every sky term's large-scale fit changed by less than `below` (relative) at the last two checks | `every=10`, `degree=2`, `step=4` |
| `chi2=sc.ChiSquaredRule(sigma)` | the χ² the solve gained over the last `window` iterations is below `sigma`²: every quantity of the solution is within `sigma` standard deviations of its converged value (the scale-free rule; the noise variance per row from the residual, `|b − A x|² / (rows − unknowns)`, or `noise=` for a noise-free simulation) | `window=50`, `every=10` (the true residual), `noise=None` |
| `solver_tests=True` | one of the solver's own tests (LSQR's or LSMR's) holds: `"compatible"`, `"least_squares"`, `"condition"` (or the ones named) | the tolerances of `sc.Fit(tolerance=)` |

A number is the rule's `below` with its defaults (`gradient=1e-3` is `sc.GradientRule(1e-3)`, `chi2=0.1`
is `sc.ChiSquaredRule(0.1)`).
`combine="all"` (the default) stops when every rule given holds at the same iteration, `"any"` when
one does; `min_iterations` keeps every rule from ending the solve before that iteration. **With a
Stop, the solver's own tests stop the solve only as one of its rules** (`solver_tests`, refused
with `tolerance=0`, which turns them off): without it they are off, so `sc.Fit(tolerance=)` (the
solver's `atol` and `btol`) and the condition limit `conlim` are unused. The plan's `stop` line says
so, and so does the solve's record (`solver_tests`, below). The iteration limit stays the hard
cap, and machine precision still ends a solve. A rule that cannot hold before the iteration limit
(a `window` longer than `sc.Fit(iterations=)`, a large-scale rule whose two checks come after it,
`min_iterations` past it) is a note of the plan and a warning in the log, not an error. A rule on
true values checks at its own `every`, with or without a monitor; a monitor never feeds a rule, so
the stop depends on the recipe alone.

The large-scale rule normalises each sky term by its own large-scale amplitude (the rms of its
fitted surface) and takes the largest change over the terms. A term with little large-scale
content (a small rms, such as a weak line map) can so keep the relative change high while the terms
that matter have settled: combine the rule with the others accordingly (`combine=`), and read each
term's change in the history (`large_scale_change[:, j]` for term `j`) and in the stop record
(`stop_values`: the rule's `terms`).

A solve a rule ended stops with `istop = 8`. The cal's `solve` group and the action's record say
which rules ended it (`stop_rule`: `"gradient"`, `"residual, large_scale"`, or `"none"` when it ended
at its limit), where (`stop_iteration`), what each rule measured there (`stop_values`: its value,
threshold, window and where it was measured), the rules (`stop_policy`), and whether the solver's
own tests could stop it (`solver_tests`: the tests kept, or `"off: atol, btol and conlim unused
..."`); the log says it in words:

```text
Stopped by the gradient rule at iteration 120 (stop rules (and of: gradient rule; the solver's
tolerance tests off: atol, btol and conlim unused); istop 8).
  the gradient rule holds: the largest |A^T r| (the estimate arnorm) over the last 10 iterations to
  iteration 120, 3.1e-02, is 0.00096 of its value at the start, 3.2e+01 (the rule: at most 0.001).
```

The history file holds each rule's value at every iteration (`stop_residual`, `stop_gradient`,
`stop_large_scale`, `stop_solver_tests`; NaN where not evaluated) and `stop_holds`. Because residual
and gradient tests do not see the slowest large-scale directions, combine them with
`large_scale` (`combine="all"`) to stop only once the large scales have settled too; even then, an
iterative solver can rest on a plateau for a while before a slow mode moves, so prefer a strict
`below`, and read the history. A continuation (`start=`) starts its rules afresh.

The χ² rule is the one whose threshold needs no calibration: a fall of the χ² by `g` between two
iterates means the data prefer the later one by `g`, so once the remaining fall is below `sigma`²
no linear quantity of the map can still move by more than `sigma` of its error bar. On real data
the noise scale comes from the residual itself. Its gain over a window is a lower bound on what
remains (the plateau caveat above), which [deflation](#deflation) and the large-scale rule guard
against; and with [CGLS](#the-solver), which idles once converged, the iteration limit is a safe
cap, so the rule is an early exit rather than a safety device.

### The solver

```python
fit = sc.Fit(300, tolerance=0)                       # CGLS, the default
fit = sc.Fit(300, tolerance=0, method="lsqr", vectors="float64")
```

`sc.Fit(method=)` picks the iterative solver: `"cgls"` (the default), `"lsqr"` or `"lsmr"`. All three
take one product by the matrix and one by its transpose per iteration and, while a solve converges, give
the same iterates: the iterations a solve needs are set by the system (see [Deflation](#deflation)),
not by the solver. They differ in what they carry from one iteration to the next, which matters once a
solve has converged in floating point:

- **CGLS** carries its residual as a vector in the products' precision, recomputes it from the data
  every 50 iterations, and takes steps proportional to the gradient's size, so once converged it stays
  where it is. A CGLS solve can be given a generous iteration count: past convergence the extra
  iterations cost time, not accuracy. Its stopping tests are LSQR's on the same quantities, so
  `tolerance=` means the same; it has no estimate of the condition number, so the `"condition"` test
  and `conlim` never stop it.
- **LSQR** renormalises its vectors every iteration, so after convergence its steps are made of
  rounding noise; in float32, far past convergence, it can wander along the directions the data see
  least. It estimates the condition number and keeps every existing product reproducible
  (`method="lsqr"`).
- **LSMR** is LSQR's sibling that makes the gradient, rather than the residual, decrease monotonically.

`vectors=` sets the precision of the solver's own vectors (the iterate, the directions, the residual it
carries): `"float32"`, `"float64"`, or None for the method's own, which is float64 for CGLS (its residual in
the products' precision) and the products' precision (`float32=`) for LSQR and LSMR, as before.
`vectors="float64"` with the default `float32=True` keeps every vector in float64 on the float32 matrix, CGLS's
residual included, so the products are computed in float64 from the float32 matrix, which costs about one extra
pass over it per product; a deflation then keeps its vectors in float64. The matrix's float32 entries hold the
system's exact freedoms (gauges) only to their rounding, which float64 products resolve: a long solve with them
may move along those freedoms. The record of every solve says which method ran and in what precision.

`seed=` sets where the iterations start. `"separate"` (the default) puts every offset unknown at its
own least-squares fit to the data, as if every other unknown were zero (a chunk constant at the
weighted mean of its pixels), and the sky terms at zero; `"offsets"` fits each frame's offset
unknowns jointly, the sky at zero; `"zero"` starts everything at zero. The terms' hard constraints
(`exclude=`) are imposed on the start. A [continued solve](#continuing-a-solve) starts from its cal
instead.

### Deflation

```python
fit = sc.Fit(300, tolerance=0, deflate=sc.Deflate(4))
```

The slowest part of a solve is usually the sky's largest scales (see
[Monitors and stop rules](#monitors-and-stop-rules)): every frame's offsets absorb almost all of a
pattern much larger than a frame, so the data see it weakly and an iterative solver resolves it
last. How slowly depends on the offset model: the more of a smooth pattern the offsets can absorb,
the slower (a per-chunk slope in x absorbs field-wide gradients almost entirely, and its planes and
quadratics take thousands of iterations); and on the field: the larger, the more such patterns.

With `deflate=`, the solve takes each sky term's smooth patterns, the products `f_a(x) f_b(y)` for
`a, b = 0 ... order` over the bounding box of the term's covered pixels (`basis="cosine"`, the
default: `cos(π a u)` with `u` from 0 to 1 across the box; `"polynomial"`: Legendre polynomials),
plus the polynomials of degree at most 2, and pairs each one with **the offsets that absorb it
best**, computed from the system itself, whatever the offset model (constants, slopes, other bases,
per-frame scalars, templates, grouped offsets). It solves the least squares along these pairs
exactly at the start and runs the iterations on the rest of the unknowns only. The solution is the
same least-squares solution, gauge included; the iterations it takes are fewer when those patterns
are what is slow, and the same otherwise.

| `sc.Deflate(...)` | what it sets |
| --- | --- |
| `order=4` | patterns per axis: `(order + 1)²` products per sky term (25 at 4), plus the polynomials of degree ≤ 2 the basis does not contain |
| `basis="cosine"` | `"cosine"` or `"polynomial"` |
| `terms=None` | the sky terms to deflate (None: all) |
| `storage=None` | the precision of the deflation's vectors: None, the products' (float32 with `float32=True`); `"float64"` always; `"float32"` needs float32 products |
| `direct=True` | `False`: only the patterns' offset responses are made, for a term with `exclude=sc.SkySignature(...)`; nothing is solved directly and no vector is stored, the iterations run on every unknown (the same solution in more iterations; for a system whose pattern vectors would not fit in memory) |

Read it with three facts in mind:

- **The deflated patterns arrive at their least-squares values at once.** Where the data barely
  constrain a pattern, its least-squares value is what the data say, however large, while a plain
  solve stopped early would still be near its start. The record says how weakly the data see the
  patterns (`nullness_min`, `nullness_median`: `|B z| / |B F|`, the residual of a pattern with its
  offsets over that of the pattern alone; small means nearly invisible).
- **Gauges stay where a plain solve leaves them.** A direction the data cannot see at all (the sky's
  mean against the frames' levels; a plane or quadratic the offsets absorb exactly) is recognised and
  left out. A higher-degree pattern absorbed exactly, possible only on a flat geometry with offsets
  of that degree, would be in the space only in part: deflate it whole (`basis="polynomial"` of at
  least its degree).
- **Fewer iterations to converge means converging sooner** in a fixed-length solve
  (`tolerance=0`): what an iterative solver does after its precision is reached applies sooner too.
  A stop rule ends the solve when it has converged.

The cost: two float64 passes over the matrix with all the patterns at the start (one pass is about
one iteration's products), one at the end and one per snapshot; memory of `2 × 4 × patterns` bytes
per covered unknown with float32 products (`2 × 8` with float64), and four passes over it per
iteration, six with LSQR (threaded). The solve's record keeps a
summary, `deflation` (the patterns and the directions solved directly, the gauges left out, the
`nullness`, the residual removed at the start, the size of the final re-solve), and its setup time
`deflation_s` (in the action's record only); the log says how much of the residual the directions
solved directly took at the start. Snapshots and monitors see the solution itself. The solver's estimates are those of the
deflated problem: `r1norm` and `arnorm` are still the full system's residual and gradient, `anorm`,
`acond` and `xnorm` those of the deflated operator and iterate. Deflation needs an undamped fit
(`sc.Fit(damp=0)`) and is part of the fit's inputs.

## Products, records and reruns

### A product is reused only when it was made by the same inputs

Every product an action writes (a cal file, a tile cal, a stitched cal, an N-pass product, a
mosaic) is written under a temporary name and renamed when complete, then gets a sidecar,
`<product>.json`, holding its *inputs*: the settings and files that decided its bytes.

| product | inputs |
| --- | --- |
| cal | the instrument, the reference grid (`ref.fits`, by content), the job, the model (template and map files by content), the fit (the N-pass first pass: with its clip), the solve's `Numerics`, the frames (by name); a [continued solve](#continuing-a-solve)'s start (by fingerprint, or by content without a sidecar) |
| tile cal | the same, plus the tile's box and how frames were assigned to it |
| stitched cal | its tile cals (by fingerprint) |
| N-pass product | the first pass (by fingerprint), the pass number and type, the pass settings |
| mosaic | its cal (by fingerprint), the reference grid, the model, the `Coadd`, the coadd's `Numerics`, the frames |

`Compute` never enters: it leaves the products byte-identical. Two things do not enter either: the
frames' contents (a frame reprojected again under the same name counts as the same frame) and the
code (a record names its version; a product made by older code is current if its inputs are). A
setting added in a later version enters only when it differs from its default, so the products
made before it stay current ([Settings and fingerprints](../developer/settings.md)). Before an
action starts, its plan compares each product that already exists with what it would make: a
product with the same inputs is reused (two recipes that share a first pass share its products); one made by other inputs is
refused, with the differences:

```text
ConfigError: cal_Detector3_..._Ch17_damp0p1.h5 exists but was made with different inputs
(fit.iterations: 50 -> 100). Give the recipe its own name (recipe.replace(name=...)), or pass
overwrite=True to make it again
```

A product written again after its sidecar (its size or modification time no longer the ones
recorded: another program wrote it, say) is refused, and so is a product without a sidecar (made
before records existed, by a TOML run of an earlier version, or interrupted before its sidecar).
`field.adopt(recipe, jobs=...)` checks such products against the recipe (their frames, sky terms
and offset maps, and that what each is made from is current or adopted too) and writes their
sidecars. What a product does not show, the fit's and the coadd's settings, is taken on trust:
adopt a product only with the recipe that made it, such as `NUMCOL3` of
`selfcal_scripts/recipes/spherex.py` (34 channels, 3 columns) for the NumCol3 maps its TOML
production made:

```python
nep.adopt(NUMCOL3, jobs=jobs.channels(1, 34))   # the TOML production's maps: NUMCOL3 made them
```

`print(field.plan(...))` lists every product and whether it would be made or reused.

### Records

Each action writes `<field>/records/<action>_<time>_<pid>.json`: the settings with every default
resolved, the run specification they lowered to (`lowered`), the code version (commit, branch,
modified files), package versions, the environment knobs in effect, the products, the wall time and
the outcome.
A script's console output (its own and its workers') goes to one log per process,
`<field>/logs/<script>_<time>_<pid>.log`, which starts with the script's text; each action adds a
line naming its record.

A calibration's record also lists its `solves`, one entry per solve (a job, or a tile of a tiled
run): the cal it made (`cal`, `job`, `tile`) and how the solve ran, the same values as the cal
file's `solve` group (`selfcal.io.calfile.CalFile(cal).solve`; `result.cal()` opens a plain run's cal):

| key | content |
| --- | --- |
| `method`, `iterations`, `iterations_total`, `iteration_limit` | the solver; the iterations it ran, the cumulative count of the solution (the same unless the solve continued another's, [`start=`](#continuing-a-solve): then the source's total plus these; -1 when the source's is unknown), `Fit(iterations=)` |
| `istop`, `stop_reason` | the solver's stop code and its meaning: 1-2 the tolerance tests, 3 the condition estimate, 4-6 machine precision, 7 the iteration limit, 8 a [stop rule](#monitors-and-stop-rules) |
| `r1norm`, `r2norm`, `arnorm`, `anorm`, `acond`, `xnorm` | the solver's final estimates of ‖b − A x‖ (without and with the damping term), ‖Aᵀ r‖, ‖A‖, cond(A) and ‖x‖ |
| `true_residual`, `bnorm` | ‖b − A x‖ and ‖b‖, computed once at the end with one product, in float64: an estimate drifting from the true residual shows here. LSQR overwrites `b`, so its copy is parked on disk in the run's scratch area (`sc.Compute(scratch=)`, else `<field>/scratch/`) for the solve, never in memory; when it cannot be (a full or unwritable disk), both are NaN and the log says why (the solve goes on) |
| `atol`, `btol`, `conlim`, `damp` | what the solver ran with (`conlim = 0`: `Fit(tolerance=0)`) |
| `rows`, `columns` | the system's shape (the active columns) |
| `wall_s` | the solver's wall time (in the record only: the cal file stays byte-identical from run to run) |
| `history_file` | `<field>/records/<cal stem>_history.npz`: the solver's state at every iteration |
| `system`, `system_identity` | the identity of the system solved: its frames in order, reference grid, sky and offset terms, columns and job (JSON), and its sha256; a later [start](#continuing-a-solve) from this cal is checked against it |
| `start_from`, `start_identity` | a continued solve only: the cal it started from, and that cal's identity (`fingerprint:...`, its sidecar's, or `sha256:...`, its bytes) |
| `stop_rule`, `stop_iteration`, `stop_values`, `stop_policy`, `solver_tests` | a solve with [stop rules](#monitors-and-stop-rules) only: the rules that ended it (or `"none"`), the iteration they were judged at last, each rule's state there, the rules (in the cal as JSON text, here as objects), and the solver's tests that could stop it (`"off: atol, btol and conlim unused ..."` without `solver_tests`) |
| `monitor` | a [monitored](#monitors-and-stop-rules) solve only, in the record only: `every`, `residual`, `gradient`, `large_scale` (the degree), `step`, the number of checks, and the last check (`itn`, `true_residual`, `true_gradient`, `large_scale_change` per sky term) |
| `snapshots` | a solve with [snapshots](#snapshots) only, in the record only: `every`, `keep`, `directory`, the snapshots kept (`written`), how many were deleted (`removed`), and any that could not be written (`failed`: `[iteration, error]`, or `["template", error]` when none could) |

The history file holds one array per column, row 0 the starting vector: `itn`, `r1norm`, `r2norm`,
`arnorm`, `anorm`, `acond`, `xnorm`, `test1` (‖r‖ / ‖b‖), `test2` (‖Aᵀ r‖ / (‖A‖ ‖r‖)) and
`elapsed_s` (a monitored solve, or one with stop rules, adds its checks and the rules' values:
[Monitors and stop rules](#monitors-and-stop-rules)). The solver computes them anyway, so recording
them costs nothing:

```python
import numpy as np, matplotlib.pyplot as plt
with result.cal() as cal:
    h = np.load(cal.solve["history_file"])
plt.semilogy(h["itn"], h["r1norm"]); plt.semilogy(h["itn"], h["arnorm"])
```

`sc.rerun("records/calibrate_....json")` (or `selfcal rerun RECORD`) runs the action again with the
recorded settings, warning when the code differs or when the frames it finds are not the ones the
record ran on; `overwrite=True` makes its products again (a reprojection: its frames). Its own
record names the original script.
`sc.compare(a, b)` (or `selfcal compare A B`) says whether two products are byte-identical, hold
equal values, or differ, by how much, and, from their sidecars, why.

### Running detached

`field.submit(recipe, jobs=...)` plans the run (all checks, seconds), then starts it in its own
session, so it survives the terminal; it returns the request file and the console log's path.
The run is the request's rerun: every function it uses must be importable.

### Functions from a notebook

A function defined in a notebook cell cannot be imported by the worker processes. Write it to a
module (`%%writefile myfuncs.py`, then `from myfuncs import ratio`), or wrap it:
`sc.Sky("line", times=sc.by_value(ratio))` sends the function by value (needs `cloudpickle`) and
keeps its source in the record; such a run cannot be submitted or rerun.

### Expert knobs

`sc.Compute(tuning=sc.Tuning(...))` sets the library's byte-neutral `SELFCAL_*` knobs for an
action (the worker start method, the parallel scatter, matrix block sizes, the vector threads, the
coadd's flush stripes, spill thresholds); each left at None defers to its environment variable.
The transpose product's thread count changes the last bits, so it lives in the recipe:
`sc.Numerics(rmatvec_threads=...)` (None: the solver's threads, capped by a 16 GB buffer).
`sc.Numerics(gradient='recurrence')` lets CGLS carry its gradient along from the transpose product of the matvec's
own result instead of recomputing it from the residual: on the observation table (`sc.Compute(matrix='compact')`)
that product comes from the matvec's pass, so an iteration makes the rows once instead of twice (once more when the
gradient's norm grows, where it is recomputed from the residual). The two forms agree within rounding; the option is
off by default. `sc.Numerics(row_order='sky')` regroups the table's rows into blocks by
ranges of reference pixels, each range's rows in frame order: the transpose product's threads then each own whole
blocks and sum their pixels' sky columns in place, so only the offset columns need a private buffer per thread. The
same rows in another order, so the sums round differently; off by default, and refused without the table.
`sc.Numerics(row_vectors=False)` (with `gradient='recurrence'`, `row_order='sky'` and `sc.Compute(scratch=)`) keeps
no vector of one value per observation after the build, for solves too large for them: the right-hand side stays on
the scratch disk, `A p` and the residual are made a piece of rows at a time, and where the recurrence recomputes the
gradient from its residual this form makes `b - A x` again, so an iteration costs about what the default's does; the
iterates agree with the recurrence's to the rounding. The chi-squared per sky pixel (`sky_chi2`) is made a piece of
rows at a time too. Refused with `sc.Fit(vectors='float64')` on float32 products, which makes the products in float64
from a residual of one value per observation.

### The command line

```bash
selfcal run my_run.py            # run a script with the BLAS/OpenMP threads pinned before numpy loads
selfcal plan my_run.py           # print its plan: each product made, reused or refused (nothing is run)
selfcal adopt my_run.py          # record products made without a sidecar as the script's (each is checked)
selfcal convert run.toml         # write run.py from an old TOML run config (unchecked: read its notes)
selfcal rerun RECORD.json        # run an action again from its record
selfcal compare A.h5 B.h5        # byte-identical, equal values, or different and why
```

`plan` and `adopt` read a run script's top level: `FIELD` (or `FIELDS`, a list, for a campaign),
`RECIPE`, and `RUN`, the keyword arguments of `calibrate` (`jobs=`, `tiles=`, `passes=`, ...);
the script runs `FIELD.calibrate(RECIPE, **RUN)` under its `__main__` guard. A reprojection script
defines `REPROJECT` (the arguments of `field.reproject`) instead of `RECIPE` and `RUN`.
`selfcal_scripts/runs/` holds the production run scripts, built from the shared recipes and fields
of `selfcal_scripts/recipes/`, and `selfcal_scripts/run.sh` runs one (`--dry-run`: the plan).

## A new telescope

Most cameras need no code (`sc.Camera(..., reader=read_mycam, detector_maps={"pix_angle": a},
headers={"hwp": "HWPANG"})`). Another telescope is a frozen-dataclass subclass of
`sc.Instrument` whose fields are its settings and which implements `geometry(oversample)`, its
detector:

```python
from dataclasses import dataclass

from selfcal.instruments.camera import grid_chunks

@dataclass(frozen=True, kw_only=True)
class Owl(sc.Instrument):                         # a 2048 x 2048 detector read by two amplifiers
    chunks: int = 8
    tag: str = "Owl"
    unit: str = "e-/s"

    def geometry(self, oversample):               # the detector: its shape and per-pixel maps
        return sc.Geometry((2048, 2048), oversample)

    def default_chunk_maps(self):                 # optional: the maps of a model that names none
        return {"grid": sc.ChunkMap(grid_chunks, tag=f"Chunks{self.chunks}x{self.chunks}",
                                    chunks=(self.chunks, self.chunks)),
                "amps": sc.ChunkMap(amplifiers, n=2)}     # amplifiers(): see Chunk maps and jobs
```

It may also override `layout()` (how raw exposure files are read), `job_geometry()` and
`frame_variables()`, and define the optional hooks (`aux_coadds`, `finalize_mosaic`). A chunk map
other than rectangles is a function that returns `sc.Chunks(det, sc.ChunkAxes.row_major(...),
adjacency_axes=(...))` (the axes a term's `smooth` follows unless it gives `smooth_along`); how the
mosaic draws its offsets travels with it (`renderers=`, `render=`). The engine receives the object itself and
calls it only through this contract, which the built-in instruments implement too
(`selfcal/instruments/camera.py`, `spherex/settings.py`, `euclid/settings.py`); there is no
registry. See [Bring your own telescope](../bring_your_own_telescope.md) for the instrument
contract in full.

## From a TOML config

TOML run configs are no longer run. `selfcal convert x.toml` writes `x.py`, a run script of the
same run, without checking it against the TOML; products a TOML run made are refused until they
are adopted (`selfcal adopt x.py`, or `field.adopt(recipe, ...)`).
[Migrating from TOML](migrating-from-toml.md) says what the converter writes, where each TOML key
and mode went, and which options were removed.
