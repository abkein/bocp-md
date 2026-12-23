# BOCP molecular dynamics

C++23 molecular dynamics for ions in a reflecting sphere with a uniform neutralizing background, based on the BOCP model
in [bocp.tex](bocp.tex). MPI distributes exact Coulomb pair evaluations across nodes; OpenMP distributes them across
threads. The `bocp` driver writes scalar diagnostics and optional BP5 trajectories. The `bocp-analyze` utility
computes whole-system observables, radial distributions and concentric-sphere pressures from saved frames and writes
one HDF5 file. The two programs live in `src/driver/` and `src/analyzer/`. They share state, observables, schema
types, validation helpers and MPI startup in `src/common/`.

## Physical model

All quantities use the article's Coulomb units: ion mass, charge, and ion-sphere radius are one. The background and wall
have radius $R = N^{1/3}$, and the target temperature is $T = 1/\Gamma$. Forces are

$$
\mathbf{F}_i = \sum_{j \ne i} \frac{\mathbf{r}_i - \mathbf{r}_j}{\left|\mathbf{r}_i - \mathbf{r}_j\right|^3} - \mathbf{r}_i.
$$

There are no periodic images, Ewald sums, force cutoffs, softened interactions, or speed resets. Every unordered pair is
evaluated once per force calculation, with equal and opposite contributions.

Positions use either uniform random placement (`--init uniform`, the default) or a BCC lattice (`--init bcc`);
velocities start Maxwellian at the requested temperature. The code neither removes center-of-mass velocity nor enforces
the initial kinetic temperature exactly. Thus temperature is calculated using all $3N$ velocity degrees of freedom.
Uniform placement rejects candidates closer than `--min-distance` to any previously placed ion (default $0.1r_s$). A
cell grid searches nearby ions. Each ion gets at most `--max-tries MAXTRY` proposals (default 10,000); failure reports
the ion and attempt limit and aborts the MPI run. Candidates are sampled uniformly within the sphere. This sequential
rejection process introduces an initial exclusion correlation; `--min-distance 0` restores independent samples. The
exclusion affects initialization only, not forces.

BCC uses the nominal spacing $a=(8\pi/3)^{1/3}$, with two ions per conventional cubic cell. At zero displacement, a
body-center ion lies at the sphere center. `--bcc-dx`, `--bcc-dy`, and `--bcc-dz` specify translations in units of $a$,
each in $[0,1)$, and default to zero. The two sublattices are $a(\mathbf{k}+\mathbf{d})$ and
$a(\mathbf{k}+\mathbf{d}+(1/2,1/2,1/2))$ for integer $\mathbf{k}$.

For BCC, `--particles` sets the initial spherical cut radius. The program counts all sites inside that sphere,
recomputes $R=N^{1/3}$ from the count, and repeats the cut until the count and radius agree. It never rescales the
lattice or removes individual sites from a shell to force a requested count. Empty cuts, the MPI particle limit, and
failure to converge within 10,000 cuts produce errors. The final count and radius determine the wall, neutralizing
background, forces, and energy normalizations on every rank. Output records `requested_particles`, actual `particles`,
offsets, spacing, and `bcc_iterations`. Changing the displacement can change the final count.

Production uses velocity Verlet: half kick, reflected drift, new forces, half kick. During drift, the line–sphere
intersection locates the collision and the normal velocity is reversed. The remaining flight is advanced inside the
sphere. Repeated bounces are evaluated using the circular geometry of spherical billiards, avoiding a potentially long
collision loop. An exactly tangent surface start uses the limiting great-circle trajectory. Only roundoff-sized
excursions are projected back onto the boundary; a materially invalid state terminates the job.

For equilibration, two exact Ornstein–Uhlenbeck velocity updates surround each Verlet step. Noise uses
[Philox4x32-10](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf) with counters containing particle
and update indices, followed by the Box–Muller transform. The generator is checked against published Random123 test
vectors. For update duration $h = dt/2$, each velocity component becomes

```text
v <- exp(-friction*h)*v + sqrt(T*(-expm1(-2*friction*h)))*normal(0,1).
```

The thermostat is disabled at the production boundary, without velocity rescaling. Production temperature can differ
from $1/\Gamma$, especially after insufficient equilibration. Finite-step energy error remains and must be checked by
timestep refinement. Smooth, collision-free trajectories are second order; hard-wall encounters need separate
convergence checks.

The article's shifted wall, reflection after overshoot, high-speed resets, and thermostat during sampling are not
reproduced. This implementation follows the selected conservative variant of its physical model. Matching published
equilibrium results requires equilibration, timestep, statistical, and finite-size studies beyond the included
regression tests.

## Build and test

Choose a Nix package. Both install `bocp` and `bocp-analyze` and run the test suite.

```sh
nix build .#bocp       # Standard Release build
nix build .#bocp-pgo   # GCC Release build with profile-guided optimization
```

The PGO package trains on generated data during the build. It runs a force benchmark, sparse and dense MD, three
pressure grids, a combined pressure and radial analysis, and both Irving–Kirkwood algorithms. Nine sequential
launches use one MPI rank and two OpenMP threads. GCC collects counters with atomic updates and uses them in the
final build. For a Nix overlay or a direct
`callPackage` consumer, select the same package with `bocp.override { enablePgo = true; }`.

The optional Nix argument `arch` sets `NIX_CFLAGS_COMPILE=-march=<arch>` for the whole build. For Fisher's EPYC 7301,
the following command targets Zen 1 in both PGO passes. The build host must be able to run the resulting instructions
for training and tests.

```sh
nix build --impure --expr '(builtins.getFlake (toString ./.)).packages.x86_64-linux.bocp-pgo.override { arch = "znver1"; }'
```

For development, choose a persistent build directory and enter the development shell.

```sh
nix develop
build_dir=/home/kein/codex-files/bocp-md/build
cmake -S . -B "${build_dir}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${build_dir}" --parallel 4
ctest --test-dir "${build_dir}" --output-on-failure
```

To build with PGO directly, use GCC and keep the same build directory, compiler, and target flags for both passes.
The training target refreshes the counters in `pgo-data/` and writes its generated trajectories in `pgo-training/`
under that build directory.

```sh
build_dir=/home/kein/codex-files/bocp-md/build-pgo
cmake -S . -B "${build_dir}" -DCMAKE_BUILD_TYPE=Release -DBOCP_PGO_MODE=generate
cmake --build "${build_dir}" --parallel 4 --target train-pgo
cmake -S . -B "${build_dir}" -DBOCP_PGO_MODE=use
cmake --build "${build_dir}" --parallel 4
ctest --test-dir "${build_dir}" --output-on-failure
```

For a direct build, load CMake, a C++23 compiler, MPI, OpenMP, nlohmann/json,
[argparse 3.2](https://github.com/p-ranav/argparse), ADIOS2 with BP5 C++ support and HDF5 with the `hdf5` pkg-config
module. Use a compatible HDF5 library for ADIOS2 and the analyzer. Only rank zero writes HDF5. The tests use Python
3.10+ and h5py. Select the MPI compiler wrapper with `-DCMAKE_CXX_COMPILER=mpicxx` if needed. Run both the training and
the installed executables with their matching MPI installation. The core requests `MPI_THREAD_FUNNELED`.

Release builds enable interprocedural optimization (IPO/LTO) when the toolchain supports it. By default both Nix
variants use the toolchain's target architecture, strict floating point and checked force-kernel MPI calls. On x86 with
GCC, standard Release builds prefer 256-bit vectors for force evaluation where the target ISA permits them. PGO uses
GCC's own width selection in both passes. On four Fisher EPYC 7301 nodes with 100,000 ions, the December 2026 study
measured 0.229 s per force evaluation with the wider IPO build and 0.161 s with default-width IPO plus PGO.

| CMake setting          | Nix argument    | Default         | Effect                                                       |
| ---------------------- | --------------- | --------------- | ------------------------------------------------------------ |
| `BOCP_PGO_MODE`        | `enablePgo`     | `off` / `false` | Train with `generate`, then build with `use`                 |
| `BOCP_FORCE_TILE_SIZE` | `forceTileSize` | 256             | Force tile side length in ions                               |
| `BOCP_FAST`            | `fastMath`      | OFF / false     | Enable `-ffast-math` and skip intermediate finiteness checks |

Fast math permits reassociation, which affects compensated sums. The run JSON records the compiler's effective
`fast_math` setting.

Tests cover independent force and energy references, finite-difference gradients, internal-force cancellation, harmonic
and Coulomb integration, wall geometry and time reversal, Langevin statistics, initialization statistics, invalid
inputs, output protection, and agreement across one to three ranks and one to three threads. Runs include partial tiles
and ranks with no assigned pairs. Test artifacts are retained under the build directory's `test-runs/`.
`uniform_initialization` checks minimum separation, MAXTRY failure, and 300,000-ion placement. `bcc_convergence`
checks 26 combinations of count and displacement, including 300,000 ions, against an independent lattice-site count.
It also verifies unchanged spacing, containment, the displaced central ion, and one-iteration stability of the result.

## Run a small simulation

Inside `nix develop`:

```sh
mkdir -p /home/kein/codex-files/bocp-md/runs
OMP_NUM_THREADS=2 mpiexec -n 2 --bind-to none \
        /home/kein/codex-files/bocp-md/build/bocp \
        --particles 512 --gamma 10 --dt 0.001 \
        --equil-steps 1000 --steps 2000 --sample-every 100 \
        --seed 1 --output /home/kein/codex-files/bocp-md/runs/example.csv
```

This is a usage example, not an established equilibration or accuracy prescription. Specify `--equil-steps 0` for
immediate NVE dynamics. The default friction is `0.09`; `--friction 0` disables its effect. `--threads` overrides the
OpenMP runtime's thread count. Particle count, coupling, timestep, equilibration length, and production length are
required for simulations. `bocp --help` lists all options.

The output directory must already exist. Existing outputs require `--overwrite` except for fresh input JSON as described
below. Each output file or dataset is reserved individually. Use separate output paths for concurrent jobs. Errors
terminate the MPI job; partial output may remain. The executable does not resume interrupted work.

To initialize a shifted BCC sphere, add `--init bcc --bcc-dx 0.125 --bcc-dy 0.25 --bcc-dz 0.375`.
The reported actual particle count may differ from `--particles`; minimum-distance and MAXTRY options apply only to
uniform initialization.

## Driver parameters and output

The driver writes a CSV and a JSON run record. Enable trajectory dumps to save the state for offline analysis.

### Running from JSON

The driver reads `bocp.json` in the working directory if present. Use `--metadata PATH` to select a different,
required input file. Explicit CLI options take priority over JSON, then built-in defaults apply. Rank zero reads
the file and distributes the settings. Paths are relative to the working directory.

Save this example as `bocp.json` in a fresh directory and run `bocp`.

```json
{
  "id": "fluid-01",
  "particles": 512,
  "gamma_target": 10,
  "dt": 0.001,
  "equil_steps": 1000,
  "production_steps": 2000,
  "sample_every": 100,
  "dump_every": 100,
  "seed": 1
}
```

This creates `bocp.csv` and `bocp.bp` and completes `bocp.json` in place. The metadata path always follows
the CSV path, replacing its extension with `.json`. For example, `--output runs/example.csv` produces
`runs/example.json`. A separate input file remains unchanged. To reuse a completed record for another simulation,
choose a new ID and new output paths, including the saved `dump_output` when dumping is enabled.

```sh
bocp --metadata bocp.json --id fluid-02 --gamma 12 --output second.csv --dump-output second.bp
```

A fresh file can omit `driver_run` or set it to `false`. After validation and output checks, the driver sets
`driver_run` to `true` before initialization. Further updates to this same record require `--overwrite`, even
after an interrupted run. Older records with `bocp_version` also receive this protection. The driver uses atomic
replacement for in-place updates. Only the CLI can authorize overwriting files.

Use JSON numbers for physical quantities, integers for counts and seeds, and Booleans for switches. Unknown
keys are rejected. The following input keys also appear in the completed metadata.

| Keys                                                                 | Meaning                                                                                                                                  |
| -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `particles`, `gamma_target`, `dt`, `equil_steps`, `production_steps` | Required simulation inputs corresponding to `--particles`, `--gamma`, `--dt`, `--equil-steps` and `--steps`                              |
| `id`                                                                 | Nonempty string, overridden by `--id`. Defaults to the decimal Unix time in seconds at program entry. Concurrent starts can share an ID. |
| `initialization`                                                     | `--init`, either `uniform` (default) or `bcc`                                                                                            |
| `min_distance`, `max_tries`                                          | Minimum separation and placement attempts per ion for uniform initialization                                                             |
| `bcc_dx`, `bcc_dy`, `bcc_dz`                                         | BCC offsets in cell units                                                                                                                |
| `seed`, `friction`, `sample_every`                                   | Unsigned 64-bit random seed, Langevin friction and CSV sampling stride                                                                   |
| `omp_threads_per_rank`                                               | `--threads`, defaults to the OpenMP runtime setting                                                                                      |
| `output`, `dump_output`                                              | CSV path (default `bocp.csv`) and BP5 directory (default CSV stem with `.bp`)                                                            |
| `dump_every`, `dump_equilibration`, `dump_async`                     | Positive dump stride, include equilibration and enable asynchronous writing. Omit the stride to disable dumps.                           |
| `benchmark`, `benchmark_repeats`                                     | Force-only mode and timed evaluations. Only `particles` is required for benchmarks.                                                      |

### Run metadata and BP5 attributes

The JSON contains the effective settings and the fields below. A completed BP5 trajectory carries these as scalar
attributes, except for `elapsed_seconds`, which becomes known after close. BP5 uses UTF-8 strings, uint8 flags
(0 or 1), uint64 counts and seed, uint32 schema versions and float64 real quantities. JSON uses native Booleans.
The driver regenerates derived fields on each run.

| Fields                                                               | Meaning                                                                                                                                                                   |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `trajectory_schema`, `bocp_version`                                  | Trajectory interface version (initially 1) and independent software version                                                                                               |
| `driver_run`, `start`                                                | Run marker and UTC program start in ISO 8601 format with microseconds                                                                                                     |
| `equilibration_start`, `production_start`, `production_end`          | Monotonic seconds since program start. End marks completion of the last integration step. Zero equilibration gives identical start offsets. Benchmarks omit these fields. |
| `requested_particles`, `particles`, `radius`                         | Requested count, actual count after initialization and wall radius. On replay `requested_particles` supplies the input count.                                             |
| `bcc_lattice_spacing`, `bcc_iterations`                              | Conventional cell spacing and number of spherical cuts (zero for uniform initialization)                                                                                  |
| `units`, `model`, `initialization_rng`, `system_pressure_definition` | Reduced units, interaction and wall model, random generators and pressure convention                                                                                      |
| `fast_math`, `mpi_ranks`, `force_tile_size`                          | Compiler math mode, rank count and force tile side in ions                                                                                                                |
| `scratch_bytes_per_rank`, `particle_state_bytes_per_rank`            | Force workspace and particle storage in bytes per rank                                                                                                                    |
| `elapsed_seconds`                                                    | Successful run time from initialization through output closure, in the final JSON only                                                                                    |

When dumps are disabled, the record contains `dump_every = 0` and an empty `dump_output`. Phase attributes become
available as the run progresses. The final BP5 frame carries `production_end`. The analyzer accepts legacy
`bocp_trajectory_version = 1` trajectories with their original subset of attributes.

### Driver CSV

Benchmark CSV columns are `evaluation` (one-based), `seconds` (maximum across ranks), `distinct_pairs`
($N(N-1)/2$) and `pairs_per_second` (aggregate rate). The untimed warmup has no row.

CSV files contain only a column header and data rows, without `#` comments or a footer. The main simulation CSV columns
are:

| Column                                | Definition                                                              |
| ------------------------------------- | ----------------------------------------------------------------------- |
| `phase`, `step`, `phase_step`, `time` | Phase name, global step, step within phase, and global time             |
| `temperature`                         | $2K/(3N)$                                                               |
| `kinetic_per_ion`                     | $K/N$                                                                   |
| `pair_per_ion`                        | $u_p = \dfrac{1}{N}\sum_{i<j} \dfrac{1}{\mathbf{r}_{ij}}$               |
| `background_per_ion`                  | $u_b = \dfrac{1}{2N}\sum_i^N\mathbf{r}_i^2 - \dfrac{3}{2}N^{2/3}$       |
| `background_self_per_ion`             | $u_c = \dfrac{3}{5}N^{2/3}$                                             |
| `electrostatic_per_ion`               | $u_p + u_b + u_c$                                                       |
| `total_per_ion`                       | $K/N + u_p + u_b + u_c$                                                 |
| `pressure`                            | Whole-system virial balance including the signed hard-wall impulse term |
| `elapsed_seconds`                     | Wall time since initialization began                                    |

Samples include the start and end of each phase plus every `--sample-every` steps within that phase. The phase boundary
appears twice, with identical physical state. Filter for `phase == production` when analyzing NVE results. Potential
energy is accumulated during the existing force evaluation, so sampling does not require another pair pass. Scalar
energy reductions use compensated accumulation between SIMD rows, threads, and MPI ranks.

The excess energies from the article can be reconstructed as $u_{p\mathrm{ex}} = u_p-u_c$ and
$u_{b\mathrm{ex}} = u_b+2u_c$. Use the offline analyzer below for radial profiles.

### Whole-system pressure

The main CSV reports the ionic virial balance in units of $\epsilon/r_s^3$ at every sample. With $V=4\pi R^3/3$,

$$
P(t) = p_0(t) - \frac{R}{3V\,\Delta t}\sum_{\mathrm{hits}} 2 v_n^{\mathrm{in}},
\qquad
p_0(t)=\frac{2K(t)+\sum_{i<j}1/r_{ij}(t)-\sum_i |\mathbf r_i(t)|^2}{3V}.
$$

Here $p_0(t)$ equals the outer entry of `/spheres/pressure`. Each reflection transfers
outward normal momentum $2v_n^{\mathrm{in}}$ to the wall in the simulation's unit-mass convention. The impulse
on the ion points inward, giving the negative sign. The sum includes all reflections since the previous sample
in the same phase, and $\Delta t$ is the actual simulated duration of that interval. At phase step zero the wall
term is zero by convention and `pressure` equals $p_0$.

In stationary NVE production the time average of this balance should approach zero. To check it, omit the
zero-duration initial production row and weight the remaining rows by their simulated interval lengths.
The internal term is sampled at the end of each interval, so the estimate also depends on the sampling cadence.

### Saving and analyzing trajectories

Add `--dump-every K` to a simulation to write an ADIOS2 BP5 dataset beside the CSV. This run saves a frame every 100
production steps.

```sh
bocp --particles 1000 --gamma 10 --dt 0.01 --equil-steps 1000 --steps 10000 \
    --sample-every 20 --dump-every 100 --output run.csv
mpiexec -n 4 bocp-analyze run.bp --radial-dr 0.05 --pressure-spheres 3
```

The dump stride is independent of the scalar sample interval. The trajectory contains production step zero,
every Kth production step, and the final state exactly once. Add `--dump-equilibration` to include initial and
intermediate equilibration frames. The shared boundary belongs to production. Set `--dump-output PATH` to choose
the BP dataset directory. Without a dump stride the driver writes only scalar output and metadata.

For dense dumps, `--dump-async` overlaps BP5 writes with the next integration step. Synchronous writes are the
default. In the Fisher every-step test, asynchronous writes reduced the 95th-percentile step from 1.406 to 1.192 s.
Full launch times through close were similar. Use the final JSON elapsed time when comparing the two modes.

Each frame has uint64 `step` (global) and `phase_step` (within phase), uint8 `phase` (0 for equilibration,
1 for production), and float64 `time` (global step times `dt`) and `cumulative_wall_impulse`.
The `position`, `velocity`, and conservative `force` arrays are float64 with shape `[3, particles]`, in x, y, z
component order with stable ion indices. Frames capture the completed integration step, including the final kick and
any thermostat update. Each frame costs about 72 bytes per ion before metadata. `cumulative_wall_impulse` measures
the total outward normal momentum delivered to the wall since the start of the run. Subtract the values at two
frames to obtain the impulse over their interval.

The analyzer reads production frames by default. Use inclusive `--first-step` and `--last-step` bounds to select a
window in global MD steps. `--include-equilibration` includes saved equilibration frames in whole-system observables and
radial profiles, including Irving–Kirkwood shells. MPI ranks process different frames and write results in increasing
step order.

### Whole-system observables at dump steps

```sh
bocp-analyze run.bp --whole-system
```

The `/whole_system` group in `run-analysis.h5` stores the phase step, simulation time, temperature,
six per-ion energies and whole-system pressure. Global steps and phases are at the file root. You can combine
`--whole-system` with radial profiles and `--pressure-spheres` in the same invocation.

All physical quantities come from the BP5 trajectory. The saved velocity gives the instantaneous
$T=\sum_i |\mathbf v_i|^2/(3N)$. Define $W=\sum_i\mathbf r_i\cdot\mathbf F_i$ using the saved conservative forces.
For Coulomb pairs the pair virial equals the pair energy, and the background force is $-\mathbf r_i$. This gives
$U_{\rm pair}=W+\sum_i|\mathbf r_i|^2$ in a single pass over the ions.

The whole-system pressure uses $(3NT+W-R\,\Delta J/\Delta t)/(3V)$, where $\Delta J$ is the increase in cumulative
outward wall impulse since the preceding dump in the same phase. The first row of a filtered window still uses that
preceding dump. At phase step zero the wall term is zero. Driver and analyzer pressures agree to roundoff when their
sampling intervals coincide. With different intervals, each averages wall impulses over its own interval. Inner-sphere
pressures use the local velocity sum from the same frame.

### Radial distributions

Each profile takes its own shell width in ion-sphere radii. For a plasma of radius 10, this command computes
all three profiles, matches the density bins to the pressure grid, and measures the core pair distribution out
to separation 3.

```bash
bocp-analyze run.bp --fp-dr 0.1 --fc-dr pressure --pressure-spheres 50 \
  --g-dr 0.05 --g-mode core --g-core-radius 8 --g-smax 3
```

Here every pair-distribution bin uses reference ions within radius 5 of the center. To examine the density before
choosing a core radius, use `--fc-bins S` for $S$ density shells on the pressure grid. To compute pressures alongside
the density, use `--fc-dr pressure --pressure-spheres S`. Both grids have edges $kR/S$ from the center to the wall.
Density and pressure both count an ion inside an interior sphere of radius $b$ when
$\mathbf r_i\cdot\mathbf r_i\le b^2$.

**Center and nearest-ion profiles.** `--fc-dr WIDTH` counts distances from the system center. `--fp-dr WIDTH`
selects the ion nearest the center in each frame (lowest ion index on a tie) and counts its neighbors, excluding
itself. This reproduces the paper's $f_p$. The sphere centered at the origin and extending to this ion contains no
other ions in its interior. That can depress $f_p$ at short distances even for independent ions. `--radial-dr WIDTH`
enables both profiles with a common width. Explicit profile settings override the shorthand.

For $f_p$ and $f_c$, the first shell includes zero and each shell $(a,b]$ includes its upper edge. A shell ends
exactly at $R$, shortening it when necessary. The $f_p$ shells resume at $R$ through the last occupied shell across
the selected frames. The normalized value is the mean shell count divided by $b^3-a^3$, with equal weight per frame.
Thus $\sum f_c(b^3-a^3)=N$ and $\sum f_p(b^3-a^3)=N-1$.

**Bulk pair distribution.** `--g-dr WIDTH` counts ordered pairs in shells $[a,b)$. The last shell ends at
`--g-smax LENGTH` and can be shorter than the requested width. A separation equal to that cutoff is excluded.
In the default `--g-mode border`, a reference ion at radius $d_i$ qualifies when $d_i+b\le R$. Its neighbors
may be anywhere in the plasma. The default cutoff is $R$. A smaller cutoff limits the neighbor search to the
separations of interest. This is the [border correction of Baddeley, Rubak and Turner, §7.4.3][border-correction].

In `--g-mode core`, specify `--g-smax` and optionally `--g-core-radius` (default $R$). Every bin uses the ions
with $d_i\le R_{\rm core}-s_{\max}$ in that frame. All counted neighbors then lie inside the chosen core.

For either mode, $M_{ab}$ counts every eligible reference, including those with zero neighbors. $C_{ab}$ counts its
neighbors in the bin, excluding itself. A pair contributes twice if both directions qualify. With
$\bar n=3/(4\pi)$, the normalized estimate pooled over the selected frames is

$$
g_{ab}=\frac{\sum_t C_{ab}(t)}{(b^3-a^3)\sum_t M_{ab}(t)}.
$$

### HDF5 analysis output

Each invocation writes one HDF5 file, `<stem>-analysis.h5`. The default stem is the input trajectory path without
its extension. `--output-prefix PATH` changes the stem and `--analysis-output PATH` sets the exact filename.
The parent directory must exist. `--overwrite` replaces the file with the current selection. The analyzer reads
only the BP5 trajectory. Earlier analyzer BP5, JSON and CSV files are left untouched.

The root attributes include `analysis_schema` (uint32, initially 1), the trajectory attributes, `frames`
(number of selected frames), `first_step` and `last_step` (inclusive requested uint64 bounds, default 0 and
$2^{64}-1$), and `include_equilibration` (uint8). The analysis and trajectory schemas evolve independently.
Legacy inputs retain `bocp_trajectory_version` and receive the corresponding `trajectory_schema`.

Let $F$ be the selected frame count, $S$ the number of spheres and $B$ the bin count of the particular profile.
Rows follow increasing global step order. Only requested groups appear.

| Dataset                                                                                       | Shape          | Type and contents                                                                   |
| --------------------------------------------------------------------------------------------- | -------------- | ----------------------------------------------------------------------------------- |
| `/step`, `/phase`                                                                             | `[F]`          | uint64 global steps and uint8 phase codes as in BP5                                 |
| `/whole_system/phase_step`, `/whole_system/time`                                              | `[F]`          | uint64 phase steps and float64 simulation times                                     |
| `/whole_system/temperature`, `/whole_system/pressure`, six `/whole_system/*_per_ion` datasets | `[F]`          | float64 quantities with the driver CSV names and definitions, sampled at dump steps |
| `/spheres/radii`                                                                              | `[S]`          | float64 radii from the wall inward                                                  |
| `/spheres/kinetic`, `/spheres/ion_background`                                                 | `[F,S]`        | float64 twice the enclosed kinetic energy and signed background virial              |
| `/spheres/ion_ion`, `/spheres/ion_ion_restricted`                                             | `[F,S]`        | float64 enclosed and restricted ion–ion virials                                     |
| `/spheres/pressure`, `/spheres/pressure_restricted`                                           | `[F,S]`        | float64 pressure estimates defined below                                            |
| `/ik/bin_edges`, `/ik/shell_volumes`                                                          | `[B+1]`, `[B]` | float64 shell boundaries from center to wall and exact shell volumes                |
| `/ik/kinetic_rr`, `/ik/kinetic_tt`                                                            | `[F,B]`        | float64 radial and mean tangential kinetic pressures                                |
| `/ik/pair_rr`, `/ik/pair_tt`                                                                  | `[F,B]`        | float64 radial and mean tangential pair pressures                                   |
| `/ik/pressure_rr`, `/ik/pressure_tt`                                                          | `[F,B]`        | float64 sums of the corresponding kinetic and pair pressures                        |
| `/f_p/counts`, `/f_c/counts`                                                                  | `[F,B]`        | uint64 shell counts                                                                 |
| `/g/cab`, `/g/mab`                                                                            | `[F,B]`        | uint64 ordered neighbor and eligible reference counts                               |
| `/g/cab_total`, `/g/mab_total`                                                                | `[B]`          | uint64 sums of the corresponding counts over frames                                 |
| `bin_edges` in `/f_p`, `/f_c`, `/g`                                                           | `[B+1]`        | float64 shell edges in increasing order                                             |
| `values` in `/f_p`, `/f_c`, `/g`                                                              | `[B]`          | float64 normalized estimates over all selected frames                               |

Each profile stores its nominal width as the float64 attribute `dr`. The `/g` group also records `mode`, `s_max` and,
for core mode, `core_radius`. Bins with no eligible references have NaN in `/g/values`. The cumulative `/spheres`
observables are production-only. Equilibration rows contain NaN for these fields, preserving alignment with `/step`. A
production sphere containing no ions has zero for all six observables.

For example, compare both pressure estimates and read the matched density profile.

```sh
bocp-analyze bocp.bp --whole-system --pressure-spheres 50 --fc-dr pressure --output-prefix comparison
```

```python
import h5py

with h5py.File("comparison-analysis.h5") as data:
    assert data.attrs["analysis_schema"] == 1
    production = data["phase"][:] == 1
    radii = data["spheres/radii"][:]
    enclosed = data["spheres/pressure"][production]
    restricted = data["spheres/pressure_restricted"][production]
    density = data["f_c/values"][:]
    print(radii, (restricted - enclosed).mean(axis=0))
```

[border-correction]: https://book.spatstat.org/sample-chapters/chapter07.pdf#page=17

### Irving–Kirkwood pressure in finite shells

Enable `--ik-shells B` to sample the radial pressure $P_{rr}$ and the mean of the two tangential normal pressures
$P_{tt}=(P_{\theta\theta}+P_{\phi\phi})/2$. These are volume averages over each shell, in the same pressure
units as `/spheres`. Both algorithms use positions and velocities from the existing trajectory. The default
`direct` method is the reference calculation. Select `accelerated` explicitly for dense grids.

```sh
bocp-analyze bocp.bp --ik-shells 50 --output-prefix direct
bocp-analyze bocp.bp --ik-shells 50 --ik-algorithm accelerated --output-prefix accelerated
```

You can combine either calculation with the other analysis flags. For example, this command writes all the requested
groups into `combined-analysis.h5`.

```sh
bocp-analyze bocp.bp --ik-shells 880 --ik-algorithm accelerated --fc-bins 880 \
  --pressure-spheres 880 --whole-system --output-prefix combined
```

The `/ik` group appears only with `--ik-shells`. Its attributes are `algorithm`, nominal width `dr` and,
for the accelerated algorithm, `chebyshev_terms`. Shells follow the same increasing edges $kR/B$ and inclusive
upper boundaries as `--fc-bins B`. `--include-equilibration` also computes IK values on saved equilibration
frames. The kinetic term assumes zero mean flow. Keep the two phases separate when averaging.

```python
import h5py

with h5py.File("combined-analysis.h5") as data:
    ik = data["ik"]
    production = data["phase"][:] == 1
    rr = ik["pressure_rr"][production]
    tt = ik["pressure_tt"][production]
    print(ik.attrs["algorithm"], (rr - tt).mean(axis=0))
```

**Definition.** We integrate the straight-line Irving–Kirkwood tensor using the local projections of
[Heyes et al., Eqs. 12–14](https://doi.org/10.1063/1.4862915). The background is an external body force.
The wall impulse contributes only to the whole-system balance. Each ion in the shell contributes $v_r^2$
and $(|\mathbf v|^2-v_r^2)/2$ to the radial and tangential kinetic numerators. An ion exactly at the origin
contributes $|\mathbf v|^2/3$ to each by an isotropic convention.

For an unordered pair of separation $L$, let $b$ be the perpendicular distance from the vessel center to the
line through the ions. Measure distance $s$ along the line from the point of closest approach. Split the segment
there if necessary, so $s$ increases outwards on each piece. For each interval $[a,c]$ lying in the shell, set

$$
D=c-a,\qquad H=b\left[\arctan(c/b)-\arctan(a/b)\right],\qquad H=0\ \text{at}\ b=0 .
$$

The local radial projection is $s^2/(b^2+s^2)$. Integration gives $(D-H)/L^2$ for the radial numerator and
$H/(2L^2)$ for the mean tangential numerator. Both pieces contribute when a segment traverses the shell twice.
An empty shell can therefore carry pair pressure. Divide each numerator by $4\pi(r_+^3-r_-^3)/3$.
The volume integral of `pressure_rr + 2 * pressure_tt` over all shells equals $2K+\sum_{i<j}1/L_{ij}$.

**Cost and accuracy.** The direct method integrates every intersected piece analytically. The accelerated method
keeps all pairs and integrates partial shells and the region near tangency directly. It groups lines by $b$ and uses
16-term Chebyshev interpolation of the smooth integrals for complete shells farther out. Differences of accumulated
moments at the start and end of each range avoid visiting each shell separately for every pair. The interpolation
adds approximation error. Use the direct method on selected frames to check sensitive differences. For 880 shells the
accelerated method uses about 25 MiB of extra workspace per OpenMP thread on each active MPI rank. For coarse grids
or few ions the direct method can be faster.

### Pressure in concentric spheres

Pass `--pressure-spheres S` to compute both estimates. Sphere $k$ has radius $r_k=R(S-k)/S$ for
$k=0,\ldots,S-1$, volume $V_k=4\pi r_k^3/3$ and membership $I_k=\{i:|\mathbf r_i|\le r_k\}$.
Index zero includes every confined ion. The matched density bins run in the opposite direction.

Both estimates use the same local terms, `kinetic` $A_k=\sum_{i\in I_k}|\mathbf v_i|^2$ and
`ion_background` $B_k=-\sum_{i\in I_k}|\mathbf r_i|^2$. Velocities are sampled after the final Verlet kick
without subtracting center-of-mass velocity. The two ion–ion terms are

$$
\begin{aligned}
C_k^{\rm enclosed} &= \sum_{\substack{i<j\\i,j\in I_k}}\frac{1}{r_{ij}},\\
C_k^{\rm restricted} &= \sum_{i\in I_k}\mathbf r_i\cdot\sum_{j\ne i}\mathbf F_{ij}
= \sum_{i\in I_k}\mathbf r_i\cdot\mathbf F_i - B_k .
\end{aligned}
$$

The saved conservative force $\mathbf F_i$ includes the background force $-\mathbf r_i$. The restricted
sum includes the force exerted by exterior ions on interior ions. Moving an exterior ion changes only the
restricted estimate for a fixed interior state. For an enclosed pair, antisymmetry of its two forces gives
a combined contribution $1/r_{ij}$ to both sums. The two estimates therefore agree at the wall.

The pressure datasets give, in units of $\epsilon/r_s^3$,

$$
p_k^{(a)}=\frac{A_k+C_k^{(a)}+B_k}{3V_k},
\qquad a\in\{\mathrm{enclosed},\mathrm{restricted}\}.
$$

Neither estimator includes the wall impulse in `/whole_system/pressure`. The analyzer accumulates saved force
moments by shell in one pass. For the enclosed interior terms it groups ions from the wall inward, evaluates
each eligible pair once and adds its energy to the smallest sphere containing both ions. Compensated sums
combine SIMD blocks of 128 pairs. Summing from smaller to larger spheres then gives every cumulative term.

## Four-node benchmarks

Fisher's medium nodes have 32 physical cores. The measured four-node MD layout uses four MPI ranks per node and eight
OpenMP threads per rank. With Slurm, request one hardware thread per core on the allocation and on the actual job step.
The following step uses Fisher's PMI2 launcher inside such a four-node allocation.

```sh
export OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close
srun --mpi=pmi2 --nodes=4 --ntasks=16 --ntasks-per-node=4 --cpus-per-task=8 --hint=nomultithread \
    bocp --particles 100000 --benchmark --output force.csv
```

The original Fisher step with `--cpu-bind=cores` placed 32 workers on 16 physical cores per node. Correcting placement
reduced the same binary's 100,000-ion force time from 0.377 to 0.250 s on four nodes. For pressure analysis, choose
the rank count with the frame count in mind. Each rank processes a complete frame at a time.

The following commands assume an allocation containing all four nodes, a shared executable path, and Open MPI. Its
[launch documentation](https://docs.open-mpi.org/en/v5.0.10/man-openmpi/man1/mpirun.1.html) describes process mapping,
binding, and environment export. Adapt the allocation mechanism to the site's scheduler.

One rank per node, 32 threads per rank:

```sh
export OMP_NUM_THREADS=32 OMP_PLACES=cores OMP_PROC_BIND=close
mpiexec -n 4 --map-by ppr:1:node:PE=32 --bind-to core --report-bindings \
        -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND \
        /shared/path/to/bocp --particles 300000 --benchmark \
        --benchmark-repeats 3 --output /shared/persistent/runs/n300000-r4-t32.csv
```

Four ranks per node, eight threads per rank:

```sh
export OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close
mpiexec -n 16 --map-by ppr:4:node:PE=8 --bind-to core --report-bindings \
        -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND \
        /shared/path/to/bocp --particles 300000 --benchmark \
        --benchmark-repeats 3 --output /shared/persistent/runs/n300000-r16-t8.csv
```

Repeat both with `--particles 700000` and new output filenames. Use the layout with the lower measured time; consider
one rank per NUMA domain as another candidate. Check `--report-bindings` to confirm threads have the intended cores.
Never carry the Nix tests' shared-memory-only MPI settings into a multi-node job.

Benchmark mode evaluates a fixed configuration using the selected initialization. It performs one untimed
force-and-energy warmup followed by force-only evaluations. CSV rows report the maximum elapsed evaluation time across
ranks, distinct-pair count, and aggregate distinct pairs per second. Timing includes thread-buffer merging, validity
checks, background forces, and MPI communication, but excludes integration and sampling. Measure a short simulation as
well before projecting full run cost.

There are 44,999,850,000 distinct pairs for 300,000 ions and 244,999,650,000 for 700,000 ions, per timestep. Work is
quadratic, with one new force evaluation per Verlet step after initialization. No cluster throughput is assumed by the
program.

Positions, velocities, and forces are replicated on each rank. The triangular pair matrix defaults to 256-by-256 tiles.
For sustained 10,000-ion runs, a 128-wide build improved load balance on four Fisher nodes and reduced force time from
3.40 to 3.12 ms. At 100,000 ions the timing ranges overlapped. Tiles are assigned cyclically across ranks and statically
across threads. Each thread has a private force buffer; the merged forces are summed with `MPI_Allreduce`. This avoids
force-update atomics and quadratic storage. All ranks advance identical state, including identically indexed thermostat
noise. Different layouts may change floating-point summation order, so long chaotic trajectories are not expected to
match bit for bit. Identical seeds reproduce initialization within the same C++ standard-library implementation;
cross-library bitwise identity is not promised.

Ignoring MPI/runtime overhead, memory per rank is approximately `24*N*(threads+3)` bytes. At 700,000 ions this is about
561 MiB for one rank with 32 threads, or 176 MiB per rank with eight threads (705 MiB per node with four ranks). The
force reduction carries `3*N` doubles, about 16 MiB at the larger size. Actual network traffic depends on the collective
algorithm. Full-size performance and network scaling must be measured on the cluster.
