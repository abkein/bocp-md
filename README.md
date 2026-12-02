# BOCP molecular dynamics

C++23 molecular dynamics for ions in a reflecting sphere with a uniform neutralizing background, based on the BOCP model
in [bocp.tex](bocp.tex). MPI distributes exact Coulomb pair evaluations across nodes; OpenMP distributes them across
threads. This version writes scalar diagnostics and supports force benchmarks. It does not write restart checkpoints or
trajectories.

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

On this NixOS machine, the flake follows `/home/kein/nixos-configuration` for nixpkgs and flake-utils. The Nix package
runs the tests as part of its build:

```sh
nix build .#bocp
./result/bin/bocp --help
```

For development, keep build artifacts outside the source directory:

```sh
nix develop
cmake -S . -B /home/kein/codex-files/bocp-md/build -DCMAKE_BUILD_TYPE=Release
cmake --build /home/kein/codex-files/bocp-md/build --parallel 4
ctest --test-dir /home/kein/codex-files/bocp-md/build --output-on-failure
```

On the cluster, load its C++ compiler, CMake, and MPI modules, then use the same CMake commands with a persistent build
path available there. Select its wrapper explicitly if necessary with `-DCMAKE_CXX_COMPILER=mpicxx`. Python 3.10+ is
needed only for the tests; `-DBUILD_TESTING=OFF` builds just the program. The build also requires nlohmann/json with its
CMake package configuration (`nlohmann_json`); the Nix package and development shell provide it. Always launch with the
MPI installation against which the executable was linked. The core requests `MPI_THREAD_FUNNELED`, with all MPI calls
on the main thread.

Build controls and their `bocp.nix` arguments are:

| CMake option         | Nix argument  | Default     | Effect                                               |
| -------------------- | ------------- | ----------- | ---------------------------------------------------- |
| `BOCP_NATIVE_ARCH`   | `nativeArch`  | OFF / false | Compile for the build machine with `-march=native`   |
| `BOCP_FAST`          | `fastMath`    | OFF / false | Enable `-ffast-math` and skip finiteness diagnostics |
| `BOCP_CHECK_MPI_HOT` | `checkMpiHot` | ON / true   | Check MPI return codes in the per-step force kernel  |

`bocp::fast_math` follows the compiler's `__FAST_MATH__` macro, including compiler flags supplied outside CMake. Fast
mode changes floating-point semantics and omits NaN/Inf checks, including input finiteness checks; use finite inputs and
validate accuracy at the chosen timestep. The compiler may reassociate sums, so compensated summation is no longer
guaranteed in that mode. See the [GCC option description](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html).
Zero-separation and geometry checks remain. `bocp::check_mpi_hot` controls only MPI return-code handling in the force
calculation (also when called by a benchmark); the collectives and numerical validity reductions still execute. Startup,
initialization broadcasts, and benchmark timing collectives always check their MPI return codes. The output records both
effective flags. Floating-point exception traps are not supported.

For example, a Nix build with all performance options enabled is:

```sh
nix build --impure --expr '(builtins.getFlake (toString ./.)).packages.x86_64-linux.bocp.override {
  nativeArch = true; fastMath = true; checkMpiHot = false;
}'
```

Native Nix builds unset `NIX_ENFORCE_NO_NATIVE` and its target-qualified variants before configuring and compiling,
and prefer local builds. The resulting executable requires a CPU compatible with the build host. For a manual native
CMake build inside `nix develop`, unset those variables in that shell as well. The default package remains portable.

Tests cover independent force and energy references, finite-difference gradients, internal-force cancellation, harmonic
and Coulomb integration, wall geometry and time reversal, Langevin statistics, initialization statistics, invalid
inputs, output protection, and agreement across one to three ranks and one to three threads. Runs include partial tiles
and ranks with no assigned pairs. Test CSV and JSON files are retained under the build directory's `test-runs/`.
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

The output directory must already exist. Existing output is preserved unless `--overwrite` is explicitly supplied.
The stream writer checks `std::filesystem::exists()` before opening, so this is not an atomic reservation against a
second process using the same filename. Use separate output paths for concurrent jobs.
Errors terminate the MPI job; partial output may remain. The executable does not resume interrupted work.

To initialize a shifted BCC sphere, add `--init bcc --bcc-dx 0.125 --bcc-dy 0.25 --bcc-dz 0.375`.
The reported actual particle count may differ from `--particles`; minimum-distance and MAXTRY options apply only to
uniform initialization.

## Output

Each run writes metadata to a separate JSON file beside the main CSV, replacing its extension with `.json`
(for example, `--output runs/example.csv` produces `runs/example.json`; an extensionless `runs/example` also produces
`runs/example.json`). This applies to simulations and benchmarks. The JSON retains the former comment-header keys
for units, run parameters, seed, thread layout, memory requirements, initialization, and pressure settings. Numeric
values are JSON numbers, flags are booleans, and `pressure_radii_over_R` is an array of numbers.

Metadata is written after initialization, before the first force evaluation. On successful completion, the JSON is
updated with the total `elapsed_seconds`. All output paths must identify different files; `--overwrite` applies to
the JSON and both CSV files, and existing paths are checked before any file is opened.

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
$u_{b\mathrm{ex}} = u_b+2u_c$. Radial profiles, uncertainty estimates, and finite-size extrapolation are
outside this minimal version.

### Whole-system pressure

The main CSV reports the ionic virial balance in units of $\epsilon/r_s^3$ at every sample. With $V=4\pi R^3/3$,

$$
P(t) = p_0(t) - \frac{R}{3V\,\Delta t}\sum_{\mathrm{hits}} 2 v_n^{\mathrm{in}},
\qquad
p_0(t)=\frac{2K(t)+\sum_{i<j}1/r_{ij}(t)-\sum_i |\mathbf r_i(t)|^2}{3V}.
$$

Here $p_0(t)$ is the same instantaneous internal virial as the outer sphere's `p0`. Each reflection transfers
outward normal momentum $2v_n^{\mathrm{in}}$ to the wall in the simulation's unit-mass convention. The impulse
on the ion points inward, giving the negative sign. The sum includes all reflections since the previous sample
in the same phase, and $\Delta t$ is the actual simulated duration of that interval. At phase step zero the wall
term is zero by convention and `pressure` equals $p_0$.

In stationary NVE production the time average of this balance should approach zero. To check it, omit the
zero-duration initial production row and weight the remaining rows by their simulated interval lengths.
The internal term is sampled at the end of each interval, so the estimate also depends on the sampling cadence.

### Pressure in concentric spheres

Sphere pressure calculations and their separate CSV are disabled by default (`--pressure-spheres 0`).
Pass `--pressure-spheres S` with $S>0$ to sample $S$ concentric spheres with equally spaced radii
$r_i/R=(S-i)/S$, for $i=0,\ldots,S-1$. For example, `--pressure-spheres 3` uses
$R$, $2R/3$, and $R/3$. The radius $R=N^{1/3}$ uses the actual count after BCC initialization.

The JSON metadata contains `pressure_spheres`, the ordered array `pressure_radii_over_R`,
and `pressure_output`. Pressure is written separately to `<main stem>-pressure<extension>`
(for example, `bocp-pressure.csv`), or the path given by `--pressure-output`. Its format is:

```csv
step,p0,p1,p2
```

Sphere pressures are calculated and written only during production. The sphere CSV is opened at the start of production;
it contains one row per production sample, including the initial production state and final state. Its first global
`step` is `--equil-steps` (zero when equilibration is skipped), with no duplicated phase-boundary row.
The JSON records `"pressure_phase": "production"` for the sphere CSV. Benchmark runs do not calculate or write pressure.

For each sphere, the instantaneous ionic pressure in units of $\epsilon/r_s^3$ is

$$
p_k = \frac{\displaystyle\sum_{i\in S_k}|\mathbf v_i|^2
            +\displaystyle\sum_{i<j;\,i,j\in S_k}\frac{1}{r_{ij}}
            -\displaystyle\sum_{i\in S_k}|\mathbf r_i|^2}{3V_k},
\qquad V_k=\frac{4\pi r_k^3}{3}.
$$

Here $S_k$ is the set of ions in sphere $k$. Sphere boundaries are inclusive; the outer sphere
contains all confined ions. Both members of a pair must belong to the sphere. Exterior ions contribute neither pair
terms nor kinetic terms, and an empty sphere has zero pressure. Production velocities are sampled after the final Verlet
kick; no center-of-mass velocity is subtracted.

The pair/background term follows `sphere_virial()` in `/home/kein/repos/ocp-framework/src/ocp-framework.cpp`.
As requested here, its global-temperature ideal term is replaced by the local velocity-squared sum.
Equivalently, the potential term is the virial of forces computed from the selected ions plus the background force
$-\mathbf r_i$. Summing the existing total forces over selected ions would incorrectly include exterior pairs.

The force kernel reuses pair distances on energy-sampling steps. It assigns each pair to the smallest sphere containing
both ions and sums inward-bin contributions into enclosing spheres. The force kernel skips sphere binning during
equilibration or on unsampled force evaluations. When equilibration is used, one force/energy evaluation at the start of
production initializes pressure sums for that first sample; subsequent samples reuse their normal force evaluation.
Tests compare this energy-based result with an independent force virial and check boundary selection, empty spheres,
exterior-ion exclusion, and MPI/thread agreement.

## Four-node benchmarks

The target is four nodes, each with 32 physical CPU cores. Start with physical cores rather than SMT threads. The
following commands assume an allocation containing all four nodes, a shared executable path, and Open MPI. Its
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

Positions, velocities, and forces are replicated on each rank. The triangular pair matrix uses 256-by-256 tiles,
assigned cyclically across ranks and statically across threads. Each thread has a private force buffer; the merged
forces are summed with `MPI_Allreduce`. This avoids force-update atomics and quadratic storage. All ranks advance
identical state, including identically indexed thermostat noise. Different layouts may change floating-point summation
order, so long chaotic trajectories are not expected to match bit for bit. Identical seeds reproduce initialization
within the same C++ standard-library implementation; cross-library bitwise identity is not promised.

Ignoring MPI/runtime overhead, memory per rank is approximately `24*N*(threads+3)` bytes. At 700,000 ions this is about
561 MiB for one rank with 32 threads, or 176 MiB per rank with eight threads (705 MiB per node with four ranks). The
force reduction carries `3*N` doubles, about 16 MiB at the larger size. Actual network traffic depends on the collective
algorithm. Full-size performance and network scaling must be measured on the cluster.
