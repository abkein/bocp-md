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

Positions start uniformly distributed throughout the sphere; velocities start Maxwellian at the requested temperature.
The code neither removes center-of-mass velocity nor enforces the initial kinetic temperature exactly. Thus temperature
is calculated using all $3N$ velocity degrees of freedom. Initialization does not impose a minimum pair separation. Very
close random pairs can require a smaller timestep; no force modification hides this issue.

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
needed only for the tests; `-DBUILD_TESTING=OFF` builds just the program. Always launch with the MPI installation
against which the executable was linked. The core requests `MPI_THREAD_FUNNELED`, with all MPI calls on the main thread.

The default build uses portable compiler targets. Set `-DBOCP_NATIVE_ARCH=ON` only when building on a CPU compatible
with every compute node. This permits additional SIMD instructions; it does not enable fast-math or approximate
reciprocal square roots. The force kernel permits nontrapping SIMD evaluation and explicitly rejects invalid pairs and
nonfinite forces before integration continues; floating-point exception traps are not supported.

The Nix compiler wrapper may suppress `-march=native`. For an explicitly local x86-64 development build, invoke the
build with `env NIX_ENFORCE_NO_NATIVE=0 NIX_ENFORCE_NO_NATIVE_x86_64_unknown_linux_gnu=0 cmake --build ...`. Keep the
packaged Nix build portable.

Tests cover independent force and energy references, finite-difference gradients, internal-force cancellation, harmonic
and Coulomb integration, wall geometry and time reversal, Langevin statistics, initialization statistics, invalid
inputs, output protection, and agreement across one to three ranks and one to three threads. Runs include partial tiles
and ranks with no assigned pairs. Test CSV files are retained under the build directory's `test-runs/`.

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
Errors terminate the MPI job; partial output may remain. The executable does not resume interrupted work.

## Output

CSV comments beginning with `#` record units, run parameters, seed, requested thread layout, memory requirements, and
elapsed time. Data rows contain:

| Column                                | Definition                                                                   |
| ------------------------------------- | ---------------------------------------------------------------------------- |
| `phase`, `step`, `phase_step`, `time` | Phase name, global step, step within phase, and global time                  |
| `temperature`                         | $2K/(3N)$                                                                    |
| `kinetic_per_ion`                     | $K/N$                                                                        |
| `pair_per_ion`                        | $u_p = \dfrac{1}{N}\sum_{i<j} \dfrac{1}{\mathbf{r}_{ij}}$                    |
| `background_per_ion`                  | $u_b = \dfrac{1}{2N}\sum_i^N\mathbf{r}_i^2 - \dfrac{3}{2}N^{2/3}$            |
| `background_self_per_ion`             | $u_c = \dfrac{3}{5}N^{2/3}$                                                  |
| `electrostatic_per_ion`               | $u_p + u_b + u_c$                                                            |
| `total_per_ion`                       | $K/N + u_p + u_b + u_c$                                                      |
| `elapsed_seconds`                     | Wall time since initialization began                                         |
| `force_seconds`                       | Rank-zero elapsed time for the latest force evaluation, including reductions |

Samples include the start and end of each phase plus every `--sample-every` steps within that phase. The phase boundary
appears twice, with identical physical state. Filter for `phase == production` when analyzing NVE results. Potential
energy is accumulated during the existing force evaluation, so sampling does not require another pair pass. Scalar
energy reductions use compensated accumulation between SIMD rows, threads, and MPI ranks.

The excess energies from the article can be reconstructed as $u_{p\mathrm{ex}} = u_p-u_c$ and
$u_{b\mathrm{ex}} = u_b+2u_c$. Pressure, radial profiles, uncertainty estimates, and finite-size extrapolation are
outside this minimal version.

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

Benchmark mode evaluates a fixed, seeded random configuration. It performs one untimed force-and-energy warmup followed
by force-only evaluations. CSV rows report the maximum elapsed evaluation time across ranks, distinct-pair count, and
aggregate distinct pairs per second. Timing includes thread-buffer merging, validity checks, background forces, and MPI
communication, but excludes integration and sampling. Measure a short simulation as well before projecting full run
cost.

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
