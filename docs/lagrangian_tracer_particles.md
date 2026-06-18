# Lagrangian Tracer Particle Pushers in AthenaK

This note is a practical guide to the Lagrangian tracer particle module and the
three tracer update rules currently available in this branch.

The original implementation follows Shy Genel's Lagrangian Monte Carlo tracer idea:
particles are not integrated with a stored velocity. Instead, after each hydro/MHD update,
each tracer uses the mass fluxes through the faces of its current cell to choose whether it
crosses a cell face. In expectation, the particles sample the same mass transport as the
finite-volume fluid update.

The Ito tracer branch keeps that existing `lagrangian_mc` pusher and adds two comparison
pushers under the same historical `particle_type = lagrangian_mc` storage layout:

- `pusher = lagrangian_mc`: flux-based stochastic cell-jump tracer;
- `pusher = ito_2`, with aliases `ito2` and `ito`: continuous Ito-2 tracer built from
  the first two moments of the local flux transition kernel;
- `pusher = classical`, with aliases `classical_lagrangian` and `lagrangian_tracer`:
  ordinary velocity-field tracer using cloud-in-cell interpolation.

The three pusher choices are intended to make direct square-wave and turbulence comparisons
between the original cell-jump MC method, the continuous Ito-2 method, and the classical
velocity-field Lagrangian tracer.

## Where the Code Lives

Core particle module:

- `src/particles/particles.hpp`
  Defines `Particles`, the particle data arrays, particle types, pusher choices, and task IDs.
- `src/particles/particles.cpp`
  Reads the `<particles>` input block, allocates the particle arrays, selects the pusher, and
  assigns particle tags.
- `src/particles/particles_tasks.cpp`
  Adds particle tasks to the driver task lists. These Lagrangian tracer particles run after
  the fluid time integrator so the completed fluid update and, where needed, its saved mass
  fluxes are available.
- `src/particles/particles_pushers.cpp`
  Contains `Particles::PushLagrangianMC()`, `Particles::PushIto2()`,
  `Particles::PushLagrangianTracer()`, and `Particles::AdjustMeshRefinement()`.
- `src/bvals/bvals_part.cpp`
  Handles particle GID updates and MPI exchange when particles cross MeshBlock/rank boundaries.

Restart and output support:

- `src/outputs/res_prtcl.cpp`
  Writes particle restart files with `file_type = prst`.
- `src/pgen/pgen.cpp`
  Reads particle restart files when the executable is run with `-p <particle_restart_file>`.
- `src/outputs/bin_prtcl.cpp`
  Writes particle diagnostic/analysis files with `file_type = pbin`.
- `src/outputs/outputs.cpp`
  Registers `prst`, `pbin`, `pvtk`, and `trk` particle output types.

Example pgens:

- `src/pgen/pgen.cpp`
  Contains `ProblemGenerator::InitializeLagrangianParticles()`, a reusable fresh-run
  initializer for Lagrangian tracer particles.
- `src/pgen/tests/advection.cpp`
  Uses that initializer for the square-wave advection test.
- `src/pgen/turb.cpp`
  Uses that initializer for turbulence tests.

## Particle State

For `particle_type = lagrangian_mc`, the module stores three real fields and four integer
fields per particle:

Real particle data, indexed by constants from `src/athena.hpp`:

- `IPX`, `IPY`, `IPZ`: particle position.

Integer particle data:

- `PGID`: global MeshBlock ID currently owning the particle.
- `PTAG`: persistent particle tag.
- `PLASTMOVE`: status and last move encoding.
- `PLASTLEVEL`: refinement level of the previous cell.

`PLASTMOVE` has special values:

- `PLASTMOVE >= 0`: active particle. The value encodes cell parity and last movement direction.
- `PLASTMOVE == -1`: frozen particle; no updates or boundary checks.
- `PLASTMOVE == -2`: intended deletion marker, but deletion is not fully implemented.

For these Lagrangian tracers, do not rely on particle velocity slots. The MC and Ito-2
pushers compute movement from fluid mass fluxes, and the classical pusher interpolates the
fluid primitive velocity field directly.

## Pusher Choices and Update Methods

All three tracer pushers currently use:

```ini
<particles>
particle_type = lagrangian_mc
pusher        = ...
target_count  = ...
```

The `particle_type` name is historical: it selects the particle storage, boundary exchange,
restart, and output layout used by all three Lagrangian tracer variants.

### Classical Velocity-Field Tracer

`pusher = classical` is the baseline Lagrangian tracer. It treats particles as passive
points moving through the cell-centered primitive velocity field.

For each active particle, `Particles::PushLagrangianTracer()`:

1. Converts `PGID` and the particle position into a local MeshBlock index.
2. Computes the particle's fractional location relative to nearby cell centers.
3. Uses cloud-in-cell weights in each active dimension.
4. Interpolates `w0(IVX)`, `w0(IVY)`, and `w0(IVZ)` from the primitive fluid state.
5. Applies an explicit update:

   ```cpp
   x_new = x_old + dt * v_interp
   ```

6. Records the current block refinement level in `PLASTLEVEL`.
7. Sets `PLASTMOVE = 0`, because this pusher does not use the MC face/parity encoding.

This pusher does not request saved mass fluxes. It is useful as the familiar comparison
method, but it is not expected to exactly reproduce finite-volume density transport. The
fluid density is updated by face-integrated mass fluxes; the classical particles are moved
by an interpolated velocity field. That mismatch is the behavior the Ito and MC tests are
designed to expose.

### Lagrangian Monte Carlo Tracer

`pusher = lagrangian_mc` is the original flux-based stochastic cell-jump method. It uses the
saved density fluxes from the just-completed fluid update, computes outward transition
probabilities from the current cell, and moves a particle by one cell width when a
deterministic stateless random draw selects a face.

For each active particle, `Particles::PushLagrangianMC()`:

1. Converts `PGID` and the particle position into a local MeshBlock and active cell.
2. Reads the conserved density from `u1(IDN)`.
3. Reads the saved density fluxes on the left and right faces in each active direction.
4. Keeps only outward mass fluxes from the particle's current cell. Inflow through a face is
   clamped to zero for the transition probability from this cell.
5. Normalizes each outward face flux by the cell mass to form face-crossing probabilities.
6. Draws one deterministic uniform deviate from `PTAG`, `ncycle`, and `random_seed`.
7. Compares that draw against the cumulative face probabilities.
8. Moves the particle by exactly one local cell width in the selected direction, or leaves it
   in place if the draw falls outside the outgoing probability sum.
9. Encodes the current cell parity and selected face in `PLASTMOVE`.
10. Stores the current refinement level in `PLASTLEVEL`.

The face code stored in `PLASTMOVE` is:

- `1`: left `x1` face;
- `2`: right `x1` face;
- `3`: left `x2` face;
- `4`: right `x2` face;
- `5`: left `x3` face;
- `6`: right `x3` face.

The parity bits are packed into the higher part of `PLASTMOVE` as
`32*(i % 2) + 16*(j % 2) + 8*(k % 2)`. `AdjustMeshRefinement()` uses that packed state when
an MC cell jump crosses a coarse/fine boundary. This correction is MC-specific because only
the MC pusher represents motion as a discrete jump from one cell center to a neighboring
cell center.

### Ito-2 Tracer

`pusher = ito_2` uses the same saved density fluxes as the MC method, but converts the
left/right transition probabilities into a continuous stochastic displacement in each active
direction:

```cpp
dx * (pright - pleft + sqrt(pleft + pright - (pright - pleft)^2) * xi)
```

Here `pleft` and `pright` are the outward transition probabilities through the two faces of
one coordinate direction. The first term, `pright - pleft`, is the mean displacement of the
corresponding left/stay/right MC step in cell-width units. The square-root term supplies the
matching variance. `xi` is a stateless uniform deviate rescaled to zero mean and unit
variance:

```cpp
sqrt(3) * (2*u - 1)
```

Separate stateless random streams are used for `x`, `y`, and `z`, keyed by `PTAG`,
`ncycle`, `random_seed`, and a stream index. That gives restart-friendly behavior without
depending on thread scheduling or random-pool consumption order.

For each active particle, `Particles::PushIto2()`:

1. Converts `PGID` and the particle position into a local MeshBlock and active cell.
2. Reads the same conserved density and saved density fluxes used by the MC pusher.
3. Forms left/right outward probabilities in each active direction.
4. Draws independent stateless `xi` values for each active direction.
5. Adds the continuous Ito-2 displacement to `IPX`, `IPY`, and, when enabled, `IPZ`.
6. Records the current refinement level in `PLASTLEVEL`.
7. Sets `PLASTMOVE = 0`.

Ito particles are still affected by mesh refinement because their owner block, local cell
size, and local fluxes come from the current mesh. They do not run the MC
`AdjustMeshRefinement()` task because they are not discrete cell-center jumps and do not
store a last-crossed-face state. After the Ito update, the ordinary `NewGID()` and particle
boundary exchange tasks handle MeshBlock and MPI-rank reassignment.

## Shared Scheduling and Restart-Safe Randomness

The key update routines live in `src/particles/particles_pushers.cpp`:

- `Particles::PushLagrangianTracer()` for the classical velocity-field pusher;
- `Particles::PushLagrangianMC()` for the flux-based MC pusher;
- `Particles::PushIto2()` for the continuous Ito-2 pusher.

All three run after the hydro/MHD step. For `lagrangian_mc` and `ito_2`, the constructor in
`src/particles/particles.cpp` also calls `SetSaveUFlxIdn()` on the hydro/MHD package so the
density fluxes from the just-completed fluid update are available to the particle pusher.
The classical pusher does not need those saved fluxes.

For the stochastic pushers, the key point for exact restarts is that the random number is
stateless. It depends on the particle tag, the cycle number, the input seed, and, for Ito,
the coordinate stream. It does not depend on thread scheduling or how many other particles
consumed random numbers.

The MC method uses one main draw constructed from:

```cpp
pi(PTAG,p), ncycle, random_seed
```

The Ito method uses the same base information plus stream IDs `1`, `2`, and `3` for the
coordinate draws.

`Particles::AdjustMeshRefinement()` handles the extra bookkeeping needed when a moved
MC particle lands on a cell whose refinement level differs from the previous cell. It uses a
second deterministic draw with `+ 1` added to the seed so that the MC AMR adjustment draw is
separate from the main pusher draw.

## Boundary Exchange and MeshBlock Ownership

After the pusher moves particles, the particle task list calls the boundary machinery in
`src/bvals/bvals_part.cpp`:

1. `SetNewPrtclGID()` checks whether each particle crossed a MeshBlock boundary.
2. If the destination MeshBlock is on another MPI rank, the particle is added to a send list.
3. `CountSendsAndRecvs()`, `InitPrtclRecv()`, `PackAndSendPrtcls()`, `RecvAndUnpackPrtcls()`,
   `ClearPrtclRecv()`, and `ClearPrtclSend()` exchange particle data.
4. The local particle arrays are resized and compacted after sends/receives.

Particles that cross a user boundary are frozen by setting `PLASTMOVE = -1`. Periodic
boundaries wrap positions across the global mesh extent.

## Enabling Lagrangian Tracer Particles in an Athinput

The minimal input block is:

```ini
<particles>
particle_type = lagrangian_mc
pusher        = lagrangian_mc
target_count  = 100000
```

For the new pusher variants, change only the `pusher` line:

```ini
pusher = ito_2
```

or:

```ini
pusher = classical
```

By default, the pusher seed is deterministic but varies by MeshBlockPack GID:
`random_seed = -1 - pmy_pack->gids`. That preserves separate base seeds for different GID
ranges. Only set `random_seed` explicitly if you intentionally want every pack to use the
same base seed.

Meaning of the common parameters:

- `particle_type = lagrangian_mc`
  Selects the shared Lagrangian tracer particle storage layout and task ordering. The name is
  historical.
- `pusher = lagrangian_mc`
  Selects the original flux-based stochastic cell-jump pusher.
- `pusher = ito_2`
  Selects the continuous Ito-2 pusher based on the first two moments of the local flux
  transition kernel. Aliases: `ito2`, `ito`.
- `pusher = classical`
  Selects the classical CIC velocity-field pusher. Aliases: `classical_lagrangian`,
  `lagrangian_tracer`.
- `target_count`
  Used by the pgen initializer to choose an approximate global particle count.
- `random_seed`
  Optional base seed for deterministic per-particle MC choices during the run. If omitted,
  the code uses `-1 - pmy_pack->gids`.
- `assign_tag`
  Tag assignment method in `Particles::CreateParticleTags()`. `index_order` is the usual
  choice.

`InitializeLagrangianParticles()` can initialize particles either mass-weighted or
volume-weighted. By default, it computes the domain-integrated mass, divides by
`target_count`, and gives each cell an expected particle count proportional to its mass.
With `uniform_by_volume = true`, it instead gives each cell an expected count proportional
to its volume. Fractional particle counts and random in-cell positions use stateless draws
controlled by `pos_init_seed`; exact restart continuity is still provided by the particle
restart file, not by regenerating initial particles.

## Example Test Athinputs

The Ito tracer branch currently includes square-wave and turbulence inputs for all three
pusher choices:

- `inputs/particles/classical_square_wave.athinput`
- `inputs/particles/ito_square_wave.athinput`
- `inputs/particles/lagrangian_mc_square_wave.athinput`
- `inputs/particles/classical_square_wave_hi.athinput`
- `inputs/particles/ito_square_wave_hi.athinput`
- `inputs/particles/lagrangian_mc_square_wave_hi.athinput`
- `inputs/particles/classical_turb.athinput`
- `inputs/particles/ito_turb.athinput`
- `inputs/particles/lagrangian_mc_turb.athinput`
- `inputs/particles/classical_turb128.athinput`
- `inputs/particles/ito_turb128.athinput`
- `inputs/particles/lagrangian_mc_turb128.athinput`

Each test writes grid output, particle output, fluid restart, and particle restart:

```ini
<particles>
particle_type = lagrangian_mc
target_count  = ...
pusher        = ...

<output1>
file_type   = bin
variable    = hydro_w
dt          = ...

<output2>
file_type   = pbin
variable    = hydro_w
dt          = ...

<output3>
file_type   = rst
dt          = ...

<output4>
file_type   = prst
dt          = ...
```

The `pbin` writer in `src/outputs/bin_prtcl.cpp` uses `variable` to choose the grid fields
sampled at particle positions. If no `variable` is specified, it falls back to its
particle-output default field set.

Keep both fluid restart output and particle restart output enabled if you care about exact
restart continuity. The safest practice is to write `rst` and `prst` with the same cadence
so each fluid restart has a matching particle restart.

## What a Problem Generator Must Do

The particle module allocates generic arrays, selects the pusher, and handles movement. The
problem generator still owns initial particle placement for a fresh run.

In pgens that use `InitializeLagrangianParticles()`, the fresh-run particle setup is inside:

```cpp
if (restart) return;
...
InitializeLagrangianParticles(pin, u0_);
```

That guard matters. On restart, particles are read from `-p <file>` instead of regenerated
from the pgen.

The reusable initializer does the following:

1. Computes total mass or total volume over the domain.
2. Reads `target_count`, `pos_init_seed`, `uniform_by_volume`, and `random_positions`.
3. Computes a particle count per cell, including fractional counts, using stateless draws.
4. Calls:

   ```cpp
   pmy_mesh_->pmb_pack->ppart->ReallocateParticles(nparticles_thispack);
   ```

5. Fills particle data:

   ```cpp
   pi(PGID,pidx) = gids + m;
   pi(PLASTLEVEL,pidx) = mblev.d_view(m);

   pr(IPX,pidx) = ...;
   pr(IPY,pidx) = ...;
   pr(IPZ,pidx) = ...;
   ```

6. Leaves tag assignment to `Mesh::FinalizeParticleDataStructures()`, which calls
   `Particles::CreateParticleTags()`.

For a new pgen, use the same pattern:

```cpp
if (pmbp->ppart != nullptr) {
  int nparticles_thispack = ...;
  pmbp->ppart->ReallocateParticles(nparticles_thispack);

  auto &pr = pmbp->ppart->prtcl_rdata;
  auto &pi = pmbp->ppart->prtcl_idata;

  par_for("part_init", DevExeSpace(), 0, ..., KOKKOS_LAMBDA(...) {
    int pidx = ...;
    pi(PGID,pidx) = gids + m;
    pi(PLASTMOVE,pidx) = 0;
    pi(PLASTLEVEL,pidx) = mblev.d_view(m);
    pr(IPX,pidx) = x;
    pr(IPY,pidx) = y;
    pr(IPZ,pidx) = z;
  });
}
```

`PLASTMOVE = 0` is the explicit initialization for active fresh-run particles. Negative
values remain reserved for frozen or deletion-marked particles.

## Particle Output

Use `file_type = pbin` for particle analysis output. The implementation in
`src/outputs/bin_prtcl.cpp` writes:

- particle positions;
- particle integer data such as `PGID`, `PTAG`, and `PLASTMOVE`;
- selected grid quantities interpolated or sampled at particle positions.

The particle binary files are written under `pbin/` with extension `.prtclbin`.

## Exact Restarts

Exact restarts require two files:

1. A fluid restart file from `file_type = rst`.
2. A particle restart file from `file_type = prst`.

The particle restart writer in `src/outputs/res_prtcl.cpp` writes files under `prst/` with
extension `.prtclrst`. The file stores:

- magic number `42`;
- total particle count;
- `PGID`;
- `PTAG`;
- `PLASTMOVE`;
- `IPX`, `IPY`, `IPZ`.

Random seeds are not stored. They are recomputed deterministically from `PTAG`, `ncycle`, and
the pack's `random_seed` in the pusher.

To restart, pass both files:

```bash
./athena -r rst/Problem.00010.rst -p prst/Problem.00010.prtclrst -i athinput
```

An example job script can automate this by looking for the newest fluid and particle restart
files in the run directory:

```bash
test_file=$(find $output_dir/rst -maxdepth 1 -name "*.rst" -print -quit)
if [ -n "$test_file" ]; then
  restart_files=$(ls -t $output_dir/rst/*.rst)
  restart_file=(${restart_files[0]})
  restart_line="-r $restart_file -i ${input_dir}/${input_file}"

  test_pfile=$(find $output_dir/prst -maxdepth 1 -name "*.prtclrst" -print -quit 2>/dev/null)
  if [ -n "$test_pfile" ]; then
    prestart_files=$(ls -t $output_dir/prst/*.prtclrst)
    prestart_file=(${prestart_files[0]})
    restart_line="$restart_line -p $prestart_file"
  fi
else
  restart_line="-i ${input_dir}/${input_file}"
fi
```

The main executable parses `-p` in `src/main.cpp`. If particles are enabled and a fluid
restart is run without `-p`, the restart constructor in `src/pgen/pgen.cpp` exits with an
error. That is intentional: a statistically similar regenerated particle set is not an exact
restart.

For the cleanest exact-restart behavior:

- keep the same seed choice in the athinput; with the default GID-based seed, keep the same
  mesh layout and decomposition;
- keep `assign_tag` fixed;
- restart from matching `rst` and `prst` dumps;
- do not change mesh decomposition, AMR settings, particle count, or pgen particle placement
  settings across a restart;
- do not replace the deterministic splitmix draw in `PushLagrangianMC()` with a stateful
  random pool draw.

## Quick Test Checklist

For the square-wave and turbulence comparison tests:

1. Configure the square-wave build with the default/test-advection pgen.
2. Configure the turbulence build with `-D PROBLEM=turb`.
3. Use the matching input from `inputs/particles/`.
4. Keep ordinary `rst` output enabled.
5. Keep `prst` output at the same cadence as `rst`.
6. Keep `pbin` output enabled if you want analysis particle dumps.
7. On a fresh run, run without `-r` or `-p`.
8. On restart, pass both `-r` and `-p`.
9. Check the log for `Starting particle restart...` and `Loading particle restart: ...`.

## Common Failure Modes

- Missing `<particles>` block:
  no particle object is constructed, so pgen particle initialization is skipped.
- `particle_type = lagrangian_mc` with `pusher = drift`:
  the constructor exits because drift is not allowed for this shared Lagrangian tracer
  storage layout.
- Fluid restart without `-p`:
  restart exits because particles are enabled but no particle restart file was provided.
- Mismatched `rst` and `prst` files:
  the fluid and particle states come from different cycles, so the restart is not exact.
- Changing the run decomposition or mesh layout before restart:
  the particle restart reader maps particles back to ranks by `PGID`; changing the mesh layout
  can change ownership and may break bitwise restart expectations.
- Editing the pusher to use `rand_pool64.get_state().frand()`:
  this makes the draw depend on random-pool state consumption and is not the exact-restart
  design used here.
