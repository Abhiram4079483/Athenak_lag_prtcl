# Lagrangian Monte Carlo Particles in AthenaK

This note is a practical guide to the Lagrangian Monte Carlo particle module.

The implementation follows Shy Genel's Lagrangian Monte Carlo tracer idea: particles are
not integrated with a stored velocity. Instead, after each hydro/MHD update, each tracer
uses the mass fluxes through the faces of its current cell to choose whether it crosses a
cell face. In expectation, the particles sample the same mass transport as the fluid.

## Where the Code Lives

Core particle module:

- `src/particles/particles.hpp`
  Defines `Particles`, the particle data arrays, particle types, pusher choices, and task IDs.
- `src/particles/particles.cpp`
  Reads the `<particles>` input block, allocates the particle arrays, selects the pusher, and
  assigns particle tags.
- `src/particles/particles_tasks.cpp`
  Adds particle tasks to the driver task lists. Lagrangian MC particles run after the fluid
  time integrator.
- `src/particles/particles_pushers.cpp`
  Contains `Particles::PushLagrangianMC()` and `Particles::AdjustMeshRefinement()`.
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

Example pgen:

- `src/pgen/kh.cpp`
  Shows how a problem generator can initialize Lagrangian MC particles on a fresh run.
  Build it as a user pgen, for example with `-D PROBLEM=kh`.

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

For Lagrangian MC tracers, do not rely on particle velocity slots. The tracer movement is
computed from fluid mass fluxes, not from `IPVX/IPVY/IPVZ`.

## How the Pusher Works

The key routine is `Particles::PushLagrangianMC()` in `src/particles/particles_pushers.cpp`.
It runs after the hydro/MHD step. When `pusher = lagrangian_mc`, the constructor in
`src/particles/particles.cpp` also calls `SetSaveUFlxIdn()` on the hydro/MHD package so
the density fluxes from the just-completed fluid update are available to the particle pusher.

For each active particle:

1. Convert its current position and `PGID` into a local MeshBlock index and cell index.
2. Read the conserved density and saved density fluxes on the six cell faces.
3. Keep only outward fluxes from the current cell.
4. Construct a deterministic pseudo-random number from:

   ```cpp
   pi(PTAG,p) * 7919 + ncycle * 104729 + random_seed
   ```

5. Compare that random number to the cumulative outgoing flux probabilities.
6. Move the particle by one cell width in the selected direction, or leave it in place.
7. Store the old cell parity and last movement direction in `PLASTMOVE`.
8. Store the current refinement level in `PLASTLEVEL`.

The key point for exact restarts is that the random number is stateless. It depends on the
particle tag, the cycle number, and the input seed, not on thread scheduling or how many
other particles consumed random numbers.

`Particles::AdjustMeshRefinement()` handles the extra bookkeeping needed when a moved
particle lands on a cell whose refinement level differs from the previous cell. It uses a
second deterministic draw with `+ 1` added to the seed so that the AMR adjustment draw is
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

## Enabling Lagrangian MC Particles in an Athinput

The minimal input block is:

```ini
<particles>
particle_type = lagrangian_mc
pusher        = lagrangian_mc
target_count  = 100000
```

By default, the pusher seed is deterministic but varies by MeshBlockPack GID:
`random_seed = -1 - pmy_pack->gids`. That preserves separate base seeds for different GID
ranges. Only set `random_seed` explicitly if you intentionally want every pack to use the
same base seed.

Meaning of the common parameters:

- `particle_type = lagrangian_mc`
  Selects the Lagrangian MC particle storage layout and task ordering.
- `pusher = lagrangian_mc`
  Selects the flux-based pusher. `drift` is explicitly rejected for this particle type.
- `target_count`
  Used by the KH pgen to choose an approximate global particle count.
- `random_seed`
  Optional base seed for deterministic per-particle MC choices during the run. If omitted,
  the code uses `-1 - pmy_pack->gids`.
- `assign_tag`
  Tag assignment method in `Particles::CreateParticleTags()`. `index_order` is the usual
  choice.

The KH pgen example uses a mass-weighted initial particle distribution. It computes the
domain-integrated mass, divides by `target_count`, and gives each cell an expected particle
count proportional to its mass.
The fractional initial counts in `src/pgen/kh.cpp` use a Kokkos random pool; exact restart
continuity is provided by the particle restart file, not by regenerating the initial
particles.

## Example KH Athinput

The master-branch KH input `inputs/hydro/kh2d-lecoanet.athinput` can be run with
`-D PROBLEM=kh`. Its particle-related blocks are:

```ini
<particles>
particle_type = lagrangian_mc
target_count  = 100000
pusher        = lagrangian_mc

<output3>
file_type   = pbin
variable    = hydro_w
dt          = 0.02

<output4>
file_type   = rst
dcycle      = 1000

<output5>
file_type   = prst
dcycle      = 1000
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

In `src/pgen/kh.cpp`, the fresh-run particle setup is inside:

```cpp
if (restart) return;
...
if (pmbp->ppart != nullptr) {
  ...
}
```

That guard matters. On restart, particles are read from `-p <file>` instead of regenerated
from the pgen.

The KH pgen does the following:

1. Computes total mass over the domain.
2. Reads `target_count`.
3. Computes a mass-weighted particle count per cell, including fractional counts.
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

`PLASTMOVE = 0` is a good explicit initialization for active fresh-run particles. The current
KH pgen relies on the allocated integer view being initialized, but explicit initialization
is clearer in new pgens.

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
./athena -r rst/KH.00300.rst -p prst/KH.00300.prtclrst -i kh2d-lecoanet.athinput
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

## Quick Setup Checklist

For a KH run with Lagrangian MC tracers:

1. Configure with `-D PROBLEM=kh`.
2. Use `inputs/hydro/kh2d-lecoanet.athinput`.
3. Choose `target_count` in the `<particles>` block.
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
  the constructor exits because drift is not allowed for Lagrangian MC particles.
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
