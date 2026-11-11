//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file particles_tasks.cpp
//! \brief functions that control Particles tasks stored in tasklists in MeshBlockPack

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>    // [TAGCHK] std::numeric_limits<int>::max()
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <iostream>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"
#include "mesh/mesh.hpp"
#include "bvals/bvals.hpp"
#include "hydro/hydro.hpp"   // [TRACK] w0 and gamma for the history file
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "coordinates/cell_locations.hpp"   // [INJECT] CellCenterX
#include "particles.hpp"
#if MPI_PARALLEL_ENABLED
#include <mpi.h>             // [TRACK] MPI_Allgather(v), MPI_Reduce
#endif

namespace particles {

//----------------------------------------------------------------------------------------
// [AGE] added: two new device helper functions (AgeBin, AddSurvival) for the current-age
// diagnostics. Nothing that existed before calls them.

// log bin of an age, clamped to [0, nb-1]; a <= 0 goes into the first bin
KOKKOS_INLINE_FUNCTION
int AgeBin(const Real a, const Real lrmin, const Real dlr, const int nb) {
  int b = 0;
  if (a > 0.0) {b = static_cast<int>(floor((log10(a) - lrmin)/dlr));}
  return (b < 0) ? 0 : ((b > nb - 1) ? nb - 1 : b);
}

// curve C: a completed visit of duration tau and mass m adds m*|[lo_b,hi_b) intersect [0,tau)|
// to each bin b, with lo_0 = 0 and hi_{nb-1} = infinity (the same clamping as AgeBin).
// Summed over visits this is the bin integral of sum_j m_j 1{tau_j > a}; dividing by the
// total (= sum_j m_j tau_j) gives the predicted stationary current-age PDF.
KOKKOS_INLINE_FUNCTION
void AddSurvival(const DvceArray1D<Real> &acc, const int off, const Real tau,
                 const Real m, const Real lrmin, const Real dlr, const int nb) {
  for (int b=0; b<nb; ++b) {
    Real lo = (b == 0) ? 0.0 : pow(10.0, lrmin + b*dlr);
    if (lo >= tau) break;
    Real hi = (b == nb - 1) ? tau : fmin(tau, pow(10.0, lrmin + (b + 1)*dlr));
    Kokkos::atomic_add(&acc(off + b), m*(hi - lo));
  }
}

// [HYST] added: new device helper. Logs one completed visit of class cls, duration res
// and mass m in a (2*ncls, nb) residence histogram (rows 0..ncls-1 counts, then mass),
// with the same bins and edge clamping as the raw reshist.
KOKKOS_INLINE_FUNCTION
void LogVisit(const DvceArray2D<Real> &h, const int cls, const Real res, const Real m,
              const Real lrmin, const Real dlr, const int nb, const int ncls) {
  const int b = AgeBin(res, lrmin, dlr, nb);
  Kokkos::atomic_add(&h(cls, b), 1.0);
  Kokkos::atomic_add(&h(ncls + cls, b), m);
}

// [HYST] added: new device helper. Entry side code (+1 hot, -1 cold, other = injected
// in band) -> class row index 0, 1, 2, as in the raw reshist.
KOKKOS_INLINE_FUNCTION
int EntryIndex(const int entry) {
  return (entry == 1) ? 0 : ((entry == -1) ? 1 : 2);
}

//----------------------------------------------------------------------------------------
//! \fn  void Particles::AssembleTasks
//! \brief Adds hydro tasks to appropriate task lists used by time integrators.
//! Called by MeshBlockPack::AddPhysics() function directly after Hydro constructor.

void Particles::AssembleTasks(std::map<std::string, std::shared_ptr<TaskList>> tl) {
  TaskID none(0);

  switch (particle_type) {
    case ParticleType::cosmic_ray:
      {
        // [RST] added: on a restart, read the particle restart file first
        TaskID first = none;
        if (rst_pending) {
          id.rstread = tl["before_timeintegrator"]->AddTask(&Particles::ReadRestartTask,
                                                            this, none);
          first = id.rstread;
        }
        // particle integration done in "before_timeintegrator" task list
        // [RST] changed: push depends on "first". was: AddTask(&Particles::Push, this, none)
        id.push   = tl["before_timeintegrator"]->AddTask(&Particles::Push,
                                                         this, first);
        id.newgid = tl["before_timeintegrator"]->AddTask(&Particles::NewGID,
                                                         this, id.push);
        id.count  = tl["before_timeintegrator"]->AddTask(&Particles::SendCnt,
                                                         this, id.newgid);
        id.irecv  = tl["before_timeintegrator"]->AddTask(&Particles::InitRecv,
                                                         this, id.count);
        id.sendp  = tl["before_timeintegrator"]->AddTask(&Particles::SendP,
                                                         this, id.irecv);
        id.recvp  = tl["before_timeintegrator"]->AddTask(&Particles::RecvP,
                                                         this, id.sendp);
        id.crecv  = tl["before_timeintegrator"]->AddTask(&Particles::ClearRecv,
                                                         this, id.recvp);
        id.csend  = tl["before_timeintegrator"]->AddTask(&Particles::ClearSend,
                                                         this, id.crecv);
        break;
      }

    case ParticleType::lagrangian_tracer:
      {
        // [RST] added: on a restart, read the particle restart file before the first push
        // (the tracers are then at their positions at the restart time, and the first
        // push moves them with the fluxes of the first step after the restart)
        TaskID first = none;
        if (rst_pending) {
          id.rstread = tl["after_timeintegrator"]->AddTask(&Particles::ReadRestartTask,
                                                           this, none);
          first = id.rstread;
        }
        // particle integration done in "after_timeintegrator" task list
        // [RST] changed: push depends on "first". was: AddTask(&Particles::Push, this, none)
        id.push   = tl["after_timeintegrator"]->AddTask(&Particles::Push,
                                                        this, first);
        id.newgid = tl["after_timeintegrator"]->AddTask(&Particles::NewGID,
                                                        this, id.push);
        id.count  = tl["after_timeintegrator"]->AddTask(&Particles::SendCnt,
                                                        this, id.newgid);
        id.irecv  = tl["after_timeintegrator"]->AddTask(&Particles::InitRecv,
                                                        this, id.count);
        id.sendp  = tl["after_timeintegrator"]->AddTask(&Particles::SendP,
                                                        this, id.irecv);
        id.recvp  = tl["after_timeintegrator"]->AddTask(&Particles::RecvP,
                                                        this, id.sendp);
        id.crecv  = tl["after_timeintegrator"]->AddTask(&Particles::ClearRecv,
                                                        this, id.recvp);
        id.csend  = tl["after_timeintegrator"]->AddTask(&Particles::ClearSend,
                                                        this, id.crecv);
        if (pusher == ParticlesPusher::lagrangian_mc) {
          id.mradj = tl["after_timeintegrator"]->AddTask(&Particles::AdjustMeshRefinement,
                                                         this, id.csend);
        }
        TaskID last = (pusher == ParticlesPusher::lagrangian_mc) ? id.mradj : id.csend;
        // [INJECT] after the push and the exchange (so frozen slots are final and can be
        // reused) and BEFORE RecordTrack (so new tracers get their band state this step)
        if (inject_on) {
          id.inject = tl["after_timeintegrator"]->AddTask(&Particles::InjectAtBoundaries,
                                                          this, last);
          last = id.inject;
        }
        // [TRACK] runs last: after the push, the MPI exchange and the AMR shift, so
        // every tracer is in its final cell on its final rank for this step
        if (track_on || track_events) {
          id.track = tl["after_timeintegrator"]->AddTask(&Particles::RecordTrack,
                                                         this, last);
        }
        break;
      }

    default:
      break;
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList Particles::NewGID
//! \brief Wrapper task list function to set new GID for particles that move between
//! MeshBlocks.

TaskStatus Particles::NewGID(Driver *pdrive, int stage) {
  TaskStatus tstat = pbval_part->SetNewPrtclGID();
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList Particles::SendCnt
//! \brief Wrapper task list function to set share number of particles communicated with
//! MPI between all ranks

TaskStatus Particles::SendCnt(Driver *pdrive, int stage) {
  TaskStatus tstat = pbval_part->CountSendsAndRecvs();
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList Particles::InitRecv
//! \brief Wrapper task list function to post non-blocking receives (with MPI).

TaskStatus Particles::InitRecv(Driver *pdrive, int stage) {
  // post receives for particles
  TaskStatus tstat = pbval_part->InitPrtclRecv();
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList Particles::SendP()
//! \brief Wrapper task list function to pack/send particles

TaskStatus Particles::SendP(Driver *pdrive, int stage) {
  TaskStatus tstat = pbval_part->PackAndSendPrtcls();
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList Particles::RecvP
//! \brief Wrapper task list function to receive/unpack particles

TaskStatus Particles::RecvP(Driver *pdrive, int stage) {
  TaskStatus tstat = pbval_part->RecvAndUnpackPrtcls();
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList Particles::ClearSend
//! \brief Wrapper task list function that checks all MPI sends have completed.

TaskStatus Particles::ClearSend(Driver *pdrive, int stage) {
  // check sends of particles complete
  TaskStatus tstat = pbval_part->ClearPrtclSend();
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList Particles::ClearRecv
//! \brief Wrapper task list function that checks all MPI receives have completed.

TaskStatus Particles::ClearRecv(Driver *pdrive, int stage) {
  // check receives of particles complete
  TaskStatus tstat = pbval_part->ClearPrtclRecv();
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn void Particles::SelectTrackedParticles
//! \brief [TRACK] Choose track_n tracers, once, on the first step (called by every rank).
//! Candidates are tracers within track_dist cells of y = track_y0.
//!  - track_sel_tmin <= 0: all candidates are kept (original behaviour).
//!  - track_sel_tmin  > 0: only candidates with T >= track_sel_tmin are kept, and of those
//!    only the ones in the row of cells closest to the interface (within 1 cell of the
//!    closest one), i.e. the hot tracers nearest the interface.
//! The kept candidates are sorted by tag and track_n are taken at even spacing, so the
//! chosen tracers are spread over x and z.
//! [TRACK] changed: (a) the hot window is dmin + track_dist (as in branch track_prtcl),
//! not dmin + 1; (b) new track_sel_mode = scalar for clumps: candidates are tracers whose
//! host cell has track_sel_smin <= scalar track_sel_scalar < track_sel_smax and
//! track_sel_tmin <= T < track_sel_tmax, anywhere in the domain; (c) upper limit
//! track_sel_tmax in all modes; (d) called at the first step with t >= track_sel_time,
//! or at the start of each track_windows window; (e) new track_sel_mode = near_cold:
//! host cell track_sel_tmin <= T < track_sel_tmax with a cell of T < track_sel_tcold
//! within track_sel_ncell cells (hot gas bordering cold gas, whatever its C).

void Particles::SelectTrackedParticles() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  bool multi_d = pmy_pack->pmesh->multi_d;
  bool three_d = pmy_pack->pmesh->three_d;
  auto &pi = prtcl_idata;
  auto &pr = prtcl_rdata;
  auto &mbsize = pmy_pack->pmb->mb_size;
  int gids = pmy_pack->gids;
  int nmb = pmy_pack->nmb_thispack;
  int np = nprtcl_thispack;
  bool use_hydro = (pmy_pack->phydro != nullptr);
  auto &w0_ = use_hydro ? pmy_pack->phydro->w0 : pmy_pack->pmhd->w0;
  Real gm1 = (use_hydro ? pmy_pack->phydro->peos->eos_data.gamma
                        : pmy_pack->pmhd->peos->eos_data.gamma) - 1.0;
  Real tunit = track_temp_unit;
  Real y0 = track_y0;
  Real dist = track_dist;
  Real tsel = track_sel_tmin;
  // [TRACK] added: scalar (clump) selection mode, upper T limit, number of scalars written
  const int smode = track_sel_mode;
  const Real tselmax = track_sel_tmax;
  const Real smin = track_sel_smin, smax = track_sel_smax;
  const int nhyd = use_hydro ? pmy_pack->phydro->nhydro : pmy_pack->pmhd->nmhd;
  const int nscal = use_hydro ? pmy_pack->phydro->nscalars : pmy_pack->pmhd->nscalars;
  if (smode == 1 && (track_sel_scalar < 0 || track_sel_scalar >= nscal)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "particles/track_sel_scalar = " << track_sel_scalar << " but there are "
              << nscal << " passive scalars" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const int isel = nhyd + track_sel_scalar;
  track_nscal = nscal;
  // [TRACK] added: near_cold mode settings (search radius in cells, per direction)
  const Real tcold = track_sel_tcold;
  const int ncl = track_sel_ncell;
  const int nck = three_d ? ncl : 0;
  const int ncj = multi_d ? ncl : 0;

  // 1. on the device, mark each candidate with its tag and its distance in cells
  DvceArray1D<int> cand("track_cand", (np > 0) ? np : 1);
  DvceArray1D<Real> cdist("track_cdist", (np > 0) ? np : 1);
  Kokkos::deep_copy(cand, -1);
  par_for("track_cand", DevExeSpace(), 0, (np-1),
  KOKKOS_LAMBDA(const int p) {
    int m = pi(PGID,p) - gids;
    if (m < 0 || m >= nmb || pi(PLASTMOVE,p) < 0) return;
    // [TRACK] added: scalar mode, host cell must have smin <= s < smax and
    // track_sel_tmin <= T < track_sel_tmax. The "distance" is set to 0 (not used).
    if (smode == 1) {
      int ip = (pr(IPX,p) - mbsize.d_view(m).x1min)/mbsize.d_view(m).dx1 + is;
      int jp = js, kp = ks;
      if (multi_d) {jp = (pr(IPY,p) - mbsize.d_view(m).x2min)/mbsize.d_view(m).dx2 + js;}
      if (three_d) {kp = (pr(IPZ,p) - mbsize.d_view(m).x3min)/mbsize.d_view(m).dx3 + ks;}
      if (ip < is || ip >= is+nx1 || jp < js || jp >= js+nx2 || kp < ks || kp >= ks+nx3) {
        return;
      }
      Real temp = tunit*gm1*w0_(m,IEN,kp,jp,ip)/w0_(m,IDN,kp,jp,ip);
      Real sv = w0_(m,isel,kp,jp,ip);
      if (temp < tsel || temp >= tselmax || sv < smin || sv >= smax) return;
      cand(p) = pi(PTAG,p);
      cdist(p) = 0.0;
      return;
    }
    // [TRACK] added: near_cold mode. Host cell T in [tsel, tselmax) and a cell with
    // T < tcold within ncl cells (box), looked up in w0 including the ghost zones, which
    // ConToPrim fills over the whole mesh after the boundary exchange of every stage.
    if (smode == 2) {
      int ip = (pr(IPX,p) - mbsize.d_view(m).x1min)/mbsize.d_view(m).dx1 + is;
      int jp = js, kp = ks;
      if (multi_d) {jp = (pr(IPY,p) - mbsize.d_view(m).x2min)/mbsize.d_view(m).dx2 + js;}
      if (three_d) {kp = (pr(IPZ,p) - mbsize.d_view(m).x3min)/mbsize.d_view(m).dx3 + ks;}
      if (ip < is || ip >= is+nx1 || jp < js || jp >= js+nx2 || kp < ks || kp >= ks+nx3) {
        return;
      }
      Real temp = tunit*gm1*w0_(m,IEN,kp,jp,ip)/w0_(m,IDN,kp,jp,ip);
      if (temp < tsel || temp >= tselmax) return;
      bool near = false;
      for (int dk=-nck; dk<=nck && !near; ++dk) {
        for (int dj=-ncj; dj<=ncj && !near; ++dj) {
          for (int di=-ncl; di<=ncl && !near; ++di) {
            const int k = kp + dk, j = jp + dj, i = ip + di;
            if (tunit*gm1*w0_(m,IEN,k,j,i)/w0_(m,IDN,k,j,i) < tcold) {near = true;}
          }
        }
      }
      if (!near) return;
      cand(p) = pi(PTAG,p);
      cdist(p) = 0.0;
      return;
    }
    Real dcell = fabs(pr(IPY,p) - y0)/mbsize.d_view(m).dx2;
    if (dcell >= dist) return;
    if (tsel > 0.0 || tselmax < 1.0e299) {   // [TRACK] changed: was if (tsel > 0.0)
      int ip = (pr(IPX,p) - mbsize.d_view(m).x1min)/mbsize.d_view(m).dx1 + is;
      int jp = js, kp = ks;
      if (multi_d) {jp = (pr(IPY,p) - mbsize.d_view(m).x2min)/mbsize.d_view(m).dx2 + js;}
      if (three_d) {kp = (pr(IPZ,p) - mbsize.d_view(m).x3min)/mbsize.d_view(m).dx3 + ks;}
      if (ip < is || ip >= is+nx1 || jp < js || jp >= js+nx2 || kp < ks || kp >= ks+nx3) {
        return;
      }
      Real temp = tunit*gm1*w0_(m,IEN,kp,jp,ip)/w0_(m,IDN,kp,jp,ip);
      // [TRACK] changed: also the upper limit track_sel_tmax. was: if (temp < tsel) return;
      if (temp < tsel || temp >= tselmax) return;
    }
    cand(p) = pi(PTAG,p);
    cdist(p) = dcell;
  });
  auto h_cand = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cand);
  auto h_cdist = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cdist);
  std::vector<int> local;
  std::vector<Real> local_d;
  for (int p=0; p<np; ++p) {
    if (h_cand(p) >= 0) {local.push_back(h_cand(p)); local_d.push_back(h_cdist(p));}
  }

  // 2. gather all candidates (tag and distance) on every rank (done once)
  std::vector<int> all = local;
  std::vector<Real> all_d = local_d;
#if MPI_PARALLEL_ENABLED
  int nranks = global_variable::nranks;
  int nloc = static_cast<int>(local.size());
  std::vector<int> counts(nranks), displs(nranks, 0);
  MPI_Allgather(&nloc, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  int ntot = 0;
  for (int r=0; r<nranks; ++r) {displs[r] = ntot; ntot += counts[r];}
  all.resize(ntot);
  all_d.resize(ntot);
  MPI_Allgatherv(local.data(), nloc, MPI_INT, all.data(), counts.data(), displs.data(),
                 MPI_INT, MPI_COMM_WORLD);
  MPI_Allgatherv(local_d.data(), nloc, MPI_ATHENA_REAL, all_d.data(), counts.data(),
                 displs.data(), MPI_ATHENA_REAL, MPI_COMM_WORLD);
#endif

  // 3. with a temperature cut, keep hot candidates within dist cells of the nearest one
  // [TRACK] changed, as in branch track_prtcl (d77d8839): window dmin + dist, and only in
  // plane mode. was: "keep only the row of cells nearest the interface",
  //   if (tsel > 0.0 && nall > 0) {... if (all_d[n] < dmin + 1.0) ...}
  int nall = static_cast<int>(all.size());
  int nall_search = nall;     // [TRACK] added: number of candidates found by the search
  if (smode == 0 && tsel > 0.0 && nall > 0) {
    Real dmin = *std::min_element(all_d.begin(), all_d.end());
    std::vector<int> kept;
    for (int n=0; n<nall; ++n) {
      if (all_d[n] < dmin + dist) {kept.push_back(all[n]);}
    }
    all.swap(kept);
  }

  // 4. sort and take track_n at even spacing (same result on every rank)
  std::sort(all.begin(), all.end());
  int ncand = static_cast<int>(all.size());
  track_nsel = std::min(track_n, ncand);
  track_tags_host.resize(track_nsel);
  for (int s=0; s<track_nsel; ++s) {
    track_tags_host[s] = all[(static_cast<int64_t>(s)*ncand)/track_nsel];
  }

  // 5. copy the chosen tags to the device and allocate the per-step buffer
  int nbuf = (track_nsel > 0) ? track_nsel : 1;
  track_tags = DvceArray1D<int>("track_tags", nbuf);
  auto h_tags = Kokkos::create_mirror_view(track_tags);
  for (int s=0; s<track_nsel; ++s) {h_tags(s) = track_tags_host[s];}
  Kokkos::deep_copy(track_tags, h_tags);
  // [TRACK] changed: 8 + nscal rows (the passive scalars of the host cell).
  // was: DvceArray2D<Real>("track_rec", 8, nbuf)
  track_rec = DvceArray2D<Real>("track_rec", 8 + track_nscal, nbuf);
  track_selected = true;

  // 6. file header
  // [TRACK] changed: describes the scalar mode too, and lists the scalar columns
  if (track_fp != nullptr) {
    Real tsel_t = pmy_pack->pmesh->time + pmy_pack->pmesh->dt;
    std::fprintf(track_fp, "# AthenaK per-step tracer history, selected at t = %.6e\n",
                 static_cast<double>(tsel_t));
    if (smode == 1) {
      std::fprintf(track_fp, "# %d of %d tracers with host cell %g <= scalar %d < %g and "
                   "%g <= T < %g K", track_nsel, ncand, static_cast<double>(smin),
                   track_sel_scalar, static_cast<double>(smax), static_cast<double>(tsel),
                   static_cast<double>(tselmax));
    } else if (smode == 2) {   // [TRACK] added: near_cold header
      std::fprintf(track_fp, "# %d of %d tracers with host cell %g <= T < %g K and a cell "
                   "with T < %g K within %d cells", track_nsel, ncand,
                   static_cast<double>(tsel), static_cast<double>(tselmax),
                   static_cast<double>(tcold), ncl);
    } else {
      std::fprintf(track_fp, "# %d of %d tracers within %g cells of y = %g",
                   track_nsel, ncand, static_cast<double>(dist), static_cast<double>(y0));
      if (tsel > 0.0) {
        std::fprintf(track_fp, ", T >= %g K, %d hot candidates in window",
                     static_cast<double>(tsel), nall_search);
      }
    }
    std::fprintf(track_fp, "\n# tags:");
    for (int s=0; s<track_nsel; ++s) {std::fprintf(track_fp, " %d", track_tags_host[s]);}
    std::fprintf(track_fp, "\n# columns: time dt cycle tag x y z rho press T_K hop");
    for (int n=0; n<track_nscal; ++n) {std::fprintf(track_fp, " s%d", n);}
    std::fprintf(track_fp, "\n# hop: 0 = stayed, 1/2 = -x/+x, 3/4 = -y/+y, 5/6 = -z/+z\n");
    if (track_nscal > 0) {
      std::fprintf(track_fp, "# sN = passive scalar N of the host cell (clumps: s0 = cloud "
                   "fraction C, s1 = X-ray age if <problem>/xage = true)\n");
    }
    std::fflush(track_fp);
  }
  // [TRACK] changed: names the parameters of the active mode, the time, and that only
  // this window is affected. was: "... (track_dist, track_sel_tmin); history disabled"
  if (track_nsel == 0 && global_variable::my_rank == 0) {
    std::cout << "[TRACK] WARNING: no tracers match the selection at t = "
              << pmy_pack->pmesh->time + pmy_pack->pmesh->dt << " ("
              << ((smode == 1) ? "track_sel_scalar/smin/smax, track_sel_tmin/tmax"
                  : (smode == 2) ? "track_sel_tmin/tmax, track_sel_tcold, track_sel_ncell"
                                 : "track_y0, track_dist, track_sel_tmin/tmax")
              << "); nothing recorded "
              << (track_win_t0.empty() ? "for the rest of the run" : "in this window")
              << std::endl;
  }
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Particles::RecordTrack
//! \brief [TRACK] Task run once per step, at the end of "after_timeintegrator", i.e.
//! after the tracers have hopped and before the driver advances time, so the state
//! recorded is the state at time + dt.

TaskStatus Particles::RecordTrack(Driver *pdriver, int stage) {
  if (track_events) {RecordBandEvents();}
  if (track_on) {RecordTrackedHistory();}
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void Particles::RecordTrackedHistory
//! \brief [TRACK] Write position, cell rho, P, T and the hop direction of each tracked
//! tracer to <basename>.track.txt.

void Particles::RecordTrackedHistory() {
  // [TRACK] changed: select at the first step ending at t >= track_sel_time (default 0,
  // i.e. the first step, as before), or, with track_windows, make a new selection at the
  // start of each window and stop recording at its end.
  // was: if (!track_selected) {SelectTrackedParticles();}
  const Real tnow = pmy_pack->pmesh->time + pmy_pack->pmesh->dt;
  if (!track_win_t0.empty()) {
    const int nwin = static_cast<int>(track_win_t0.size());
    // close the active window once it has ended
    if (track_selected && tnow > track_win_t0[track_win_k] + track_win_len) {
      if (track_fp != nullptr) {
        std::fprintf(track_fp, "# window %d ended at t = %.6e\n", track_win_k,
                     static_cast<double>(tnow));
        std::fflush(track_fp);
      }
      track_selected = false;
      track_nsel = 0;
      ++track_win_k;
    }
    if (!track_selected) {
      // skip windows already over (e.g. after a restart), then wait for the next one
      while (track_win_k < nwin && tnow > track_win_t0[track_win_k] + track_win_len) {
        ++track_win_k;
      }
      if (track_win_k >= nwin || tnow < track_win_t0[track_win_k]) return;
      if (track_fp != nullptr) {
        std::fprintf(track_fp, "# window %d: %.6e <= t <= %.6e\n", track_win_k,
                     static_cast<double>(track_win_t0[track_win_k]),
                     static_cast<double>(track_win_t0[track_win_k] + track_win_len));
      }
      SelectTrackedParticles();
    }
  } else if (!track_selected) {
    if (tnow < track_sel_time) return;
    SelectTrackedParticles();
  }
  int ncycle = pmy_pack->pmesh->ncycle;
  if (track_nsel == 0 || (ncycle + 1) % track_dcycle != 0) {
    return;
  }

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  bool multi_d = pmy_pack->pmesh->multi_d;
  bool three_d = pmy_pack->pmesh->three_d;
  auto &mbsize = pmy_pack->pmb->mb_size;
  auto &pi = prtcl_idata;
  auto &pr = prtcl_rdata;
  int gids = pmy_pack->gids;
  int nmb = pmy_pack->nmb_thispack;
  int np = nprtcl_thispack;
  bool use_hydro = (pmy_pack->phydro != nullptr);
  auto &w0_ = use_hydro ? pmy_pack->phydro->w0 : pmy_pack->pmhd->w0;
  Real gm1 = (use_hydro ? pmy_pack->phydro->peos->eos_data.gamma
                        : pmy_pack->pmhd->peos->eos_data.gamma) - 1.0;
  Real tunit = track_temp_unit;
  int nsel = track_nsel;
  auto &tags = track_tags;
  auto &rec = track_rec;
  // [TRACK] added: passive scalars of the host cell are written as extra columns
  const int nsc = track_nscal;
  const int nhyd = use_hydro ? pmy_pack->phydro->nhydro : pmy_pack->pmhd->nmhd;
  const int nrow = 8 + nsc;

  // 1. each rank fills the rows of the tracked tracers it owns; the others stay 0
  Kokkos::deep_copy(rec, 0.0);
  par_for("track_record", DevExeSpace(), 0, (np-1),
  KOKKOS_LAMBDA(const int p) {
    // [TRACK] changed: binary search (tags are sorted ascending at selection), so the
    // cost does not grow with track_n for ~1e7 tracers. was: a linear scan
    //   for (int n=0; n<nsel; ++n) {if (tags(n) == pi(PTAG,p)) {s = n; break;}}
    int s = -1;
    const int tg = pi(PTAG,p);
    int lo = 0, hi = nsel - 1;
    while (lo <= hi) {
      const int mid = (lo + hi)/2;
      if (tags(mid) == tg) {s = mid; break;}
      if (tags(mid) < tg) {lo = mid + 1;} else {hi = mid - 1;}
    }
    if (s < 0) return;
    int m = pi(PGID,p) - gids;
    if (m < 0 || m >= nmb) return;
    // host cell, computed exactly as in PushLagrangianMC
    int ip = (pr(IPX,p) - mbsize.d_view(m).x1min)/mbsize.d_view(m).dx1 + is;
    int jp = js, kp = ks;
    if (multi_d) {jp = (pr(IPY,p) - mbsize.d_view(m).x2min)/mbsize.d_view(m).dx2 + js;}
    if (three_d) {kp = (pr(IPZ,p) - mbsize.d_view(m).x3min)/mbsize.d_view(m).dx3 + ks;}
    if (ip < is || ip >= is+nx1 || jp < js || jp >= js+nx2 || kp < ks || kp >= ks+nx3) {
      return;
    }
    Real rho = w0_(m,IDN,kp,jp,ip);
    Real prs = gm1*w0_(m,IEN,kp,jp,ip);    // w0(IEN) is internal energy density
    int lm = pi(PLASTMOVE,p);
    rec(0,s) = pr(IPX,p);
    rec(1,s) = pr(IPY,p);
    rec(2,s) = pr(IPZ,p);
    rec(3,s) = rho;
    rec(4,s) = prs;
    rec(5,s) = tunit*prs/rho;              // same formula as the ISM cooling
    rec(6,s) = (lm >= 0) ? static_cast<Real>(lm % 8) : -1.0;
    rec(7,s) = 1.0;                        // "found" flag
    // [TRACK] added: host-cell passive scalars (clumps: C, X-ray age)
    for (int n=0; n<nsc; ++n) {rec(8 + n, s) = w0_(m, nhyd + n, kp, jp, ip);}
  });

  // 2. copy the small buffer to the host and sum it onto rank 0
  // [TRACK] changed: nrow = 8 + nsc rows. was: 8 everywhere below
  auto h_rec = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rec);
  int nval = nrow*nsel;
  std::vector<Real> buf(nval), gbuf(nval);
  for (int f=0; f<nrow; ++f) {
    for (int s=0; s<nsel; ++s) {buf[f*nsel + s] = h_rec(f,s);}
  }
#if MPI_PARALLEL_ENABLED
  MPI_Reduce(buf.data(), gbuf.data(), nval, MPI_ATHENA_REAL, MPI_SUM, 0, MPI_COMM_WORLD);
#else
  gbuf = buf;
#endif

  // 3. rank 0 writes one line per tracer that is still in the domain
  if (track_fp != nullptr) {
    double t_end = static_cast<double>(pmy_pack->pmesh->time + pmy_pack->pmesh->dt);
    double dt = static_cast<double>(pmy_pack->pmesh->dt);
    for (int s=0; s<nsel; ++s) {
      Real found = gbuf[7*nsel + s];
      if (found < 0.5) continue;           // tracer has left through an outflow boundary
      if (found > 1.5) {
        std::cout << "[TRACK] WARNING: tag " << track_tags_host[s] << " found "
                  << found << " times at cycle " << ncycle + 1 << std::endl;
      }
      // [TRACK] changed: the "\n" is written after the new scalar columns.
      // was: the same format string ending in "%d\n"
      std::fprintf(track_fp, "%.10e %.4e %d %d %.6e %.6e %.6e %.6e %.6e %.6e %d",
                   t_end, dt, ncycle + 1, track_tags_host[s],
                   static_cast<double>(gbuf[0*nsel + s]),
                   static_cast<double>(gbuf[1*nsel + s]),
                   static_cast<double>(gbuf[2*nsel + s]),
                   static_cast<double>(gbuf[3*nsel + s]),
                   static_cast<double>(gbuf[4*nsel + s]),
                   static_cast<double>(gbuf[5*nsel + s]),
                   static_cast<int>(gbuf[6*nsel + s]));
      // [TRACK] added: host-cell passive scalars (s0 = C, s1 = X-ray age in clumps)
      for (int n=0; n<nsc; ++n) {
        std::fprintf(track_fp, " %.6e", static_cast<double>(gbuf[(8 + n)*nsel + s]));
      }
      std::fprintf(track_fp, "\n");
    }
    if (((ncycle + 1)/track_dcycle) % 100 == 0) {std::fflush(track_fp);}
  }
}

//----------------------------------------------------------------------------------------
//! \fn void Particles::RecordBandEvents
//! \brief [TRACK] Every step, for EVERY tracer: look up the temperature of its cell and
//! update two stored values that travel with the tracer between MeshBlocks and ranks:
//!   prtcl_rdata(IPTIN): -1 = outside the band
//!                       -2 = already in band when logging started (entry unknown)
//!                      >= 0 = in band since this time
//!   prtcl_idata(PSIDE): side of the band where the tracer was last seen outside it
//!                       (+1 hot, -1 cold, 0 unknown). While the tracer is in the band
//!                       this still holds the side it ENTERED from.
//! When a tracer leaves the band, its residence time t_out - t_in is added to a running
//! histogram (count and tracer mass) in one of four classes set by entry and exit side.
//! Nothing is written per visit unless track_events_raw = true.

void Particles::RecordBandEvents() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  bool multi_d = pmy_pack->pmesh->multi_d;
  bool three_d = pmy_pack->pmesh->three_d;
  auto &mbsize = pmy_pack->pmb->mb_size;
  auto &pi = prtcl_idata;
  auto &pr = prtcl_rdata;
  int gids = pmy_pack->gids;
  int nmb = pmy_pack->nmb_thispack;
  int np = nprtcl_thispack;
  bool use_hydro = (pmy_pack->phydro != nullptr);
  auto &w0_ = use_hydro ? pmy_pack->phydro->w0 : pmy_pack->pmhd->w0;
  Real gm1 = (use_hydro ? pmy_pack->phydro->peos->eos_data.gamma
                        : pmy_pack->pmhd->peos->eos_data.gamma) - 1.0;
  Real tunit = track_temp_unit;
  Real tlo = track_tlo, thi = track_thi;
  Real t_end = pmy_pack->pmesh->time + pmy_pack->pmesh->dt;
  bool first = !track_events_init;
  bool raw = track_events_raw;

  // histogram bins: log-spaced between track_hist_rmin and track_hist_rmax
  int nbins = track_hist_nbins;
  Real lrmin = std::log10(track_hist_rmin);
  Real dlr = (std::log10(track_hist_rmax) - lrmin)/static_cast<Real>(nbins);
  auto &hist = track_hist;
  const int ncls = track_ncls;             // [BND] added: 9 classes

  if (raw) {
    // at most one exit per tracer per step, so np rows is always enough
    if (track_evbuf.extent_int(0) < np) {Kokkos::realloc(track_evbuf, np, 4);}
    Kokkos::deep_copy(track_evcount, 0);
  }
  auto &evb = track_evbuf;
  auto &evn = track_evcount;

  // [AGE] added: this block is new. Sets up the current-age diagnostics when
  // particles/track_agehist = true: (re)allocates the per-cell scratch array track_cellsum
  // if the MeshBlock count changed (AMR) and zeroes it every step. Inside the loop below,
  // each in-band tracer adds m*dt to curve B at its current age and m, m*a, m*a^2 to its
  // host cell (used for curve D and the B moments in AccumulateCellMeanAges); each
  // completed visit adds to curve C. With track_agehist = false nothing below changes.
  const bool agehist = track_agehist;
  const Real dt = pmy_pack->pmesh->dt;
  const int oB = age_nB;
  const int oC = agehist ? AgeOffC() : 0;
  if (agehist) {
    if (track_cellsum.extent_int(0) != nmb || track_cellsum.extent_int(2) != nx3 ||
        track_cellsum.extent_int(3) != nx2 || track_cellsum.extent_int(4) != nx1) {
      track_cellsum = DvceArray5D<Real>("track_cellsum", nmb, 4, nx3, nx2, nx1);
    }
    Kokkos::deep_copy(track_cellsum, 0.0);
  }
  auto acc  = track_age;
  auto csum = track_cellsum;

  // [HYST] added: this block is new. Settings for the t_min and margin visit rules (see
  // particles.hpp). hcopy: first call after a restart from a file without their state:
  // start them from the raw state (IPTIN, PSIDE), so visits in progress continue.
  const bool hyst = track_hyst;
  const bool hcopy = hyst && !first && !track_hyst_init;
  const Real htmin = track_hyst_tmin;
  const Real wlo = track_tlo*std::pow(10.0, -track_hyst_dex_lo);
  const Real whi = track_thi*std::pow(10.0, track_hyst_dex_hi);
  auto ht = track_hist_tmin;
  auto hm = track_hist_marg;

  par_for("track_events", DevExeSpace(), 0, (np-1),
  KOKKOS_LAMBDA(const int p) {
    // [HYST] added: copy the raw state into the t_min / margin state (see hcopy above)
    if (hcopy && pr(IPTIN,p) > -2.5) {
      pr(IPTIN_T,p) = pr(IPTIN,p);
      pr(IPTEX_T,p) = -1.0;
      pi(PSIDE_T,p) = pi(PSIDE,p);
      pi(PXSIDE_T,p) = 0;
      pr(IPTIN_M,p) = pr(IPTIN,p);
      pi(PSIDE_M,p) = pi(PSIDE,p);
    }
    // [BND] changed: a tracer that left the domain this step was frozen in the particle
    // exchange (bvals_part.cpp), which runs before this task, but it still carries its
    // IPTIN / PSIDE. If it was in the band, its visit ended at the boundary: log it with
    // exit side "boundary" (exit index 2). Then set IPTIN = -3 ("frozen, done") so it is
    // never logged twice, and so InjectAtBoundaries knows the slot may be reused.
    // was:
    //   if (pi(PLASTMOVE,p) < 0) return;   // frozen: left through the outflow boundary
    //   (the visit of a tracer that left while in the band was silently dropped)
    if (pi(PLASTMOVE,p) < 0) {
      Real tinf = pr(IPTIN,p);
      if (tinf > -2.5) {                   // not yet handled
        int entry = pi(PSIDE,p);
        if (!first && tinf >= 0.0 && entry != 0) {
          int e = (entry == 1) ? 0 : ((entry == -1) ? 1 : 2);
          int cls = 3*e + 2;
          Real res = t_end - tinf;
          int bin = static_cast<int>((log10(res) - lrmin)/dlr);
          bin = (bin < 0) ? 0 : ((bin >= nbins) ? nbins - 1 : bin);
          Kokkos::atomic_add(&hist(cls, bin), 1.0);
          Kokkos::atomic_add(&hist(ncls + cls, bin), pr(IPM,p));
          // [AGE] added: curve C for a visit that ended at the domain boundary (same
          // class cls and duration res as the reshist entry just above)
          if (agehist) {
            AddSurvival(acc, oC + cls*nbins, res, pr(IPM,p), lrmin, dlr, nbins);
          }
          if (raw) {
            int n = Kokkos::atomic_fetch_add(&evn(), 1);
            evb(n,0) = static_cast<Real>(pi(PTAG,p));
            evb(n,1) = tinf;
            evb(n,2) = t_end;
            evb(n,3) = 2.0;
          }
        }
        // [HYST] added: close the t_min and margin visits of a tracer that left the
        // domain. t_min: if its exit was still provisional, the visit ended at that exit
        // (normal hot/cold exit class); if it was in the band, it ended at the boundary.
        // margin: an open visit ends at the boundary. Done here, before IPTIN = -3, so a
        // slot is only reused (InjectAtBoundaries) after all three rules have logged it.
        if (hyst && !first) {
          const Real mp = pr(IPM,p);
          const Real tT = pr(IPTIN_T,p);
          const int eT = pi(PSIDE_T,p);
          if (tT >= 0.0 && eT != 0) {
            const Real tex = pr(IPTEX_T,p);
            if (tex >= 0.0) {
              const int cls = 3*EntryIndex(eT) + ((pi(PXSIDE_T,p) == 1) ? 0 : 1);
              LogVisit(ht, cls, tex - tT, mp, lrmin, dlr, nbins, ncls);
            } else {
              LogVisit(ht, 3*EntryIndex(eT) + 2, t_end - tT, mp, lrmin, dlr, nbins, ncls);
            }
          }
          const Real tM = pr(IPTIN_M,p);
          const int eM = pi(PSIDE_M,p);
          if (tM >= 0.0 && eM != 0) {
            LogVisit(hm, 3*EntryIndex(eM) + 2, t_end - tM, mp, lrmin, dlr, nbins, ncls);
          }
        }
        pr(IPTIN,p) = -3.0;
      }
      return;
    }
    int m = pi(PGID,p) - gids;
    if (m < 0 || m >= nmb) return;
    int ip = (pr(IPX,p) - mbsize.d_view(m).x1min)/mbsize.d_view(m).dx1 + is;
    int jp = js, kp = ks;
    if (multi_d) {jp = (pr(IPY,p) - mbsize.d_view(m).x2min)/mbsize.d_view(m).dx2 + js;}
    if (three_d) {kp = (pr(IPZ,p) - mbsize.d_view(m).x3min)/mbsize.d_view(m).dx3 + ks;}
    if (ip < is || ip >= is+nx1 || jp < js || jp >= js+nx2 || kp < ks || kp >= ks+nx3) {
      return;
    }
    Real temp = tunit*gm1*w0_(m,IEN,kp,jp,ip)/w0_(m,IDN,kp,jp,ip);
    bool inband = (temp >= tlo && temp < thi);
    int side = (temp >= thi) ? 1 : -1;     // only meaningful when outside the band
    Real tin = pr(IPTIN,p);

    if (first) {                           // first call: set the state, log nothing
      pr(IPTIN,p) = inband ? -2.0 : -1.0;
      pi(PSIDE,p) = inband ? 0 : side;
      // [HYST] added: same initial state for the t_min and margin rules
      if (hyst) {
        pr(IPTIN_T,p) = pr(IPTIN,p);
        pr(IPTEX_T,p) = -1.0;
        pi(PSIDE_T,p) = pi(PSIDE,p);
        pi(PXSIDE_T,p) = 0;
        pr(IPTIN_M,p) = pr(IPTIN,p);
        pi(PSIDE_M,p) = pi(PSIDE,p);
      }
      return;
    }

    // [HYST] added: this block is new; it only touches the t_min / margin slots, so the
    // raw logic below is unchanged. State values as for IPTIN: >= 0 open since then,
    // -2 open with unknown entry (never logged), -1 not in a visit.
    if (hyst) {
      const Real mp = pr(IPM,p);
      // ---- t_min: an exit is provisional until the tracer has stayed out for htmin ----
      const Real tT = pr(IPTIN_T,p);
      if (tT > -0.5 || tT < -1.5) {                       // visit open
        const Real tex = pr(IPTEX_T,p);
        if (tex >= 0.0) {                                 // exit pending
          if (inband) {
            pr(IPTEX_T,p) = -1.0;                         // back in time: same visit
          } else if (t_end - tex >= htmin) {              // stayed out: visit ended at tex
            const int eT = pi(PSIDE_T,p);
            if (tT >= 0.0 && eT != 0) {
              const int cls = 3*EntryIndex(eT) + ((pi(PXSIDE_T,p) == 1) ? 0 : 1);
              LogVisit(ht, cls, tex - tT, mp, lrmin, dlr, nbins, ncls);
            }
            pr(IPTIN_T,p) = -1.0;
            pr(IPTEX_T,p) = -1.0;
            pi(PSIDE_T,p) = side;
          }
        } else if (!inband) {                             // first step out: provisional
          pr(IPTEX_T,p) = t_end;
          pi(PXSIDE_T,p) = side;
        }
      } else {                                            // not in a visit
        if (inband) {
          pr(IPTIN_T,p) = t_end;                          // PSIDE_T keeps the entry side
        } else {
          pi(PSIDE_T,p) = side;
        }
      }
      // ---- margin: open on entering the band, close on leaving the wider band ----
      const Real tM = pr(IPTIN_M,p);
      if (tM > -0.5 || tM < -1.5) {                       // visit open
        if (!(temp >= wlo && temp < whi)) {               // left the wide band
          const int eM = pi(PSIDE_M,p);
          if (tM >= 0.0 && eM != 0) {
            const int cls = 3*EntryIndex(eM) + ((side == 1) ? 0 : 1);
            LogVisit(hm, cls, t_end - tM, mp, lrmin, dlr, nbins, ncls);
          }
          pr(IPTIN_M,p) = -1.0;
          pi(PSIDE_M,p) = side;
        }
      } else {                                            // not in a visit
        if (inband) {
          pr(IPTIN_M,p) = t_end;                          // PSIDE_M keeps the entry side
        } else {
          pi(PSIDE_M,p) = side;                           // last side seen outside band
        }
      }
    }
    if (inband) {
      if (tin < -0.5 && tin > -1.5) {pr(IPTIN,p) = t_end;}   // entered this step
      // PSIDE is left alone: it keeps the side the tracer entered from
      // [AGE] added: curve B and host-cell sums for curve D. Uses IPTIN AFTER the update
      // above, so a tracer that entered this step has age 0. Read-only on tracer data.
      if (agehist) {
        const Real tnow = pr(IPTIN,p);
        const Real mp = pr(IPM,p);
        const int kc = kp - ks, jc = jp - js, ic = ip - is;
        if (tnow >= 0.0) {
          const Real a = t_end - tnow;
          Kokkos::atomic_add(&acc(oB + AgeBin(a, lrmin, dlr, nbins)), mp*dt);
          Kokkos::atomic_add(&csum(m,0,kc,jc,ic), mp);
          Kokkos::atomic_add(&csum(m,1,kc,jc,ic), mp*a);
          Kokkos::atomic_add(&csum(m,2,kc,jc,ic), mp*a*a);
        } else {       // IPTIN = -2: in band since logging started, entry time unknown
          Kokkos::atomic_add(&csum(m,3,kc,jc,ic), mp);
        }
      }
    } else {
      if (tin >= 0.0) {                    // left this step: this visit is complete
        int entry = pi(PSIDE,p);
        if (entry != 0) {
          // [BND] changed: 3 entry sides (hot, cold, boundary = injected in band) and
          // class = 3*entry + exit. was:
          //   int cls = 2*((entry == 1) ? 0 : 1) + ((side == 1) ? 0 : 1);
          //   ... hist(4 + cls, bin) ...
          int e = (entry == 1) ? 0 : ((entry == -1) ? 1 : 2);
          int cls = 3*e + ((side == 1) ? 0 : 1);
          Real res = t_end - tin;
          int bin = static_cast<int>((log10(res) - lrmin)/dlr);
          bin = (bin < 0) ? 0 : ((bin >= nbins) ? nbins - 1 : bin);  // edges clamp
          Kokkos::atomic_add(&hist(cls, bin), 1.0);
          Kokkos::atomic_add(&hist(ncls + cls, bin), pr(IPM,p));
          // [AGE] added: curve C for a visit that ended by leaving the band (same class
          // cls and duration res as the reshist entry just above)
          if (agehist) {
            AddSurvival(acc, oC + cls*nbins, res, pr(IPM,p), lrmin, dlr, nbins);
          }
        }
        if (raw) {
          int n = Kokkos::atomic_fetch_add(&evn(), 1);
          evb(n,0) = static_cast<Real>(pi(PTAG,p));
          evb(n,1) = tin;
          evb(n,2) = t_end;
          evb(n,3) = static_cast<Real>(side);
        }
      }
      pr(IPTIN,p) = -1.0;
      pi(PSIDE,p) = side;
    }
  });
  track_events_init = true;
  // [AGE] added: once the per-cell tracer sums are complete, loop over band cells to fill
  // curve D and the B moments (skipped on the first call, when nothing was accumulated)
  if (agehist && !first) {AccumulateCellMeanAges(dt);}
  // [HYST] added: state of the t_min / margin rules is now set; add this step's mass in
  // open visits to the Little's-law integrals
  if (hyst) {
    track_hyst_init = true;
    if (!first) {AccumulateOpenMass(dt);}
  }

  // optional raw log: copy only the rows that were filled and append them
  if (raw) {
    int nev = 0;
    Kokkos::deep_copy(nev, track_evcount);
    if (nev > 0) {
      auto sub = Kokkos::subview(track_evbuf, std::make_pair(0, nev), Kokkos::ALL);
      auto h_ev = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sub);
      for (int n=0; n<nev; ++n) {
        std::fprintf(track_evfp, "%d %.10e %.10e %d\n", static_cast<int>(h_ev(n,0)),
                     static_cast<double>(h_ev(n,1)), static_cast<double>(h_ev(n,2)),
                     static_cast<int>(h_ev(n,3)));
      }
    }
    if ((pmy_pack->pmesh->ncycle + 1) % 100 == 0) {std::fflush(track_evfp);}
  }

  // write (and reset) the histogram every track_hist_dt
  if (track_hist_next < 0.0) {
    track_hist_next = (std::floor(t_end/track_hist_dt) + 1.0)*track_hist_dt;
  }
  if (t_end >= track_hist_next) {WriteResidenceHistogram(t_end);}
}

//----------------------------------------------------------------------------------------
//! \fn void Particles::WriteResidenceHistogram
//! \brief [TRACK] Sum the histogram over all ranks, add the tracer mass and number now in
//! the band, write one line to <basename>.reshist.txt and reset the histogram. Each line
//! holds only the visits that ended since the previous line, so any time range can be
//! summed afterwards (e.g. to drop the initial transient).

void Particles::WriteResidenceHistogram(Real t_end) {
  auto &pr = prtcl_rdata;
  auto &pi = prtcl_idata;
  int np = nprtcl_thispack;
  int nbins = track_hist_nbins;

  // tracer mass and number currently in the band (IPTIN >= 0 or IPTIN = -2)
  Real mband = 0.0, nband = 0.0;
  Kokkos::parallel_reduce("track_mband", Kokkos::RangePolicy<>(DevExeSpace(), 0, np),
  KOKKOS_LAMBDA(const int p, Real &msum, Real &nsum) {
    Real tin = pr(IPTIN,p);
    if (pi(PLASTMOVE,p) >= 0 && (tin > -0.5 || tin < -1.5)) {
      msum += pr(IPM,p);
      nsum += 1.0;
    }
  }, mband, nband);

  auto h_hist = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), track_hist);
  const int ncls = track_ncls;   // [BND] added; was: 4 classes, 8 rows
  int nval = 2*ncls*nbins + 2;   // [BND] was: int nval = 8*nbins + 2;
  std::vector<Real> buf(nval), gbuf(nval);
  buf[0] = mband;
  buf[1] = nband;
  for (int r=0; r<2*ncls; ++r) {   // [BND] was: for (int r=0; r<8; ++r) {
    for (int b=0; b<nbins; ++b) {buf[2 + r*nbins + b] = h_hist(r,b);}
  }
#if MPI_PARALLEL_ENABLED
  MPI_Reduce(buf.data(), gbuf.data(), nval, MPI_ATHENA_REAL, MPI_SUM, 0, MPI_COMM_WORLD);
#else
  gbuf = buf;
#endif

  if (track_histfp != nullptr) {
    Real interval = t_end - (track_hist_next - track_hist_dt);
    std::fprintf(track_histfp, "%.8e %.8e %.6e %.0f", static_cast<double>(t_end),
                 static_cast<double>(interval), static_cast<double>(gbuf[0]),
                 static_cast<double>(gbuf[1]));
    // [BND] was: n<4*nbins (counts) and n=4*nbins..8*nbins (mass)
    for (int n=0; n<ncls*nbins; ++n) {
      std::fprintf(track_histfp, " %.0f", static_cast<double>(gbuf[2 + n]));
    }
    for (int n=ncls*nbins; n<2*ncls*nbins; ++n) {
      std::fprintf(track_histfp, " %.6e", static_cast<double>(gbuf[2 + n]));
    }
    std::fprintf(track_histfp, "\n");
    std::fflush(track_histfp);
  }

  Kokkos::deep_copy(track_hist, 0.0);
  // [AGE] added: write (and reset) <basename>.agehist.txt at the same times and with the
  // same interval as this reshist row, so rows of the two files line up one to one
  if (track_agehist) {
    WriteAgeHistogram(t_end, t_end - (track_hist_next - track_hist_dt));
  }
  // [HYST] added: write (and reset) the t_min / margin histograms and the Little's-law
  // integrals on the same rows as this reshist row
  if (track_hyst) {
    WriteHystHistograms(t_end, t_end - (track_hist_next - track_hist_dt));
  }
  while (track_hist_next <= t_end) {track_hist_next += track_hist_dt;}
}

//----------------------------------------------------------------------------------------
//! \fn void Particles::AccumulateCellMeanAges
//! \brief [AGE] added: new function. Curve D and the B moments. Loops over the active cells whose (end of
//! step) temperature is in the band -- the same w0 test RecordBandEvents applies to each
//! tracer's host cell, so every in-band tracer lies in one of these cells. For each:
//!   abar_c = sum m a / sum m over its known-age tracers,
//! histogrammed with weight M_c*dt (D_Hc) and tracer mass*dt (D_Hp). Band cells without
//! any tracer, or with only unknown-age tracers, are NOT dropped: their M_c*dt goes to
//! D_Mc_empty / D_Mc_unk so the missing fraction can be checked.
//! Layout of track_age at oD = AgeOffD():
//!   oD+0 D_Mc  oD+1 D_McA  oD+2 D_Mc_empty  oD+3 D_Mp  oD+4 D_MpA  oD+5 D_MpA2
//!   oD+6 D_Mc_unk  oD+7.. D_Hc[nb]  oD+7+nb.. D_Hp[nb]

void Particles::AccumulateCellMeanAges(Real dt) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  auto &mbsize = pmy_pack->pmb->mb_size;
  bool use_hydro = (pmy_pack->phydro != nullptr);
  auto &w0_ = use_hydro ? pmy_pack->phydro->w0 : pmy_pack->pmhd->w0;
  const Real gm1 = (use_hydro ? pmy_pack->phydro->peos->eos_data.gamma
                              : pmy_pack->pmhd->peos->eos_data.gamma) - 1.0;
  const Real tunit = track_temp_unit;
  const Real tlo = track_tlo, thi = track_thi;
  const int nb = track_hist_nbins;
  const Real lrmin = std::log10(track_hist_rmin);
  const Real dlr = (std::log10(track_hist_rmax) - lrmin)/static_cast<Real>(nb);
  const int oD = AgeOffD();
  auto acc  = track_age;
  auto csum = track_cellsum;

  par_for("age_cellmean", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real d = w0_(m,IDN,k,j,i);
    const Real temp = tunit*gm1*w0_(m,IEN,k,j,i)/d;
    if (!(temp >= tlo && temp < thi)) return;
    const int kc = k - ks, jc = j - js, ic = i - is;
    const Real sm  = csum(m,0,kc,jc,ic);
    const Real sma = csum(m,1,kc,jc,ic);
    const Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2*mbsize.d_view(m).dx3;
    const Real mcdt = d*vol*dt;
    // B moments (curve B histogram itself is filled per tracer)
    if (sm > 0.0) {
      Kokkos::atomic_add(&acc(0), sm*dt);
      Kokkos::atomic_add(&acc(1), sma*dt);
      Kokkos::atomic_add(&acc(2), csum(m,2,kc,jc,ic)*dt);
    }
    if (csum(m,3,kc,jc,ic) > 0.0) {Kokkos::atomic_add(&acc(3), csum(m,3,kc,jc,ic)*dt);}
    // D
    if (sm > 0.0) {
      const Real ab = sma/sm;
      const int b = AgeBin(ab, lrmin, dlr, nb);
      Kokkos::atomic_add(&acc(oD + 0), mcdt);
      Kokkos::atomic_add(&acc(oD + 1), mcdt*ab);
      Kokkos::atomic_add(&acc(oD + 3), sm*dt);
      Kokkos::atomic_add(&acc(oD + 4), sm*dt*ab);
      Kokkos::atomic_add(&acc(oD + 5), sm*dt*ab*ab);
      Kokkos::atomic_add(&acc(oD + 7 + b), mcdt);
      Kokkos::atomic_add(&acc(oD + 7 + nb + b), sm*dt);
    } else if (csum(m,3,kc,jc,ic) > 0.0) {
      Kokkos::atomic_add(&acc(oD + 6), mcdt);
    } else {
      Kokkos::atomic_add(&acc(oD + 2), mcdt);
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn void Particles::WriteAgeHistogram
//! \brief [AGE] added: new function. Sum track_age over ranks, rank 0 appends one line to
//! <basename>.agehist.txt (column list in its header), then reset. Called from
//! WriteResidenceHistogram, so rows line up with reshist rows.

void Particles::WriteAgeHistogram(Real t_end, Real interval) {
  const int nv = AgeSize();
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), track_age);
  std::vector<Real> buf(h.data(), h.data() + nv), gbuf(nv);
#if MPI_PARALLEL_ENABLED
  MPI_Reduce(buf.data(), gbuf.data(), nv, MPI_ATHENA_REAL, MPI_SUM, 0, MPI_COMM_WORLD);
#else
  gbuf = buf;
#endif
  if (track_agefp != nullptr) {
    std::fprintf(track_agefp, "%.8e %.8e", static_cast<double>(t_end),
                 static_cast<double>(interval));
    for (int v=0; v<nv; ++v) {
      std::fprintf(track_agefp, " %.6e", static_cast<double>(gbuf[v]));
    }
    std::fprintf(track_agefp, "\n");
    std::fflush(track_agefp);
  }
  Kokkos::deep_copy(track_age, 0.0);
}

//----------------------------------------------------------------------------------------
//! \fn void Particles::AccumulateOpenMass
//! \brief [HYST] added: new function. Adds (mass in an open visit)*dt for the raw,
//! t_min and margin rules to this rank's track_lit. "Open" includes visits with unknown
//! entry (state -2) and, for t_min, visits whose exit is still provisional. With
//! Little's law, <mass open> = (visit mass rate) * <tau> for each rule.

void Particles::AccumulateOpenMass(Real dt) {
  auto pr = prtcl_rdata;
  auto pi = prtcl_idata;
  const int np = nprtcl_thispack;
  Real s0 = 0.0, s1 = 0.0, s2 = 0.0;
  Kokkos::parallel_reduce("track_openmass", Kokkos::RangePolicy<>(DevExeSpace(), 0, np),
  KOKKOS_LAMBDA(const int p, Real &a0, Real &a1, Real &a2) {
    if (pi(PLASTMOVE,p) < 0) return;
    const Real mp = pr(IPM,p);
    const Real t0 = pr(IPTIN,p), t1 = pr(IPTIN_T,p), t2 = pr(IPTIN_M,p);
    if (t0 > -0.5 || (t0 < -1.5 && t0 > -2.5)) {a0 += mp;}
    if (t1 > -0.5 || (t1 < -1.5 && t1 > -2.5)) {a1 += mp;}
    if (t2 > -0.5 || (t2 < -1.5 && t2 > -2.5)) {a2 += mp;}
  }, s0, s1, s2);
  track_lit[0] += s0*dt;
  track_lit[1] += s1*dt;
  track_lit[2] += s2*dt;
}

//----------------------------------------------------------------------------------------
//! \fn void Particles::WriteHystHistograms
//! \brief [HYST] added: new function. Same as WriteResidenceHistogram for the t_min and
//! margin histograms (one row each, same columns as reshist, with m_band/n_band replaced
//! by the mass/number in an open visit), plus one row of the Little's-law integrals.
//! Called from WriteResidenceHistogram, so rows line up with reshist rows.

void Particles::WriteHystHistograms(Real t_end, Real interval) {
  auto pr = prtcl_rdata;
  auto pi = prtcl_idata;
  const int np = nprtcl_thispack;
  const int nbins = track_hist_nbins;
  const int ncls = track_ncls;
  const int nh = 2*ncls*nbins;

  // mass and number in an open visit now, for t_min (0, 1) and margin (2, 3)
  Real mT = 0.0, nT = 0.0, mM = 0.0, nM = 0.0;
  Kokkos::parallel_reduce("track_hyst_open", Kokkos::RangePolicy<>(DevExeSpace(), 0, np),
  KOKKOS_LAMBDA(const int p, Real &a0, Real &a1, Real &a2, Real &a3) {
    if (pi(PLASTMOVE,p) < 0) return;
    const Real t1 = pr(IPTIN_T,p), t2 = pr(IPTIN_M,p);
    if (t1 > -0.5 || (t1 < -1.5 && t1 > -2.5)) {a0 += pr(IPM,p); a1 += 1.0;}
    if (t2 > -0.5 || (t2 < -1.5 && t2 > -2.5)) {a2 += pr(IPM,p); a3 += 1.0;}
  }, mT, nT, mM, nM);

  // one buffer: [mT nT histT(nh) mM nM histM(nh) lit(3)]
  auto h_t = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), track_hist_tmin);
  auto h_m = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), track_hist_marg);
  const int nval = 2*(2 + nh) + 3;
  std::vector<Real> buf(nval), gbuf(nval);
  buf[0] = mT;
  buf[1] = nT;
  buf[2 + nh] = mM;
  buf[3 + nh] = nM;
  for (int r=0; r<2*ncls; ++r) {
    for (int b=0; b<nbins; ++b) {
      buf[2 + r*nbins + b] = h_t(r,b);
      buf[4 + nh + r*nbins + b] = h_m(r,b);
    }
  }
  for (int d=0; d<3; ++d) {buf[4 + 2*nh + d] = track_lit[d];}
#if MPI_PARALLEL_ENABLED
  MPI_Reduce(buf.data(), gbuf.data(), nval, MPI_ATHENA_REAL, MPI_SUM, 0, MPI_COMM_WORLD);
#else
  gbuf = buf;
#endif

  std::FILE *fps[2] = {track_tminfp, track_margfp};
  for (int d=0; d<2; ++d) {
    std::FILE *f = fps[d];
    if (f == nullptr) continue;
    const Real *g = gbuf.data() + d*(2 + nh);
    std::fprintf(f, "%.8e %.8e %.6e %.0f", static_cast<double>(t_end),
                 static_cast<double>(interval), static_cast<double>(g[0]),
                 static_cast<double>(g[1]));
    for (int n=0; n<ncls*nbins; ++n) {std::fprintf(f, " %.0f", static_cast<double>(g[2+n]));}
    for (int n=ncls*nbins; n<nh; ++n) {
      std::fprintf(f, " %.6e", static_cast<double>(g[2+n]));
    }
    std::fprintf(f, "\n");
    std::fflush(f);
  }
  if (track_litfp != nullptr) {
    std::fprintf(track_litfp, "%.8e %.8e %.8e %.8e %.8e\n", static_cast<double>(t_end),
                 static_cast<double>(interval), static_cast<double>(gbuf[4 + 2*nh]),
                 static_cast<double>(gbuf[5 + 2*nh]), static_cast<double>(gbuf[6 + 2*nh]));
    std::fflush(track_litfp);
  }

  Kokkos::deep_copy(track_hist_tmin, 0.0);
  Kokkos::deep_copy(track_hist_marg, 0.0);
  for (int d=0; d<3; ++d) {track_lit[d] = 0.0;}
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Particles::InjectAtBoundaries
//! \brief [INJECT] Once per step (after the push and exchange, before RecordTrack): for
//! every active cell next to a physical (non-periodic) domain face, take the mass that
//! flowed INTO the domain through that face during the step,
//!     dM = uflxidnsaved * dV          (uflxidnsaved = int F dt / dx, density units;
//!                                      this is the same quantity the MC pusher uses)
//! add dM/inject_mass to a per-face-cell carry, and create floor(carry) new tracers of
//! mass inject_mass at the centre of that cell (keeping the remainder for later steps).
//! Equal-mass tracers + this injection keep the tracer density proportional to the gas
//! density for all time, including gas that enters through the inlet or the sides.
//! New tracers reuse frozen slots (PLASTMOVE < 0, i.e. tracers that left the domain);
//! if there are not enough, the arrays grow (data preserved) by inject_grow*N + need.

TaskStatus Particles::InjectAtBoundaries(Driver *pdriver, int stage) {
  if (!inject_on) {return TaskStatus::complete;}
  if (inject_mass <= 0.0) {
    if (!inject_warned && global_variable::my_rank == 0) {
      std::cout << "[INJECT] WARNING: inject_mass <= 0 (the pgen must set it), "
                << "no tracers are injected" << std::endl;
    }
    inject_warned = true;
    return TaskStatus::complete;
  }

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  const int nmb = pmy_pack->nmb_thispack;
  const int gids = pmy_pack->gids;
  auto &mbsize = pmy_pack->pmb->mb_size;
  auto &mblev = pmy_pack->pmb->mb_lev;
  auto &mbbcs = pmy_pack->pmb->mb_bcs;
  auto &uflx = (pmy_pack->phydro != nullptr) ? pmy_pack->phydro->uflxidnsaved
                                             : pmy_pack->pmhd->uflxidnsaved;
  const Real mp = inject_mass;
  const int myrank = global_variable::my_rank;
  const int nranks = global_variable::nranks;
  const Real t_end = pmy_pack->pmesh->time + pmy_pack->pmesh->dt;

  // 0. first call: new tags start above every tag in use (computed on all ranks).
  //    New tag = base + rank + nranks*(running count), so ranks never collide.
  if (!inject_init) {
    int maxtag = -1;
    if (nprtcl_thispack > 0) {
      auto pi0 = prtcl_idata;
      Kokkos::parallel_reduce("inj_maxtag",
        Kokkos::RangePolicy<>(DevExeSpace(), 0, nprtcl_thispack),
        KOKKOS_LAMBDA(const int p, int &mx) {
          if (pi0(PTAG,p) > mx) {mx = pi0(PTAG,p);}
        }, Kokkos::Max<int>(maxtag));
    }
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &maxtag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    // [RST] changed: also above every tag used before a restart (rst_tag_next), since
    // tracers that left the domain are not in the restart file. was: maxtag + 1
    inject_tag_base = std::max(maxtag + 1, rst_tag_next);
    inject_tag_count = 0;
    inject_tlast = pmy_pack->pmesh->time;
    inject_init = true;
  }

  // 1. count new tracers on each face cell. Face (d, s): d = direction 1..3,
  //    s = 0 inner / 1 outer. Face cell (a, b) = (k, j) for d=1, (k, i) for d=2,
  //    (j, i) for d=3. One small count array per face; offsets by a host prefix sum.
  struct FaceWork {
    int d, s, na, nb, n0, nnew;
    DvceArray1D<int> cnt, off;
  };
  std::vector<FaceWork> faces;
  int nnew_tot = 0;
  for (int d=1; d<=3; ++d) {
    if (d == 2 && !multi_d) continue;
    if (d == 3 && !three_d) continue;
    for (int s=0; s<=1; ++s) {
      FaceWork w;
      w.d = d;  w.s = s;
      w.na = (d == 3) ? nx2 : nx3;
      w.nb = (d == 1) ? nx2 : nx1;
      const int na = w.na, nb = w.nb;
      const int nface = nmb*na*nb;
      w.cnt = DvceArray1D<int>("inj_cnt", nface);
      w.off = DvceArray1D<int>("inj_off", nface);
      auto cnt = w.cnt;
      auto res = (d == 1) ? inject_res1 : ((d == 2) ? inject_res2 : inject_res3);
      auto flx = (d == 1) ? uflx.x1f : ((d == 2) ? uflx.x2f : uflx.x3f);
      const int fidx = 2*(d - 1) + s;      // BoundaryFace: inner_x1=0, outer_x1=1, ...

      par_for("inj_count", DevExeSpace(), 0, (nmb-1), 0, (na-1), 0, (nb-1),
      KOKKOS_LAMBDA(const int m, const int a, const int b) {
        const int idx = (m*na + a)*nb + b;
        cnt(idx) = 0;
        // internal MeshBlock faces and periodic edges: no mass enters the DOMAIN here
        BoundaryFlag bf = mbbcs.d_view(m, fidx);
        if (bf == BoundaryFlag::block || bf == BoundaryFlag::periodic ||
            bf == BoundaryFlag::shear_periodic) return;
        int fi, fj, fk;                    // index of the boundary face in the flux array
        if (d == 1) {
          fk = ks + a;  fj = js + b;  fi = (s == 0) ? is : ie + 1;
        } else if (d == 2) {
          fk = ks + a;  fi = is + b;  fj = (s == 0) ? js : je + 1;
        } else {
          fj = js + a;  fi = is + b;  fk = (s == 0) ? ks : ke + 1;
        }
        // flux is positive in the +x_d direction: inflow is +flux on the inner face,
        // -flux on the outer face. Value is int F dt / dx_d, so dM = value * dV.
        const Real f = flx(m, fk, fj, fi);
        const Real inflow = (s == 0) ? f : -f;
        if (inflow <= 0.0) return;
        const Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2*mbsize.d_view(m).dx3;
        const Real lam = res(s, m, a, b) + inflow*vol/mp;
        const int n = static_cast<int>(lam);
        res(s, m, a, b) = lam - static_cast<Real>(n);
        cnt(idx) = n;
      });

      // exclusive prefix sum on the host (face arrays are small)
      auto h_cnt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), w.cnt);
      auto h_off = Kokkos::create_mirror_view(w.off);
      int run = 0;
      for (int n=0; n<nface; ++n) {h_off(n) = run; run += h_cnt(n);}
      Kokkos::deep_copy(w.off, h_off);
      w.n0 = nnew_tot;
      w.nnew = run;
      nnew_tot += run;
      inject_mface[fidx] += mp*static_cast<Real>(run);
      faces.push_back(w);
    }
  }
  inject_ntot += static_cast<Real>(nnew_tot);

  if (nnew_tot > 0) {
    // [TAGCHK] added: tags are 32-bit ints (PTAG in prtcl_idata) and this rank's tags
    // advance by nranks per injected tracer. Compute the largest tag this step would
    // hand out in 64-bit, so the check cannot overflow itself. Warn once past
    // 75% of INT_MAX; stop before a tag would wrap (wrapped tags go negative and
    // collide, which corrupts tracking/events and makes the restart reader abort).
    {
      const int64_t imax = static_cast<int64_t>(std::numeric_limits<int>::max());
      const int64_t last_tag = static_cast<int64_t>(inject_tag_base) + myrank +
          static_cast<int64_t>(nranks)*(static_cast<int64_t>(inject_tag_count) +
                                        nnew_tot - 1);
      if (last_tag > imax) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "[INJECT] rank " << myrank << ": next tracer tag "
                  << last_tag << " exceeds the 32-bit tag limit " << imax
                  << " (tag base " << inject_tag_base << ", " << inject_tag_count
                  << " tracers injected on this rank, " << nranks << " ranks)."
                  << std::endl << "Tags would wrap and repeat. Restart from the last "
                  << "restart file with fewer ranks or a larger particles/inject_mass, "
                  << "or make PTAG 64-bit." << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (!inject_tag_warned && last_tag > (imax/4)*3) {
        std::cout << "[INJECT] WARNING: rank " << myrank << " tracer tags have reached "
                  << last_tag << " = " << 100.0*static_cast<double>(last_tag)/
                     static_cast<double>(imax)
                  << "% of the 32-bit limit; the run stops when it is reached"
                  << std::endl;
        inject_tag_warned = true;
      }
    }

    // 2. free slots: tracers frozen after leaving the domain (PLASTMOVE < 0)
    DvceArray1D<int> freelist("inj_free", nnew_tot);
    Kokkos::View<int, DevMemSpace> nfound("inj_nfound");
    Kokkos::deep_copy(nfound, 0);
    {
      auto pi = prtcl_idata;
      auto pr = prtcl_rdata;            // [BND] added
      const bool trk = track_events;    // [BND] added
      const int np = nprtcl_thispack;
      par_for("inj_free", DevExeSpace(), 0, (np-1),
      KOKKOS_LAMBDA(const int p) {
        // [BND] changed: with track_events, only reuse a frozen slot after
        // RecordBandEvents has logged its last visit (IPTIN = -3). A tracer frozen in this
        // step's exchange is logged later in this step and becomes free next step.
        // was: if (pi(PLASTMOVE,p) < 0) {
        if (pi(PLASTMOVE,p) < 0 && (!trk || pr(IPTIN,p) < -2.5)) {
          int n = Kokkos::atomic_fetch_add(&nfound(), 1);
          if (n < nnew_tot) {freelist(n) = p;}
        }
      });
    }
    int nfree = 0;
    Kokkos::deep_copy(nfree, nfound);

    // 3. not enough: grow the arrays (Kokkos::resize keeps the existing data). Spare
    //    slots are frozen, owned by this rank's first MeshBlock (so they are never
    //    sent anywhere), and are used by later steps.
    if (nfree < nnew_tot) {
      const int npold = nprtcl_thispack;
      const int need = nnew_tot - nfree;
      const int npnew = npold + need + static_cast<int>(inject_grow*npold) + 1024;
      Kokkos::resize(prtcl_rdata, nrdata, npnew);
      Kokkos::resize(prtcl_idata, nidata, npnew);
      nprtcl_thispack = npnew;
      auto pr = prtcl_rdata;
      auto pi = prtcl_idata;
      const int nr = nrdata, ni = nidata;
      const int nf0 = nfree;
      const bool trk = track_events;    // [BND] added
      par_for("inj_grow", DevExeSpace(), npold, (npnew-1),
      KOKKOS_LAMBDA(const int p) {
        for (int r=0; r<nr; ++r) {pr(r,p) = 0.0;}
        for (int r=0; r<ni; ++r) {pi(r,p) = 0;}
        pr(IPX,p) = mbsize.d_view(0).x1min + 0.5*mbsize.d_view(0).dx1;
        pr(IPY,p) = mbsize.d_view(0).x2min + 0.5*mbsize.d_view(0).dx2;
        pr(IPZ,p) = mbsize.d_view(0).x3min + 0.5*mbsize.d_view(0).dx3;
        pi(PGID,p) = gids;
        pi(PLASTMOVE,p) = -1;
        // [BND] added: spare slots are "frozen, done", so RecordBandEvents never logs
        // them (IPTIN = 0 would look like a visit that started at t = 0)
        if (trk) {pr(IPTIN,p) = -3.0;}
        const int q = nf0 + (p - npold);
        if (q < nnew_tot) {freelist(q) = p;}
      });
    }

    // 4. fill the slots: cell centre (on-lattice, like the initial seeding), mass mp,
    //    new unique tag. IPTIN = -1 / PSIDE = 0 so RecordBandEvents treats the tracer as
    //    "entry side unknown": a visit that starts with an in-band injection is never
    //    added to the residence histogram (its true entry time is not known).
    auto pr = prtcl_rdata;
    auto pi = prtcl_idata;
    const int nr = nrdata, ni = nidata;
    const bool trk = track_events;
    const bool hy = track_hyst;   // [HYST] added
    const int tag0 = inject_tag_base + myrank + nranks*inject_tag_count;
    for (auto &w : faces) {
      if (w.nnew == 0) continue;
      auto cnt = w.cnt;
      auto off = w.off;
      const int d = w.d, s = w.s, na = w.na, nb = w.nb, n0 = w.n0;
      par_for("inj_fill", DevExeSpace(), 0, (nmb-1), 0, (na-1), 0, (nb-1),
      KOKKOS_LAMBDA(const int m, const int a, const int b) {
        const int idx = (m*na + a)*nb + b;
        const int n = cnt(idx);
        if (n == 0) return;
        int i, j, k;                       // active cell next to the face
        if (d == 1) {
          k = ks + a;  j = js + b;  i = (s == 0) ? is : ie;
        } else if (d == 2) {
          k = ks + a;  i = is + b;  j = (s == 0) ? js : je;
        } else {
          j = js + a;  i = is + b;  k = (s == 0) ? ks : ke;
        }
        const Real x = CellCenterX(i-is, nx1, mbsize.d_view(m).x1min, mbsize.d_view(m).x1max);
        const Real y = CellCenterX(j-js, nx2, mbsize.d_view(m).x2min, mbsize.d_view(m).x2max);
        const Real z = CellCenterX(k-ks, nx3, mbsize.d_view(m).x3min, mbsize.d_view(m).x3max);
        for (int q=0; q<n; ++q) {
          const int g = n0 + off(idx) + q;   // global index of this new tracer this step
          const int p = freelist(g);
          for (int r=0; r<nr; ++r) {pr(r,p) = 0.0;}
          for (int r=0; r<ni; ++r) {pi(r,p) = 0;}
          pr(IPX,p) = x;
          pr(IPY,p) = y;
          pr(IPZ,p) = z;
          pr(IPM,p) = mp;
          pi(PGID,p) = gids + m;
          pi(PTAG,p) = tag0 + nranks*g;
          pi(PLASTMOVE,p) = 0;
          pi(PLASTLEVEL,p) = mblev.d_view(m);
          if (trk) {
            pr(IPTIN,p) = -1.0;
            // [BND] was: pi(PSIDE,p) = 0;  ("entry unknown": an in-band injection was
            // never logged). Now 2 = "entered from the boundary": if the new tracer is
            // in the band, its visit starts now and is logged in the bnd->... classes.
            // If it is outside the band, RecordBandEvents overwrites PSIDE with +1/-1.
            pi(PSIDE,p) = 2;
            // [HYST] added: same for the t_min / margin rules (the slots were just
            // zeroed, and IPTEX_T = 0 would mean "exit pending since t = 0")
            if (hy) {
              pr(IPTIN_T,p) = -1.0;
              pr(IPTEX_T,p) = -1.0;
              pi(PSIDE_T,p) = 2;
              pi(PXSIDE_T,p) = 0;
              pr(IPTIN_M,p) = -1.0;
              pi(PSIDE_M,p) = 2;
            }
          }
        }
      });
    }
    inject_tag_count += nnew_tot;
  }

  // 5. diagnostics every inject_diag_dcycle cycles (all ranks take part in the reduce):
  //    mass injected per unit time through each face, and live/total tracer numbers.
  //    Check the inlet against rho_wind * (v_wind - vframe_x) * (inlet area).
  if ((pmy_pack->pmesh->ncycle + 1) % inject_diag_dcycle == 0) {
    int nlive = 0;
    if (nprtcl_thispack > 0) {
      auto pi = prtcl_idata;
      Kokkos::parallel_reduce("inj_nlive",
        Kokkos::RangePolicy<>(DevExeSpace(), 0, nprtcl_thispack),
        KOKKOS_LAMBDA(const int p, int &c) {
          if (pi(PLASTMOVE,p) >= 0) {c += 1;}
        }, Kokkos::Sum<int>(nlive));
    }
    Real buf[9], gbuf[9];
    for (int f=0; f<6; ++f) {buf[f] = inject_mface[f];}
    buf[6] = inject_ntot;
    buf[7] = static_cast<Real>(nlive);
    buf[8] = static_cast<Real>(nprtcl_thispack);
#if MPI_PARALLEL_ENABLED
    MPI_Reduce(buf, gbuf, 9, MPI_ATHENA_REAL, MPI_SUM, 0, MPI_COMM_WORLD);
#else
    for (int f=0; f<9; ++f) {gbuf[f] = buf[f];}
#endif
    if (myrank == 0) {
      Real dtw = t_end - inject_tlast;
      dtw = (dtw > 0.0) ? dtw : 1.0;
      std::printf("[INJECT] t=%.4e  dM/dt: ix1=%.4e ox1=%.4e ix2=%.4e ox2=%.4e "
                  "ix3=%.4e ox3=%.4e  new=%.0f  live=%.0f  slots=%.0f\n",
                  static_cast<double>(t_end),
                  static_cast<double>(gbuf[0]/dtw), static_cast<double>(gbuf[1]/dtw),
                  static_cast<double>(gbuf[2]/dtw), static_cast<double>(gbuf[3]/dtw),
                  static_cast<double>(gbuf[4]/dtw), static_cast<double>(gbuf[5]/dtw),
                  static_cast<double>(gbuf[6]), static_cast<double>(gbuf[7]),
                  static_cast<double>(gbuf[8]));
      std::fflush(stdout);
    }
    for (int f=0; f<6; ++f) {inject_mface[f] = 0.0;}
    inject_ntot = 0.0;
    inject_tlast = t_end;
  }
  return TaskStatus::complete;
}

} // namespace particles
