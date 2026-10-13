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
#include "particles.hpp"
#if MPI_PARALLEL_ENABLED
#include <mpi.h>             // [TRACK] MPI_Allgather(v), MPI_Reduce
#endif

namespace particles {
//----------------------------------------------------------------------------------------
//! \fn  void Particles::AssembleTasks
//! \brief Adds hydro tasks to appropriate task lists used by time integrators.
//! Called by MeshBlockPack::AddPhysics() function directly after Hydro constructor.

void Particles::AssembleTasks(std::map<std::string, std::shared_ptr<TaskList>> tl) {
  TaskID none(0);

  switch (particle_type) {
    case ParticleType::cosmic_ray:
      {
        // particle integration done in "before_timeintegrator" task list
        id.push   = tl["before_timeintegrator"]->AddTask(&Particles::Push,
                                                         this, none);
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
        // particle integration done in "after_timeintegrator" task list
        id.push   = tl["after_timeintegrator"]->AddTask(&Particles::Push,
                                                        this, none);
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
        // [TRACK] runs last: after the push, the MPI exchange and the AMR shift, so
        // every tracer is in its final cell on its final rank for this step
        if (track_on || track_events) {
          TaskID last = (pusher == ParticlesPusher::lagrangian_mc) ? id.mradj : id.csend;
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

  // 1. on the device, mark each candidate with its tag and its distance in cells
  DvceArray1D<int> cand("track_cand", (np > 0) ? np : 1);
  DvceArray1D<Real> cdist("track_cdist", (np > 0) ? np : 1);
  Kokkos::deep_copy(cand, -1);
  par_for("track_cand", DevExeSpace(), 0, (np-1),
  KOKKOS_LAMBDA(const int p) {
    int m = pi(PGID,p) - gids;
    if (m < 0 || m >= nmb || pi(PLASTMOVE,p) < 0) return;
    Real dcell = fabs(pr(IPY,p) - y0)/mbsize.d_view(m).dx2;
    if (dcell >= dist) return;
    if (tsel > 0.0) {                      // temperature cut: look up T in the cell
      int ip = (pr(IPX,p) - mbsize.d_view(m).x1min)/mbsize.d_view(m).dx1 + is;
      int jp = js, kp = ks;
      if (multi_d) {jp = (pr(IPY,p) - mbsize.d_view(m).x2min)/mbsize.d_view(m).dx2 + js;}
      if (three_d) {kp = (pr(IPZ,p) - mbsize.d_view(m).x3min)/mbsize.d_view(m).dx3 + ks;}
      if (ip < is || ip >= is+nx1 || jp < js || jp >= js+nx2 || kp < ks || kp >= ks+nx3) {
        return;
      }
      Real temp = tunit*gm1*w0_(m,IEN,kp,jp,ip)/w0_(m,IDN,kp,jp,ip);
      if (temp < tsel) return;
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
  int nall = static_cast<int>(all.size());
  int nall_search = nall;     // number of hot candidates found by the search
  if (tsel > 0.0 && nall > 0) {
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
  track_rec = DvceArray2D<Real>("track_rec", 8, nbuf);
  track_selected = true;

  // 6. file header
  if (track_fp != nullptr) {
    std::fprintf(track_fp, "# AthenaK per-step tracer history\n");
    std::fprintf(track_fp, "# %d of %d tracers within %g cells of y = %g",
                 track_nsel, ncand, static_cast<double>(dist), static_cast<double>(y0));
    if (tsel > 0.0) {
    std::fprintf(track_fp, ", T >= %g K, %d hot candidates in window",
                   static_cast<double>(tsel), nall_search);
    }
    }
    std::fprintf(track_fp, "\n# tags:");
    for (int s=0; s<track_nsel; ++s) {std::fprintf(track_fp, " %d", track_tags_host[s]);}
    std::fprintf(track_fp, "\n# columns: time dt cycle tag x y z rho press T_K hop\n");
    std::fprintf(track_fp, "# hop: 0 = stayed, 1/2 = -x/+x, 3/4 = -y/+y, 5/6 = -z/+z\n");
    std::fflush(track_fp);
  }
  if (track_nsel == 0 && global_variable::my_rank == 0) {
    std::cout << "[TRACK] WARNING: no tracers match the selection (track_dist, "
              << "track_sel_tmin); history disabled" << std::endl;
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
  if (!track_selected) {SelectTrackedParticles();}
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

  // 1. each rank fills the rows of the tracked tracers it owns; the others stay 0
  Kokkos::deep_copy(rec, 0.0);
  par_for("track_record", DevExeSpace(), 0, (np-1),
  KOKKOS_LAMBDA(const int p) {
    int s = -1;
    for (int n=0; n<nsel; ++n) {
      if (tags(n) == pi(PTAG,p)) {s = n; break;}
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
  });

  // 2. copy the small buffer to the host and sum it onto rank 0
  auto h_rec = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rec);
  int nval = 8*nsel;
  std::vector<Real> buf(nval), gbuf(nval);
  for (int f=0; f<8; ++f) {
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
      std::fprintf(track_fp, "%.10e %.4e %d %d %.6e %.6e %.6e %.6e %.6e %.6e %d\n",
                   t_end, dt, ncycle + 1, track_tags_host[s],
                   static_cast<double>(gbuf[0*nsel + s]),
                   static_cast<double>(gbuf[1*nsel + s]),
                   static_cast<double>(gbuf[2*nsel + s]),
                   static_cast<double>(gbuf[3*nsel + s]),
                   static_cast<double>(gbuf[4*nsel + s]),
                   static_cast<double>(gbuf[5*nsel + s]),
                   static_cast<int>(gbuf[6*nsel + s]));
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

  if (raw) {
    // at most one exit per tracer per step, so np rows is always enough
    if (track_evbuf.extent_int(0) < np) {Kokkos::realloc(track_evbuf, np, 4);}
    Kokkos::deep_copy(track_evcount, 0);
  }
  auto &evb = track_evbuf;
  auto &evn = track_evcount;

  par_for("track_events", DevExeSpace(), 0, (np-1),
  KOKKOS_LAMBDA(const int p) {
    if (pi(PLASTMOVE,p) < 0) return;       // frozen: left through the outflow boundary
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
      return;
    }
    if (inband) {
      if (tin < -0.5 && tin > -1.5) {pr(IPTIN,p) = t_end;}   // entered this step
      // PSIDE is left alone: it keeps the side the tracer entered from
    } else {
      if (tin >= 0.0) {                    // left this step: this visit is complete
        int entry = pi(PSIDE,p);
        if (entry != 0) {
          int cls = 2*((entry == 1) ? 0 : 1) + ((side == 1) ? 0 : 1);
          Real res = t_end - tin;
          int bin = static_cast<int>((log10(res) - lrmin)/dlr);
          bin = (bin < 0) ? 0 : ((bin >= nbins) ? nbins - 1 : bin);  // edges clamp
          Kokkos::atomic_add(&hist(cls, bin), 1.0);
          Kokkos::atomic_add(&hist(4 + cls, bin), pr(IPM,p));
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
  int nval = 8*nbins + 2;
  std::vector<Real> buf(nval), gbuf(nval);
  buf[0] = mband;
  buf[1] = nband;
  for (int r=0; r<8; ++r) {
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
    for (int n=0; n<4*nbins; ++n) {
      std::fprintf(track_histfp, " %.0f", static_cast<double>(gbuf[2 + n]));
    }
    for (int n=4*nbins; n<8*nbins; ++n) {
      std::fprintf(track_histfp, " %.6e", static_cast<double>(gbuf[2 + n]));
    }
    std::fprintf(track_histfp, "\n");
    std::fflush(track_histfp);
  }

  Kokkos::deep_copy(track_hist, 0.0);
  while (track_hist_next <= t_end) {track_hist_next += track_hist_dt;}
}

} // namespace particles
