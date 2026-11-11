//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file particles.cpp
//! \brief implementation of Particles class constructor and assorted other functions

#include <cmath>
#include <iostream>
#include <string>
#include <algorithm>
#include <limits>
#include <cstdint>      // [RST] added
#include <cstdio>       // [RST] added
#include <cstring>      // [RST] added: memcpy
#include <vector>       // [RST] added
#include <sys/types.h>  // [RST] added: off_t for fseeko
#include <sstream>      // [TRACK] added: parse particles/track_windows

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "bvals/bvals.hpp"
#include "units/units.hpp"   // [TRACK] temperature unit for the history file
#include "particles.hpp"
#if MPI_PARALLEL_ENABLED
#include <mpi.h>        // [RST] added
#endif

namespace particles {
//----------------------------------------------------------------------------------------
// constructor, initializes data structures and parameters

Particles::Particles(MeshBlockPack *ppack, ParameterInput *pin) :
    pmy_pack(ppack) {
  // check this is at least a 2D problem
  if (pmy_pack->pmesh->one_d) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Particle module only works in 2D/3D" <<std::endl;
    std::exit(EXIT_FAILURE);
  }

  // [RST] added: a restart is recognised by ncycle > 0, which Mesh::BuildTreeFromRestart()
  // has already read from the restart file when this constructor runs (a fresh run has
  // ncycle = 0). The tracers are read later by ReadRestartTask, once every other object
  // exists; here we only read the file name and keep the diagnostic files from being
  // truncated.
  rst_is_restart = (pmy_pack->pmesh->ncycle > 0);
  rst_pin = pin;
  // The restart parameters are registered in every run, so that they are stored in the
  // .rst files and can be set on the command line of a later restart (AthenaK only
  // accepts command-line values for parameters that already exist). For .rst files
  // written before this change, give them in a small extra input file: -r ... -i extra.
  rst_file = pin->GetOrAddString("particles","restart_file","");
  pin->GetOrAddReal("particles","restart_mass",0.0);
  pin->GetOrAddBoolean("particles","restart_allow_incomplete",false);
  pin->GetOrAddBoolean("particles","restart_allow_mismatch",false);
  if (rst_is_restart) {
    if (rst_file.empty()) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "[RST] This is a restart (ncycle = "
                << pmy_pack->pmesh->ncycle << ") but <particles>/restart_file is not set."
                << std::endl << "Add the particle restart file written at the same time "
                << "as the .rst file, e.g." << std::endl
                << "  -r rst/clumps.00005.rst particles/restart_file="
                << "prst/clumps.00005.prtclrst" << std::endl
                << "or, if that says the parameter is not found (.rst written before "
                << "this change), in an extra input file:" << std::endl
                << "  -r rst/clumps.00005.rst -i restart_extra.athinput   with" << std::endl
                << "  <particles>" << std::endl
                << "  restart_file = prst/clumps.00005.prtclrst" << std::endl
                << "(particles/restart_file=none keeps the tracers the problem generator "
                << "sets up; their residence data are then meaningless)" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    rst_pending = (rst_file.compare("none") != 0);
    if (!rst_pending && global_variable::my_rank == 0) {
      std::cout << "[RST] WARNING: particles/restart_file = none, tracers are NOT read "
                << "from a particle restart file" << std::endl;
    }
  }
  // was: no restart handling here

  // read random seed for particle random number generation
  random_seed = pin->GetOrAddInteger("particles","random_seed",-1 - pmy_pack->gids);

  // read number of particles per cell, and calculate number of particles this pack
  Real ppc = pin->GetOrAddReal("particles","ppc",1.0);

  // compute number of particles as real number, since ppc can be < 1
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int ncells = indcs.nx1*indcs.nx2*indcs.nx3;
  Real r_npart = ppc*static_cast<Real>((pmy_pack->nmb_thispack)*ncells);
  // then cast to integer
  nprtcl_thispack = static_cast<int>(r_npart);

  // select particle type
  {
    std::string ptype = pin->GetString("particles","particle_type");
    if (ptype.compare("cosmic_ray") == 0) {
      particle_type = ParticleType::cosmic_ray;
    } else if (ptype.compare("lagrangian_tracer") == 0 ||
               ptype.compare("mass_tracer") == 0 ||
               ptype.compare("lagrangian_mc") == 0) {
      particle_type = ParticleType::lagrangian_tracer;
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Particle type = '" << ptype << "' not recognized"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  // select pusher algorithm
  {
    std::string ppush = pin->GetString("particles","pusher");
    if (ppush.compare("drift") == 0) {
      pusher = ParticlesPusher::drift;
      if (particle_type == ParticleType::lagrangian_tracer) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Particle pusher 'drift' not allowed for lagrangian_mc"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
    } else if (ppush.compare("lagrangian_mc") == 0 ||
               ppush.compare("ito_2") == 0 ||
               ppush.compare("ito2") == 0 ||
               ppush.compare("ito") == 0 ||
               ppush.compare("lagrangian_tracer") == 0 ||
               ppush.compare("classical_lagrangian") == 0 ||
               ppush.compare("classical") == 0) {
      if (particle_type != ParticleType::lagrangian_tracer) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Particle pusher '" << ppush
                  << "' requires particle_type = lagrangian_tracer"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
      // force driver to inherit timestep from fluid by setting particle dt to max value
      dtnew = std::numeric_limits<float>::max();
      if (ppush.compare("lagrangian_mc") == 0) {
        pusher = ParticlesPusher::lagrangian_mc;
      } else if (ppush.compare("ito_2") == 0 ||
                 ppush.compare("ito2") == 0 ||
                 ppush.compare("ito") == 0) {
        pusher = ParticlesPusher::ito_2;
      } else {
        pusher = ParticlesPusher::lagrangian_tracer;
      }
      if (pusher == ParticlesPusher::lagrangian_mc || pusher == ParticlesPusher::ito_2) {
        if (ppack->pmhd != nullptr) {
          ppack->pmhd->SetSaveUFlxIdn();
        } else if (ppack->phydro != nullptr) {
          ppack->phydro->SetSaveUFlxIdn();
        }
      }
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Particle pusher must be specified in <particles> block"
                <<std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  // [INJECT] equal-mass tracer injection at inflow boundary faces (off by default)
  inject_on          = pin->GetOrAddBoolean("particles","inject",false);
  inject_mass        = pin->GetOrAddReal("particles","inject_mass",0.0);
  inject_grow        = pin->GetOrAddReal("particles","inject_grow",0.1);
  inject_diag_dcycle = pin->GetOrAddInteger("particles","inject_diag_dcycle",1000);
  if (inject_on) {
    // injection uses the saved face mass fluxes, which only the MC/Ito pushers request
    if (pusher != ParticlesPusher::lagrangian_mc && pusher != ParticlesPusher::ito_2) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<particles>/inject = true needs pusher = lagrangian_mc "
                << "or ito_2 (it uses the saved face mass fluxes)" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (inject_grow < 0.0 || inject_diag_dcycle < 1) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "need inject_grow >= 0 and inject_diag_dcycle >= 1"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    // one fractional "carry" per boundary face cell and side (inner = 0, outer = 1)
    auto &idc = pmy_pack->pmesh->mb_indcs;
    int nmbi = pmy_pack->nmb_thispack;
    bool md = pmy_pack->pmesh->multi_d, td = pmy_pack->pmesh->three_d;
    inject_res1 = DvceArray4D<Real>("inject_res1", 2, nmbi, idc.nx3, idc.nx2);
    inject_res2 = md ? DvceArray4D<Real>("inject_res2", 2, nmbi, idc.nx3, idc.nx1)
                     : DvceArray4D<Real>("inject_res2", 1, 1, 1, 1);
    inject_res3 = td ? DvceArray4D<Real>("inject_res3", 2, nmbi, idc.nx2, idc.nx1)
                     : DvceArray4D<Real>("inject_res3", 1, 1, 1, 1);
    Kokkos::deep_copy(inject_res1, 0.0);
    Kokkos::deep_copy(inject_res2, 0.0);
    Kokkos::deep_copy(inject_res3, 0.0);
  }

  // [TRACK] per-timestep history of a few tracers near the interface (off by default)
  track_on     = pin->GetOrAddBoolean("particles","track_on",false);
  track_n      = pin->GetOrAddInteger("particles","track_n",5);
  track_dcycle = pin->GetOrAddInteger("particles","track_dcycle",1);
  track_y0     = pin->GetOrAddReal("particles","track_y0",0.0);
  track_dist   = pin->GetOrAddReal("particles","track_dist",1.0);
  track_events = pin->GetOrAddBoolean("particles","track_events",false);
  track_tlo    = pin->GetOrAddReal("particles","track_tlo",1.0e6);
  track_thi    = pin->GetOrAddReal("particles","track_thi",8.0e6);
  track_sel_tmin   = pin->GetOrAddReal("particles","track_sel_tmin",0.0);
  track_events_raw = pin->GetOrAddBoolean("particles","track_events_raw",false);
  track_hist_nbins = pin->GetOrAddInteger("particles","track_hist_nbins",60);
  track_hist_rmin  = pin->GetOrAddReal("particles","track_hist_rmin",1.0e-5);
  track_hist_rmax  = pin->GetOrAddReal("particles","track_hist_rmax",10.0);
  track_hist_dt    = pin->GetOrAddReal("particles","track_hist_dt",0.05);
  // [TRACK] added: clump selection mode, selection time, extra T limit (see particles.hpp)
  {
    std::string smode = pin->GetOrAddString("particles","track_sel_mode","plane");
    if (smode.compare("plane") == 0) {
      track_sel_mode = 0;
    } else if (smode.compare("scalar") == 0) {
      track_sel_mode = 1;
    } else if (smode.compare("near_cold") == 0) {   // [TRACK] added: near_cold mode
      track_sel_mode = 2;
    } else {
      // [TRACK] changed: lists near_cold too
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "particles/track_sel_mode must be 'plane', 'scalar' or "
                << "'near_cold', got '" << smode << "'" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
  // [TRACK] added: near_cold mode parameters. The search uses the ghost zones of w0, so
  // the radius cannot exceed nghost.
  track_sel_tcold = pin->GetOrAddReal("particles","track_sel_tcold",3.0e4);
  track_sel_ncell = pin->GetOrAddInteger("particles","track_sel_ncell",3);
  if (track_sel_mode == 2 &&
      (track_sel_ncell < 1 || track_sel_ncell > pmy_pack->pmesh->mb_indcs.ng)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "particles/track_sel_ncell must be between 1 and nghost = "
              << pmy_pack->pmesh->mb_indcs.ng << ", got " << track_sel_ncell << std::endl;
    std::exit(EXIT_FAILURE);
  }
  track_sel_scalar = pin->GetOrAddInteger("particles","track_sel_scalar",0);
  track_sel_smin   = pin->GetOrAddReal("particles","track_sel_smin",0.0);
  track_sel_smax   = pin->GetOrAddReal("particles","track_sel_smax",1.0);
  track_sel_tmax   = pin->GetOrAddReal("particles","track_sel_tmax",1.0e300);
  track_sel_time   = pin->GetOrAddReal("particles","track_sel_time",0.0);
  // [TRACK] added: tracking windows, comma-separated start times (see particles.hpp)
  {
    std::string wins = pin->GetOrAddString("particles","track_windows","");
    track_win_len = pin->GetOrAddReal("particles","track_win_len",5.0);
    std::stringstream ss(wins);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (item.find_first_not_of(" \t") == std::string::npos) continue;
      track_win_t0.push_back(static_cast<Real>(std::stod(item)));
    }
    std::sort(track_win_t0.begin(), track_win_t0.end());
    if (!track_win_t0.empty() && track_win_len <= 0.0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "particles/track_win_len must be > 0" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
  // [HYST] added: flicker-free visit rules (see particles.hpp)
  track_hyst      = pin->GetOrAddBoolean("particles","track_hyst",false);
  track_hyst_tmin = pin->GetOrAddReal("particles","track_hyst_tmin",0.0);
  // separate margins below tlo and above thi: the upper widened edge must stay below the
  // ambient hot-gas temperature (see particles.hpp)
  track_hyst_dex_lo = pin->GetOrAddReal("particles","track_hyst_dex_lo",0.0);
  track_hyst_dex_hi = pin->GetOrAddReal("particles","track_hyst_dex_hi",0.0);
  if (track_hyst && (!track_events || track_hyst_tmin <= 0.0 || track_hyst_dex_lo <= 0.0 ||
                     track_hyst_dex_hi <= 0.0)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "particles/track_hyst needs track_events = true, "
              << "track_hyst_tmin > 0 (code time), track_hyst_dex_lo > 0 and "
              << "track_hyst_dex_hi > 0 (dex in T)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (track_hyst && global_variable::my_rank == 0) {
    std::cout << "[HYST] margin rule: a visit ends only outside "
              << track_tlo*std::pow(10.0, -track_hyst_dex_lo) << " <= T < "
              << track_thi*std::pow(10.0, track_hyst_dex_hi)
              << " K (check that the upper edge is below the ambient hot-gas T)"
              << std::endl;
  }
  track_temp_unit = 1.0;
  if (track_on || track_events) {
    if (particle_type != ParticleType::lagrangian_tracer || track_n < 1 ||
        track_dcycle < 1 || track_tlo >= track_thi || track_hist_nbins < 1 ||
        track_hist_rmin <= 0.0 || track_hist_rmin >= track_hist_rmax ||
        track_hist_dt <= 0.0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "track_on/track_events need lagrangian tracers, "
                << "track_n >= 1, track_dcycle >= 1, track_tlo < track_thi, "
                << "track_hist_nbins >= 1, 0 < track_hist_rmin < track_hist_rmax "
                << "and track_hist_dt > 0" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    // same conversion the ISM cooling uses: T = temperature_cgs * P/rho
    units::Units track_units(pin);
    track_temp_unit = track_units.temperature_cgs();
  }
  if (track_events && track_events_raw) {
    // one file per rank, so no communication is needed each step
    char rnum[16];
    std::snprintf(rnum, sizeof(rnum), "%05d", global_variable::my_rank);
    std::string fname = pin->GetString("job","basename") + ".events." + rnum + ".txt";
    // [RST] changed: append on a restart. was: std::fopen(fname.c_str(),"w")
    track_evfp = std::fopen(fname.c_str(), rst_is_restart ? "a" : "w");
    if (track_evfp == nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Could not open " << fname << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (rst_is_restart) {   // [RST] added: marker instead of a second header
      std::fprintf(track_evfp, "# [RST] restart at t = %.10e cycle %d\n",
                   static_cast<double>(pmy_pack->pmesh->time), pmy_pack->pmesh->ncycle);
    } else {
    std::fprintf(track_evfp, "# band %g <= T < %g K\n",
                 static_cast<double>(track_tlo), static_cast<double>(track_thi));
    std::fprintf(track_evfp, "# columns: tag t_in t_out exit_side\n");
    std::fprintf(track_evfp, "# t_in = end of first step in band, t_out = end of first "
                 "step out of band; exit_side +1 = hot, -1 = cold, "
                 "2 = left the domain\n");   // [BND] was: "... -1 = cold\n"
    }   // [RST] added
  }
  if (track_events) {
    track_evcount = Kokkos::View<int, DevMemSpace>("track_evcount");
    // [BND] was: DvceArray2D<Real>("track_hist", 8, track_hist_nbins);
    track_hist = DvceArray2D<Real>("track_hist", 2*track_ncls, track_hist_nbins);
    if (global_variable::my_rank == 0) {
      std::string fname = pin->GetString("job","basename") + ".reshist.txt";
      // [RST] changed: append on a restart, so the rows written before the restart are
      // kept. Rows after the restart time are written again; the analysis scripts keep
      // the latest row for each time. was: std::fopen(fname.c_str(),"w")
      track_histfp = std::fopen(fname.c_str(), rst_is_restart ? "a" : "w");
      if (track_histfp == nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Could not open " << fname << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (rst_is_restart) {   // [RST] added: marker instead of a second header
        std::fprintf(track_histfp, "# [RST] restart at t = %.10e cycle %d: earlier rows "
                     "with time > this are superseded\n",
                     static_cast<double>(pmy_pack->pmesh->time), pmy_pack->pmesh->ncycle);
        std::fflush(track_histfp);
      } else {
      std::fprintf(track_histfp, "# running histogram of residence times in the band "
                   "%g <= T < %g K\n", static_cast<double>(track_tlo),
                   static_cast<double>(track_thi));
      std::fprintf(track_histfp, "# nbins %d  log10 edges (code time):",
                   track_hist_nbins);
      Real l0 = std::log10(track_hist_rmin);
      Real l1 = std::log10(track_hist_rmax);
      for (int b=0; b<=track_hist_nbins; ++b) {
        // [BND] was " %.4f": 6 decimals, the same as xagehist, so the two files' bin
        // edges can be compared exactly
        std::fprintf(track_histfp, " %.6f",
                     static_cast<double>(l0 + (l1 - l0)*b/track_hist_nbins));
      }
      // [BND] was: "# classes: 0 hot->hot, 1 hot->cold, 2 cold->hot, 3 cold->cold ..."
      //       and "counts[class][bin] (4*nbins), then mass[class][bin] (4*nbins)"
      std::fprintf(track_histfp, "\n# nclasses %d : hot->hot hot->cold hot->bnd "
                   "cold->hot cold->cold cold->bnd bnd->hot bnd->cold bnd->bnd\n",
                   track_ncls);
      std::fprintf(track_histfp, "# (entry side -> exit side; bnd entry = injected in "
                   "band, bnd exit = left the domain while in band)\n");
      std::fprintf(track_histfp, "# columns: time interval m_band n_band, then "
                   "counts[class][bin] (%d*nbins), then mass[class][bin] (%d*nbins)\n",
                   track_ncls, track_ncls);
      std::fprintf(track_histfp, "# counts/mass are for visits that ENDED in this "
                   "interval; m_band, n_band = tracer mass/number in band at time\n");
      std::fflush(track_histfp);
      }   // [RST] added
    }
  }
  // [AGE] added: whole block (down to the end of "if (track_agehist)"). Reads the new
  // input flag <particles>/track_agehist (default false, so old runs are unchanged),
  // allocates the device accumulators track_age (curves B, C, D) and opens
  // <basename>.agehist.txt on rank 0 ("w" on a new run, "a" + marker on a restart, as for
  // reshist) and writes its header with the column numbers. Needs track_events = true,
  // because it reuses the band state IPTIN / PSIDE that RecordBandEvents maintains.
  track_agehist = pin->GetOrAddBoolean("particles","track_agehist",false);
  // [HYST] added: whole block. Allocates the two extra visit histograms and opens
  // <basename>.reshist_tmin.txt, .reshist_margin.txt and .littles.txt on rank 0 ("w" on a
  // new run, "a" + restart marker on a restart, as for reshist).
  if (track_hyst) {
    track_hist_tmin = DvceArray2D<Real>("track_hist_tmin", 2*track_ncls, track_hist_nbins);
    track_hist_marg = DvceArray2D<Real>("track_hist_marg", 2*track_ncls, track_hist_nbins);
    Kokkos::deep_copy(track_hist_tmin, 0.0);
    Kokkos::deep_copy(track_hist_marg, 0.0);
    if (global_variable::my_rank == 0) {
      const std::string base = pin->GetString("job","basename");
      const Real l0 = std::log10(track_hist_rmin), l1 = std::log10(track_hist_rmax);
      char rule[2][256];
      std::snprintf(rule[0], sizeof(rule[0]), "t_min rule: an exit ends the visit only if "
                    "the tracer stays out for >= t_min = %g (code time)",
                    static_cast<double>(track_hyst_tmin));
      std::snprintf(rule[1], sizeof(rule[1]), "margin rule: a visit ends only when T leaves "
                    "%g <= T < %g K (margins %g dex below, %g dex above)",
                    static_cast<double>(track_tlo*std::pow(10.0, -track_hyst_dex_lo)),
                    static_cast<double>(track_thi*std::pow(10.0, track_hyst_dex_hi)),
                    static_cast<double>(track_hyst_dex_lo),
                    static_cast<double>(track_hyst_dex_hi));
      std::FILE **fps[2] = {&track_tminfp, &track_margfp};
      const char *suffix[2] = {".reshist_tmin.txt", ".reshist_margin.txt"};
      for (int d=0; d<2; ++d) {
        std::string fname = base + suffix[d];
        *fps[d] = std::fopen(fname.c_str(), rst_is_restart ? "a" : "w");
        if (*fps[d] == nullptr) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "Could not open " << fname << std::endl;
          std::exit(EXIT_FAILURE);
        }
        std::FILE *f = *fps[d];
        if (rst_is_restart) {
          std::fprintf(f, "# [RST] restart at t = %.10e cycle %d: earlier rows with time "
                       "> this are superseded\n",
                       static_cast<double>(pmy_pack->pmesh->time), pmy_pack->pmesh->ncycle);
        } else {
          std::fprintf(f, "# running histogram of residence times in the band %g <= T < %g "
                       "K, %s\n", static_cast<double>(track_tlo),
                       static_cast<double>(track_thi), rule[d]);
          std::fprintf(f, "# nbins %d  log10 edges (code time):", track_hist_nbins);
          for (int b=0; b<=track_hist_nbins; ++b) {
            std::fprintf(f, " %.6f",
                         static_cast<double>(l0 + (l1 - l0)*b/track_hist_nbins));
          }
          std::fprintf(f, "\n# nclasses %d : hot->hot hot->cold hot->bnd cold->hot "
                       "cold->cold cold->bnd bnd->hot bnd->cold bnd->bnd\n", track_ncls);
          std::fprintf(f, "# (entry side -> exit side; bnd entry = injected in band, bnd "
                       "exit = left the domain while the visit was open)\n");
          std::fprintf(f, "# columns: time interval m_open n_open, then "
                       "counts[class][bin] (%d*nbins), then mass[class][bin] (%d*nbins)\n",
                       track_ncls, track_ncls);
          std::fprintf(f, "# counts/mass are for visits that ENDED (were confirmed) in this "
                       "interval; m_open, n_open = tracer mass/number in an open visit at "
                       "time\n");
        }
        std::fflush(f);
      }
      std::string fname = base + ".littles.txt";
      track_litfp = std::fopen(fname.c_str(), rst_is_restart ? "a" : "w");
      if (track_litfp == nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Could not open " << fname << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (rst_is_restart) {
        std::fprintf(track_litfp, "# [RST] restart at t = %.10e cycle %d: earlier rows "
                     "with time > this are superseded\n",
                     static_cast<double>(pmy_pack->pmesh->time), pmy_pack->pmesh->ncycle);
      } else {
        std::fprintf(track_litfp, "# tlo=%g thi=%g tmin=%g dex_lo=%g dex_hi=%g\n",
                     static_cast<double>(track_tlo), static_cast<double>(track_thi),
                     static_cast<double>(track_hyst_tmin),
                     static_cast<double>(track_hyst_dex_lo),
                     static_cast<double>(track_hyst_dex_hi));
        std::fprintf(track_litfp, "# columns: t interval  int(mass in open visit)dt for "
                     "raw, tmin, margin  (accumulated every step, same rows as reshist)\n");
      }
      std::fflush(track_litfp);
    }
  }

  if (track_agehist && !track_events) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "particles/track_agehist needs track_events = true"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (track_agehist) {
    track_age = DvceArray1D<Real>("track_age", AgeSize());
    Kokkos::deep_copy(track_age, 0.0);
    if (global_variable::my_rank == 0) {
      std::string fname = pin->GetString("job","basename") + ".agehist.txt";
      track_agefp = std::fopen(fname.c_str(), rst_is_restart ? "a" : "w");
      if (track_agefp == nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Could not open " << fname << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (rst_is_restart) {
        std::fprintf(track_agefp, "# [RST] restart at t = %.10e cycle %d: earlier rows "
                     "with time > this are superseded\n",
                     static_cast<double>(pmy_pack->pmesh->time), pmy_pack->pmesh->ncycle);
      } else {
        const int nb = track_hist_nbins;
        std::fprintf(track_agefp, "# tracer current-age diagnostics, band %g <= T < %g K "
                     "(host-cell T, same as reshist), accumulated every step with "
                     "weight dt\n", static_cast<double>(track_tlo),
                     static_cast<double>(track_thi));
        std::fprintf(track_agefp, "# nbins %d  log10 edges (code time):", nb);
        Real l0 = std::log10(track_hist_rmin);
        Real l1 = std::log10(track_hist_rmax);
        for (int b=0; b<=nb; ++b) {
          std::fprintf(track_agefp, " %.6f", static_cast<double>(l0 + (l1 - l0)*b/nb));
        }
        std::fprintf(track_agefp, "\n# ages below/above the range go into the first/last "
                     "bin (age 0 -> first bin), as in reshist and xagehist\n");
        std::fprintf(track_agefp, "# columns (0-based):\n"
          "#  0 t_end  1 interval\n"
          "#  B (tracers in band, a = t - t_in):\n"
          "#  2 B_M = sum m dt  3 B_MA = sum m a dt  4 B_MA2 = sum m a^2 dt\n"
          "#  5 B_Munk = sum m dt of in-band tracers with unknown entry (in band at start)\n"
          "#  6 .. %d  B_H[bin] = sum m dt\n", 5 + nb);
        int o = 6 + nb;
        std::fprintf(track_agefp,
          "#  D (band cells, abar_c = mass-weighted mean age of known-age tracers in c):\n"
          "#  %d D_Mc = sum M_c dt (cells with >= 1 known-age tracer)  "
          "%d D_McA = sum M_c abar dt\n"
          "#  %d D_Mc_empty = sum M_c dt (band cells with no tracer)\n"
          "#  %d D_Mp = sum m_cell dt  %d D_MpA = sum m_cell abar dt  "
          "%d D_MpA2 = sum m_cell abar^2 dt\n"
          "#  %d D_Mc_unk = sum M_c dt (band cells whose tracers all have unknown age)\n"
          "#  %d .. %d D_Hc[bin] (weight M_c dt)   %d .. %d D_Hp[bin] (weight m_cell dt)\n",
          o, o+1, o+2, o+3, o+4, o+5, o+6, o+7, o+6+nb, o+7+nb, o+6+2*nb);
        o += 7 + 2*nb;
        std::fprintf(track_agefp,
          "#  C (completed visits, same classes and timing as reshist): %d .. %d\n"
          "#     C[class][bin] = sum_j m_j |bin intersect [0,tau_j)|, first bin from 0, last to "
          "infinity\n"
          "#     predicted age PDF: P_C(bin) = sum_classes C / sum_classes,bins C\n",
          o, o + track_ncls*nb - 1);
        std::fprintf(track_agefp, "# Var(a) = B_MA2/B_M - (B_MA/B_M)^2; between-cell "
                     "part = D_MpA2/D_Mp - (D_MpA/D_Mp)^2\n");
      }
      std::fflush(track_agefp);
    }
  }
  if (track_on) {
    if (global_variable::my_rank == 0) {
      std::string fname = pin->GetString("job","basename") + ".track.txt";
      // [RST] changed: append on a restart (the tracked tracers are chosen again after
      // the restart, under a new header). was: std::fopen(fname.c_str(),"w")
      track_fp = std::fopen(fname.c_str(), rst_is_restart ? "a" : "w");
      if (track_fp == nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Could not open " << fname << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
  }

  // set dimensions of particle arrays. Note particles only work in 2D/3D
  if (pmy_pack->pmesh->one_d) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Particles only work in 2D/3D, but 1D problem initialized" <<std::endl;
    std::exit(EXIT_FAILURE);
  }
  switch (particle_type) {
    case ParticleType::cosmic_ray:
      {
        // save particle position then velocity for compiler optimizations even though
        // 2d runs will not require all six real entries
        nrdata = 6;
        nidata = 2;
        break;
      }
    case ParticleType::lagrangian_tracer:
      {
        //nrdata = 3;
        nrdata = 7; // incresed to 7 to store particle mass/weight for lagrangian_mc and ito_2
        if (track_events) {nrdata = 8;}  // [TRACK] slot IPTIN = band entry time
        nidata = 4;  // gid, ptag, lastmove, lastlevel (rseed computed on-the-fly)
        if (track_events) {nidata = 5;}  // [TRACK] slot PSIDE = last side outside band
        // [HYST] added: slots IPTIN_T, IPTEX_T, IPTIN_M and PSIDE_T, PXSIDE_T, PSIDE_M
        if (track_hyst) {nrdata = 11; nidata = 8;}
        // gid, ptag, lastmove, lastlevel
        // lastmove:
        //  if >= 0 => save parity of current zone stored as (i_isodd,j_isodd,k_isodd) * 8
        //  if -1   => freeze particle and perform no updates or position checks
        //  if -2   => remove from domain at next chance (TODO NOT IMPLEMENTED)
        break;
      }
    default:
      break;
  }
  Kokkos::realloc(prtcl_rdata, nrdata, nprtcl_thispack);
  Kokkos::realloc(prtcl_idata, nidata, nprtcl_thispack);

  // Initialize random number generator pool with seed based on gids
  rand_pool64 = Kokkos::Random_XorShift64_Pool<>(random_seed);

  // allocate boundary object
  min_radius = -1;
  pbval_part = new ParticlesBoundaryValues(this, pin);
}

//----------------------------------------------------------------------------------------
// destructor

Particles::~Particles() {
  if (track_fp != nullptr) {std::fclose(track_fp);}   // [TRACK]
  if (track_evfp != nullptr) {std::fclose(track_evfp);}   // [TRACK]
  if (track_histfp != nullptr) {std::fclose(track_histfp);}   // [TRACK]
  // [AGE] added: close <basename>.agehist.txt (opened when particles/track_agehist = true)
  if (track_agefp != nullptr) {std::fclose(track_agefp);}
  // [HYST] added: close the t_min / margin histogram files and the Little's-law file
  if (track_tminfp != nullptr) {std::fclose(track_tminfp);}
  if (track_margfp != nullptr) {std::fclose(track_margfp);}
  if (track_litfp != nullptr) {std::fclose(track_litfp);}
}

//----------------------------------------------------------------------------------------
// ReallocateParticles()
// Update particle arrays and update internal particle count data for new number of
// particles in this pack. This method does not preserve any existing particle data

void Particles::ReallocateParticles(int new_nprtcl_thispack) {
  // TODO(GNW): maybe check that ntrack is set correctly. also check about whether
  // the rank_order below works given that it might have empty ids

  nprtcl_thispack = new_nprtcl_thispack;
  Kokkos::realloc(prtcl_rdata, nrdata, nprtcl_thispack);
  Kokkos::realloc(prtcl_idata, nidata, nprtcl_thispack);
}

//----------------------------------------------------------------------------------------
// CreateParticleTags()
// Assigns tags to particles (unique integer).  Note that tracked particles are always
// those with tag numbers less than ntrack.

void Particles::CreateParticleTags(ParameterInput *pin) {
  std::string assign = pin->GetOrAddString("particles","assign_tag","index_order");

  // tags are assigned sequentially within this rank, starting at 0 with rank=0
  if (assign.compare("index_order") == 0) {
    int tagstart = 0;
    for (int n=1; n<=global_variable::my_rank; ++n) {
      tagstart += pmy_pack->pmesh->nprtcl_eachrank[n-1];
    }

    auto &pi = prtcl_idata;
    par_for("ptags",DevExeSpace(),0,(nprtcl_thispack-1),
    KOKKOS_LAMBDA(const int p) {
      pi(PTAG,p) = tagstart + p;
    });

  // tags are assigned sequentially across ranks
  } else if (assign.compare("rank_order") == 0) {
    int myrank = global_variable::my_rank;
    int nranks = global_variable::nranks;
    auto &pi = prtcl_idata;
    par_for("ptags",DevExeSpace(),0,(nprtcl_thispack-1),
    KOKKOS_LAMBDA(const int p) {
      pi(PTAG,p) = myrank + nranks*p;
    });

  // tag algorithm not recognized, so quit with error
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Particle tag assignment type = '" << assign << "' not recognized"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

//----------------------------------------------------------------------------------------
//! \fn int Particles::LocalNextFreeTag
//! \brief [RST] added. A tag above every tag this rank has used or knows of: the largest
//! tag in any slot (frozen slots included), the injector's next tag, and the value read
//! from the restart file. The MPI max over ranks is the run's first never-used tag.

int Particles::LocalNextFreeTag() {
  int maxtag = -1;
  if (nprtcl_thispack > 0) {
    auto pi0 = prtcl_idata;
    Kokkos::parallel_reduce("rst_maxtag",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nprtcl_thispack),
      KOKKOS_LAMBDA(const int p, int &mx) {
        if (pi0(PTAG,p) > mx) {mx = pi0(PTAG,p);}
      }, Kokkos::Max<int>(maxtag));
  }
  int next = std::max(maxtag + 1, rst_tag_next);
  if (inject_init) {
    // injected tags are base + rank + nranks*k for k < count on every rank, so all of
    // them are below base + nranks*max_count; the MPI max in the writer covers max_count
    next = std::max(next, inject_tag_base + global_variable::nranks*inject_tag_count);
  }
  return next;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Particles::ReadRestartTask
//! \brief [RST] added. First task of the particle task list on a restart: reads the
//! tracers once, before the first push, then does nothing on later steps.

TaskStatus Particles::ReadRestartTask(Driver *pdriver, int stage) {
  if (rst_pending) {
    ReadParticleRestart();
    rst_pending = false;
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void Particles::ReadParticleRestart
//! \brief [RST] added. Replace the particles of this rank with those in rst_file that sit
//! in a MeshBlock of this rank (selected by their stored MeshBlock gid, so the number of
//! ranks may differ from the run that wrote the file; the mesh must be the same).
//!
//! Two file formats (see res_prtcl.cpp):
//!  magic 43 (new writer): every prtcl_rdata and prtcl_idata column, active tracers only,
//!    plus the cycle and time of the output. Restores the tracers exactly, including mass,
//!    band entry time (IPTIN) and entry side (PSIDE), so visits in progress continue.
//!    The cycle must equal the restart cycle (catches a .prtclrst from the wrong time).
//!  magic 42 (old writer): gid, tag, plastmove, x, y, z only. Positions and tags are
//!    restored; every tracer gets mass <particles>/restart_mass (default: inject_mass,
//!    i.e. equal-mass tracers); band state is unknown, so visits in progress at the
//!    restart are not logged. The time cannot be checked. A file written after the
//!    tracer arrays grew may be incomplete (the old writer used the particle count from
//!    the start of the run): this is detected from the file size.

void Particles::ReadParticleRestart() {
  Mesh *pm = pmy_pack->pmesh;
  const int myrank = global_variable::my_rank;
  auto fatal = [&](const std::string &msg) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " [RST] rank " << myrank << ": "
              << msg << std::endl;
    std::exit(EXIT_FAILURE);
  };
  bool allow_incomplete = rst_pin->GetOrAddBoolean("particles","restart_allow_incomplete",
                                                   false);
  bool allow_mismatch = rst_pin->GetOrAddBoolean("particles","restart_allow_mismatch",
                                                 false);

  // 1. header and file size (every rank reads the file itself; it is read-only)
  std::FILE *fp = std::fopen(rst_file.c_str(), "rb");
  if (fp == nullptr) {fatal("could not open particles/restart_file = " + rst_file);}
  if (fseeko(fp, 0, SEEK_END) != 0) {fatal("seek failed on " + rst_file);}
  const int64_t fsize = static_cast<int64_t>(ftello(fp));
  auto read_at = [&](int64_t off, void *buf, std::size_t nbytes) {
    if (fseeko(fp, static_cast<off_t>(off), SEEK_SET) != 0 ||
        std::fread(buf, 1, nbytes, fp) != nbytes) {
      fatal("read failed in " + rst_file + " (file truncated?)");
    }
  };
  int64_t h[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (fsize < 16) {fatal(rst_file + " is too small to be a particle restart file");}
  read_at(0, h, 2*sizeof(int64_t));
  const int64_t magic = h[0];
  const int64_t ntot = h[1];
  int64_t hdr_bytes = 0, ncols = 0;
  int64_t f_ncycle = -1;
  double f_time = 0.0;
  int nr_f = 0, ni_f = 0;
  // destination of each file column: kind 0 = prtcl_rdata, 1 = prtcl_idata, -1 = drop
  std::vector<int> dkind, didx;
  int col_gid = -1, col_lastmove = -1;
  if (magic == 42) {
    hdr_bytes = 16;
    ncols = 6;
    dkind = {1, 1, 1, 0, 0, 0};
    didx  = {PGID, PTAG, PLASTMOVE, IPX, IPY, IPZ};
    col_gid = 0;
    col_lastmove = 2;
  } else if (magic == 43) {
    if (fsize < 64) {fatal(rst_file + " header is truncated");}
    read_at(0, h, 8*sizeof(int64_t));
    hdr_bytes = 64;
    nr_f = static_cast<int>(h[2]);
    ni_f = static_cast<int>(h[3]);
    f_ncycle = h[4];
    std::memcpy(&f_time, &h[6], sizeof(double));
    rst_tag_next = static_cast<int>(h[7]);   // [RST] added: 0 in files written before
    ncols = nr_f + ni_f;
    for (int c=0; c<nr_f; ++c) {dkind.push_back(c < nrdata ? 0 : -1); didx.push_back(c);}
    for (int c=0; c<ni_f; ++c) {
      dkind.push_back(c < nidata ? 1 : -1);
      didx.push_back(c);
    }
    col_gid = nr_f + PGID;
    col_lastmove = nr_f + PLASTMOVE;
    if ((nr_f != nrdata || ni_f != nidata) && myrank == 0) {
      std::cout << "[RST] WARNING: file has " << nr_f << " real / " << ni_f
                << " integer fields per tracer, this run has " << nrdata << " / " << nidata
                << ". Common fields are copied, extra file fields dropped, missing ones set"
                << " to 0." << std::endl;
    }
    if (f_ncycle != pm->ncycle) {
      std::string msg = "particle restart file is from cycle " + std::to_string(f_ncycle) +
          " (t = " + std::to_string(f_time) + ") but the mesh restart is at cycle " +
          std::to_string(pm->ncycle) + " (t = " + std::to_string(pm->time) + "). Use the "
          ".prtclrst written together with the .rst file.";
      if (!allow_mismatch) {fatal(msg + " (particles/restart_allow_mismatch=true to "
                                  "override)");}
      if (myrank == 0) {std::cout << "[RST] WARNING: " << msg << std::endl;}
    }
  } else {
    fatal(rst_file + " has magic number " + std::to_string(magic) +
          " (expected 42 or 43): not a particle restart file");
  }
  if (ntot < 0) {fatal("negative particle count in " + rst_file);}

  // size check. The old writer advanced each column by the particle count from the start
  // of the run; once injection had grown the arrays, each column overflowed into the next
  // and the next column then overwrote the overflow. The first ntot entries of every
  // column are still correct, the tracers beyond them are lost, and the file is longer
  // than the header says by exactly the number of lost tracers.
  const int64_t expected = hdr_bytes + ncols*ntot*static_cast<int64_t>(sizeof(double));
  if (fsize != expected) {
    int64_t extra = (fsize - expected)/static_cast<int64_t>(sizeof(double));
    std::string msg;
    if (fsize > expected && magic == 42) {
      msg = rst_file + " is INCOMPLETE: about " + std::to_string(extra) + " tracers (the "
            "end of the rank order) were overwritten when it was written, because the old "
            "writer used a stale particle count. Restarting from it loses them.";
    } else {
      msg = rst_file + " has size " + std::to_string(fsize) + " bytes, expected " +
            std::to_string(expected) + " from its header";
    }
    if (fsize < expected || !allow_incomplete) {
      fatal(msg + (fsize > expected ? " (particles/restart_allow_incomplete=true to "
                                      "restart anyway)" : ""));
    }
    if (myrank == 0) {std::cout << "[RST] WARNING: " << msg << std::endl;}
  }
  if (magic == 42 && myrank == 0) {
    std::cout << "[RST] WARNING: old-format particle restart file (magic 42): its time "
              << "cannot be checked, so make sure it was written at the same time as the "
              << ".rst file (same dt in both output blocks). Masses are set to "
              << "restart_mass, and visits in progress at the restart are not logged."
              << std::endl;
  }

  // 2. select the tracers that belong to this rank: active, MeshBlock gid on this rank
  const int gid0 = pmy_pack->gids;
  const int nmb = pmy_pack->nmb_thispack;
  const int64_t chunk = 1 << 20;
  std::vector<double> bufg(chunk), bufl(chunk);
  std::vector<int64_t> sel;
  int64_t nactive_file = 0;
  auto col_off = [&](int c) {
    return hdr_bytes + static_cast<int64_t>(c)*ntot*static_cast<int64_t>(sizeof(double));
  };
  for (int64_t s=0; s<ntot; s+=chunk) {
    const int64_t n = std::min(chunk, ntot - s);
    read_at(col_off(col_gid) + s*8, bufg.data(), n*sizeof(double));
    read_at(col_off(col_lastmove) + s*8, bufl.data(), n*sizeof(double));
    for (int64_t q=0; q<n; ++q) {
      if (bufl[q] < 0.0) continue;         // frozen slot (old format): not a tracer
      ++nactive_file;
      const int g = static_cast<int>(std::llround(bufg[q]));
      if (g >= gid0 && g < gid0 + nmb) {sel.push_back(s + q);}
    }
  }
  const int nsel = static_cast<int>(sel.size());

  // 3. fill the arrays. Only the index range [sel.front(), sel.back()] of each column is
  //    read; with the same rank layout as the writing run this is this rank's own block.
  ReallocateParticles(nsel);               // zero-filled
  auto h_r = Kokkos::create_mirror_view(prtcl_rdata);
  auto h_i = Kokkos::create_mirror_view(prtcl_idata);
  Kokkos::deep_copy(h_r, 0.0);
  Kokkos::deep_copy(h_i, 0);
  if (nsel > 0) {
    const int64_t i0 = sel.front(), i1 = sel.back() + 1;
    for (int c=0; c<ncols; ++c) {
      if (dkind[c] < 0) continue;
      int k = 0;
      for (int64_t s=i0; s<i1; s+=chunk) {
        const int64_t n = std::min(chunk, i1 - s);
        read_at(col_off(c) + s*8, bufg.data(), n*sizeof(double));
        while (k < nsel && sel[k] < s + n) {
          const double v = bufg[sel[k] - s];
          if (dkind[c] == 0) {
            h_r(didx[c], k) = static_cast<Real>(v);
          } else {
            h_i(didx[c], k) = static_cast<int>(std::llround(v));
          }
          ++k;
        }
      }
    }
  }
  std::fclose(fp);

  // old format: fields that were not saved
  if (magic == 42) {
    // restart_mass if given (> 0), otherwise inject_mass (the equal tracer mass)
    Real mass = rst_pin->GetOrAddReal("particles","restart_mass",0.0);
    if (mass <= 0.0) {mass = inject_mass;}
    if (mass <= 0.0 && particle_type == ParticleType::lagrangian_tracer) {
      fatal("old-format file has no tracer masses, and neither particles/restart_mass "
            "nor particles/inject_mass is > 0; set particles/restart_mass to the tracer "
            "mass");
    }
    if (myrank == 0) {
      std::printf("[RST] old format: every tracer gets mass %.10e\n",
                  static_cast<double>(mass));
    }
    auto &mblev = pmy_pack->pmb->mb_lev;
    for (int p=0; p<nsel; ++p) {
      if (nrdata > IPM) {h_r(IPM,p) = mass;}
      h_i(PLASTLEVEL,p) = mblev.h_view(h_i(PGID,p) - gid0);
    }
  }

  // 4. checks: every tracer inside its MeshBlock, no duplicated tag on this rank
  {
    auto &mbs = pmy_pack->pmb->mb_size;
    int nbad = 0;
    for (int p=0; p<nsel; ++p) {
      const int m = h_i(PGID,p) - gid0;
      const auto &b = mbs.h_view(m);
      const Real tol = 1.0e-8*b.dx1;
      bool ok = (h_r(IPX,p) >= b.x1min - tol && h_r(IPX,p) <= b.x1max + tol);
      if (pm->multi_d) {ok = ok && (h_r(IPY,p) >= b.x2min - tol &&
                                    h_r(IPY,p) <= b.x2max + tol);}
      if (pm->three_d) {ok = ok && (h_r(IPZ,p) >= b.x3min - tol &&
                                    h_r(IPZ,p) <= b.x3max + tol);}
      if (!ok) {++nbad;}
    }
    if (nbad > 0) {
      fatal(std::to_string(nbad) + " tracers lie outside the MeshBlock their gid points "
            "to: the mesh (size, MeshBlock size or refinement) differs from the run that "
            "wrote " + rst_file);
    }
    std::vector<int> tags(nsel);
    for (int p=0; p<nsel; ++p) {tags[p] = h_i(PTAG,p);}
    std::sort(tags.begin(), tags.end());
    if (std::adjacent_find(tags.begin(), tags.end()) != tags.end()) {
      fatal("duplicated tracer tags in " + rst_file);
    }
  }
  Kokkos::deep_copy(prtcl_rdata, h_r);
  Kokkos::deep_copy(prtcl_idata, h_i);

  // 5. band-tracking state: continue the visits in progress only if the file holds them
  if (track_events) {
    track_events_init = (magic == 43 && nr_f > IPTIN && ni_f > PSIDE);
  }
  // [HYST] added: continue the t_min / margin visits if the file holds their state.
  // Otherwise RecordBandEvents starts them from the raw state (IPTIN, PSIDE) on its first
  // call, so a run restarted from a file written without track_hyst works.
  if (track_hyst) {
    track_hyst_init = (magic == 43 && nr_f > IPTIN_M && ni_f > PSIDE_M);
  }

  // 6. particle counts kept by the Mesh (used by the outputs)
  pm->nprtcl_thisrank = nsel;
  pm->nprtcl_eachrank[myrank] = nsel;
#if MPI_PARALLEL_ENABLED
  MPI_Allgather(&nsel, 1, MPI_INT, pm->nprtcl_eachrank, 1, MPI_INT, MPI_COMM_WORLD);
#endif
  int64_t nloaded = 0;
  for (int n=0; n<global_variable::nranks; ++n) {nloaded += pm->nprtcl_eachrank[n];}
  pm->nprtcl_total = static_cast<int>(nloaded);
  if (nloaded != nactive_file) {
    fatal(std::to_string(nactive_file - nloaded) + " tracers in " + rst_file + " belong "
          "to MeshBlocks that are not on any rank: the mesh differs from the writing run");
  }

  // [RST] added: next free tag. Files without it (old format, or magic 43 written before
  // header[7] was used) only give the largest tag still in the domain, so tags of tracers
  // that had already left may be given out again to injected tracers.
  if (rst_tag_next <= 0) {
    int mx = -1;
    for (int p=0; p<nsel; ++p) {mx = std::max(mx, h_i(PTAG,p));}
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &mx, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    rst_tag_next = mx + 1;
    if (myrank == 0) {
      std::cout << "[RST] WARNING: " << rst_file << " does not store the next free tag; "
                << "using (largest tag in the file) + 1 = " << rst_tag_next << ". Tags of "
                << "tracers that left the domain before the restart may be reused."
                << std::endl;
    }
  }

  // 7. summary with column sums, to compare with the line the writer printed
  const int nsum = nrdata + nidata + 1;
  std::vector<double> lsum(nsum, 0.0), gsum(nsum, 0.0);
  for (int p=0; p<nsel; ++p) {
    for (int c=0; c<nrdata; ++c) {lsum[c] += static_cast<double>(h_r(c,p));}
    for (int c=0; c<nidata; ++c) {lsum[nrdata + c] += static_cast<double>(h_i(c,p));}
  }
  lsum[nsum-1] = static_cast<double>(nsel);
#if MPI_PARALLEL_ENABLED
  MPI_Reduce(lsum.data(), gsum.data(), nsum, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
#else
  gsum = lsum;
#endif
  if (myrank == 0) {
    std::printf("[RST] read %.0f tracers from %s (format %d", gsum[nsum-1],
                rst_file.c_str(), static_cast<int>(magic));
    if (magic == 43) {
      std::printf(", written at cycle %lld t = %.10e",
                  static_cast<long long>(f_ncycle), f_time);
    }
    std::printf(", next free tag %d", rst_tag_next);   // [RST] added
    std::printf(")\n[RST]   column sums: real");
    for (int c=0; c<nrdata; ++c) {std::printf(" %.10e", gsum[c]);}
    std::printf("  int");
    for (int c=0; c<nidata; ++c) {std::printf(" %.0f", gsum[nrdata + c]);}
    std::printf("\n[RST]   band visits in progress %s\n",
                !track_events ? "(track_events off)" :
                (track_events_init ? "CONTINUE" : "are NOT logged (state not in file)"));
    std::fflush(stdout);
  }

  // the next .rst file must not point at this .prtclrst again
  rst_pin->SetString("particles","restart_file","");
}

} // namespace particles
