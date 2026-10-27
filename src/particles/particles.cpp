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

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "bvals/bvals.hpp"
#include "units/units.hpp"   // [TRACK] temperature unit for the history file
#include "particles.hpp"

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
    track_evfp = std::fopen(fname.c_str(),"w");
    if (track_evfp == nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Could not open " << fname << std::endl;
      std::exit(EXIT_FAILURE);
    }
    std::fprintf(track_evfp, "# band %g <= T < %g K\n",
                 static_cast<double>(track_tlo), static_cast<double>(track_thi));
    std::fprintf(track_evfp, "# columns: tag t_in t_out exit_side\n");
    std::fprintf(track_evfp, "# t_in = end of first step in band, t_out = end of first "
                 "step out of band; exit_side +1 = hot, -1 = cold, "
                 "2 = left the domain\n");   // [BND] was: "... -1 = cold\n"
  }
  if (track_events) {
    track_evcount = Kokkos::View<int, DevMemSpace>("track_evcount");
    // [BND] was: DvceArray2D<Real>("track_hist", 8, track_hist_nbins);
    track_hist = DvceArray2D<Real>("track_hist", 2*track_ncls, track_hist_nbins);
    if (global_variable::my_rank == 0) {
      std::string fname = pin->GetString("job","basename") + ".reshist.txt";
      track_histfp = std::fopen(fname.c_str(),"w");
      if (track_histfp == nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Could not open " << fname << std::endl;
        std::exit(EXIT_FAILURE);
      }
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
    }
  }
  if (track_on) {
    if (global_variable::my_rank == 0) {
      std::string fname = pin->GetString("job","basename") + ".track.txt";
      track_fp = std::fopen(fname.c_str(),"w");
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

} // namespace particles
