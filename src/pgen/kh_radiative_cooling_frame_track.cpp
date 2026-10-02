
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file kh_radiative_cooling.cpp
//  \brief Problem generator for KH instability with radiative cooling.
//  Sets up different initial conditions selected by flag "iprob"
//    - iprob=1 : tanh profile with multiple mode perturbation
//  Can add other iprob flags for different initial setups.
//  Can also turn on radiative cooling by setting "ism_cooling" to true in the input file.

#include <iostream>
#include <sstream>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "coordinates/adm.hpp"
#include "pgen.hpp"
#include "srcterms/ismcooling.hpp" // Included ISM cooling function
#include "units/units.hpp"
#include "marching_cubes_area.hpp" 
#include "xray_age.hpp"             // [XAGE] Eulerian X-ray age scalar
#include "utils/random.hpp"

// [PARTICLES] headers for Lagrangian tracer particles + per-cell RNG
#include "particles/particles.hpp"
#include <Kokkos_Random.hpp>
#include <string>

#include "globals.hpp"       // for global_variable::my_rank in diagnostic
#if MPI_PARALLEL_ENABLED
#include <mpi.h>             // for MPI_Allreduce
#endif

//----------------------------------------------------------------------------------------
//! \fn
//  \brief Problem Generator for KHI with radiative cooling

Real pressure, density_hot, density_cold, velocityx_hot, velocityx_cold, scalar_hot, scalar_cold; // global variables for the boundary function
Real trml_slab_frac = 0.1;

void constant_bcs(Mesh *pm); // forward declaration
void TRMLSrcTerms(Mesh *pm, const Real bdt); // forward declaration of source term function

// [XAGE] user source = frame boost (unchanged) + X-ray age update; final = flush histogram
bool trml_boost = true;                        // <problem>/trml_boost
void TRMLAllSrcTerms(Mesh *pm, const Real bdt);
void XageFinal(ParameterInput *pin, Mesh *pm);

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  // [XAGE] "if (restart) return;" moved further down: on a restart the globals used by
  // constant_bcs and all enrolled functions must still be set up.
  // read problem parameters from input file
  int iprob  = pin->GetReal("problem","iprob");
  Real amp   = pin->GetOrAddReal("problem","amp",0.01);                   // amplitude of perturbation  
  Real sigma = pin->GetOrAddReal("problem","sigma",0.05);                 // characteristic length for the region where perturbation is applied
  Real vx_hot = pin->GetOrAddReal("problem","vx_hot",0.0);                 // x-velocity of the hot phase
  Real vx_cold = pin->GetOrAddReal("problem","vx_cold",0.0);               // x-velocity of the cold phase
  Real a_char = pin->GetOrAddReal("problem","a_char", 0.01);         // characteristic width of the interface
  Real rho_cold  = pin->GetOrAddReal("problem","rho_cold",1.0);      // cold phase density
  Real rho_hot   = pin->GetOrAddReal("problem","rho_hot",0.1);       // hot temp phase density
  Real y0    = pin->GetOrAddReal("problem","y0",0.5);                // mean scalar value
  Real y1    = pin->GetOrAddReal("problem","y1",0.5);                // difference in scalar values for both phases
  Real p_in  = pin->GetOrAddReal("problem","press",20.0);       	   // initial pressure
  Real cold_frac = pin->GetOrAddReal("problem","cold_frac",0.5);     // fraction of the domain in y-direction that is cold
  

  // initialising globals
  pressure = p_in;
  density_cold = rho_cold;              // density of the cold phase
  density_hot  = rho_hot;               // density of the hot phase
  velocityx_hot = vx_hot;                // x-velocity of the hot phase
  velocityx_cold = vx_cold;              // x-velocity of the cold phase
  scalar_cold = y0+y1;                  // scalar value for high density region
  scalar_hot  = y0-y1;                  // scalar value for low density region

  trml_slab_frac = pin->GetOrAddReal("problem","slab_frac", 0.1);

  //user_hist_func = KHHistory;
  user_bcs_func = constant_bcs;

  // [XAGE] enrol a wrapper that calls TRMLSrcTerms (frame correction) and then the
  // X-ray age update; trml_boost=false keeps the boost off if user_srcs was off before.
  trml_boost = pin->GetOrAddBoolean("problem","trml_boost",true);
  user_srcs_func = TRMLAllSrcTerms;
  pgen_final_func = XageFinal;           // [XAGE] write last histogram record

  mc::InitTables(pin);                   // builds device tables once, reads the input params
  user_hist_func = MarchingCubesArea;    // fires every dt_hst


  // capture variables for kernel
  auto &indcs = pmy_mesh_->mb_indcs;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  
  auto &size = pmbp->pmb->mb_size;

  Real gm1;
  int nfluid, nscalars;                 // number of fluid variables and scalars

  if (pmbp->phydro != nullptr) {
    gm1 = (pmbp->phydro->peos->eos_data.gamma) - 1.0;
    nfluid = pmbp->phydro->nhydro;
    nscalars = pmbp->phydro->nscalars;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "This simulation requires Hydro" << std::endl;
    exit(EXIT_FAILURE);
  }

  auto &w0_ = pmbp->phydro->w0;

  if (nscalars == 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "This simulation requires nscalars != 0" << std::endl;
    exit(EXIT_FAILURE);
  }

  xage::Init(pin, pmbp);                 // [XAGE] read <problem>/xage* parameters
  if (restart) return;                   // [XAGE] moved here from the top
  const int ix_age = xage::P.on ? xage::P.ix : -1;   // [XAGE] index of age, -1 if off

  // Coordinates of mesh extremes
  Real x1min_mesh = pmy_mesh_->mesh_size.x1min;         
  Real x1max_mesh = pmy_mesh_->mesh_size.x1max;
  Real x2min_mesh = pmy_mesh_->mesh_size.x2min;
  Real x2max_mesh = pmy_mesh_->mesh_size.x2max;
  Real x3min_mesh = pmy_mesh_->mesh_size.x3min;
  Real x3max_mesh = pmy_mesh_->mesh_size.x3max;

  Real L_x = x1max_mesh - x1min_mesh;             // length of the domain in x1 direction
  Real L_y = x2max_mesh - x2min_mesh;             // length of the domain in x2 direction
  Real L_z = x3max_mesh - x3min_mesh;             // length of the domain in x3 direction
  Real y_cold = x2min_mesh + cold_frac*(L_y);     // y position of the interface between the two phases
  Real rho0  = (rho_cold + rho_hot)/2;            // density mean
  Real rho1 = (rho_cold - rho_hot)/2;             // density difference/2
  Real vshear_half = (vx_hot + vx_cold)/2;
  Real vshear_delta = (vx_hot - vx_cold)/2;

  units::Units my_unit(pin);

  // initialize primitive variables
  Kokkos::Random_XorShift64_Pool<> rand_pool64(pmbp->gids);
  par_for("KHI", DevExeSpace(), 0,(pmbp->nmb_thispack-1),ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {

    // Calculating the cell center coordinates
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    int nx1 = indcs.nx1;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    int nx2 = indcs.nx2;
    Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    int nx3 = indcs.nx3;
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
    Real dens,pres,vx,vy,vz,scal;

    if (iprob == 1) {
        pres = p_in;
        dens = rho0 - rho1*tanh((x2v - y_cold)/a_char);
        vx = vshear_half + vshear_delta*tanh((x2v - y_cold)/a_char);            // this makes relative shear velocity = vx_hot - vx_cold.
        // Adding perturbations to vy. The perturbation is a sum of sine functions with different wavelengths.
        // wavenumbers are k_n = 2n*pi/L_x, where n = 5,10,18,25,32.
        Real perturb_x = sin(2.0*5.0*M_PI*x1v/L_x)+sin(2.0*10.0*M_PI*x1v/L_x)+sin(2.0*18.0*M_PI*x1v/L_x)+sin(2.0*25.0*M_PI*x1v/L_x)+sin(2.0*32.0*M_PI*x1v/L_x);
        // [2D-SAFE] In a 2D run the single x3 cell sits at x3v=0, so every sin() below
        // evaluates to 0 and the vy perturbation vanishes -> the KHI is never seeded.
        // Fall back to 1.0 in 2D; keep the full z-perturbation spectrum in 3D.
        Real perturb_z = (nx3 > 1)
          ? (sin(2.0*5.0*M_PI*x3v/L_z)+sin(2.0*10.0*M_PI*x3v/L_z)+sin(2.0*18.0*M_PI*x3v/L_z)+sin(2.0*25.0*M_PI*x3v/L_z)+sin(2.0*32.0*M_PI*x3v/L_z))
          : 1.0;
        vy = -amp*2.0*vshear_delta*(perturb_x)*(perturb_z)*exp( -SQR((x2v - y_cold)/sigma) );
        vz = 0.0;
        scal = y0 - y1*tanh((x2v - y_cold)/a_char);
    }

    else if (iprob == 2) {
      pres = p_in;
      dens = rho0 - rho1*tanh((x2v - y_cold)/a_char);
      vx = vshear_half + vshear_delta*tanh((x2v - y_cold)/a_char); // this makes relative shear velocity = vx_hot - vx_cold.
      auto rand_gen = rand_pool64.get_state();  // get random number state this thread
      Real perturb = rand_gen.frand()-0.5; // random perturbation in the range [-0.5, 0.5]
      vy = -amp*2.0*vshear_delta*(perturb)*exp( -SQR((x2v - y_cold)/sigma) );
      vz = 0.0;
      scal = y0 - y1*tanh((x2v - y_cold)/a_char);
      rand_pool64.free_state(rand_gen);  // free state for use by other threads
    }

    // setting primitives
    w0_(m,IDN,k,j,i) = dens;
    w0_(m,IEN,k,j,i) = pres/gm1;
    w0_(m,IVX,k,j,i) = vx;
    w0_(m,IVY,k,j,i) = vy;
    w0_(m,IVZ,k,j,i) = vz;
    // adding passive scalars
    for (int n=nfluid; n<(nfluid+nscalars); ++n) {
      w0_(m,n,k,j,i) = (n == ix_age) ? 0.0 : scal;   // [XAGE] age starts at 0
    } 
  });

  // Convert primitives to conserved
  if (pmbp->phydro != nullptr) {
      auto &u0_ = pmbp->phydro->u0;
      pmbp->phydro->peos->PrimToCons(w0_, u0_, is, ie, js, je, ks, ke);
    } 

  // ==========================================================================
  // [PARTICLES] Initialise Lagrangian Monte-Carlo tracer particles.
  //
  //   IMPORTANT: pusher = lagrangian_mc is a MASS-FLUX Monte-Carlo tracer
  //   (Genel scheme). The pusher moves each tracer cell-to-cell using the fluid
  //   mass fluxes through the current cell's faces; it does NOT integrate a
  //   stored velocity. The scheme's guarantee -- "in expectation the tracers
  //   sample the same mass transport as the fluid" -- holds ONLY when tracers
  //   are seeded proportional to MASS. So mass weighting is the correct,
  //   validated default and is exactly what TRML mass-flux / entrainment
  //   measurements want (equal-mass tracers => counting tracers = measuring mass).
  //
  //   seed_weighting (<particles>/seed_weighting), default "mass":
  //     "mass"   -> tracer count per cell ~ rho*V  (REQUIRED for any mass-based
  //                 statistic: flux, entrainment, mass budgets, cooled mass).
  //     "volume" -> uniform # per cell. This BREAKS the mass-transport guarantee
  //                 (each tracer no longer represents equal mass). Use ONLY for a
  //                 visualization-only run where you want uniform spatial coverage
  //                 and will not compute mass-weighted statistics. Not recommended.
  //
  //   Placement is at the CELL CENTRE (on-lattice): the MC pusher hops by exactly
  //   one cell width, so cell-centred seeding keeps tracers on the natural lattice.
  //   Co-located tracers do NOT share trajectories -- each draws its own stateless
  //   random number (PTAG, ncycle, seed), so they de-correlate on their own.
  //
  //   Runs only if a <particles> block exists in the input (else ppart == nullptr).
  //   Tags (PTAG) are assigned later by Mesh::FinalizeParticleDataStructures();
  //   we set PGID, PLASTMOVE=0 (active), and PLASTLEVEL here.
  // ==========================================================================
if (pmbp->ppart != nullptr) {
    auto &u0_    = pmbp->phydro->u0;          // conserved vars; IDN slot = density
    auto &mbsize = pmy_mesh_->pmb_pack->pmb->mb_size;
    auto &mblev  = pmy_mesh_->pmb_pack->pmb->mb_lev;
    auto gids    = pmy_mesh_->pmb_pack->gids;

    int is_ = indcs.is, js_ = indcs.js, ks_ = indcs.ks;
    int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;

    Kokkos::Random_XorShift64_Pool<> rand_pool64(pmbp->gids);

    // ---- particle controls ----
    Real target_nparticles = pin->GetOrAddReal("particles","target_count",1.0e5);

    // ---- Custom PDF Controls (TRML Mixing Layer on Y-axis) ----
    // You can also expose these to the .athinput file via GetOrAddReal
    Real y0 = 0.0;     // Interface position
    Real sigma = 0.1; // Mixing layer width
    Real N_hot = 8.0; // High particle count baseline for hot side (y > 0)
    Real N_cold = 2.0; // Low particle count baseline for cold side (y < 0)
    Real N_mix = 12.0; // Intense burst of particles right at the shear layer

    const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
    const int nkji  = nx3*nx2*nx1;
    const int nji   = nx2*nx1;

    // ---- 1. Total custom weighting summed over the whole domain ----
    Real total_weight = 0.0;
    Kokkos::parallel_reduce("pgen_pweight",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
      KOKKOS_LAMBDA(const int &idx, Real &lsum) {
        int m = idx/nkji;
        int k = (idx - m*nkji)/nji;
        int j = (idx - m*nkji - k*nji)/nx1;
        
        Real y = CellCenterX(j, nx2, mbsize.d_view(m).x2min, mbsize.d_view(m).x2max);
        Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2*mbsize.d_view(m).dx3;
        
        // Custom spatial PDF based on Y-coordinate
        Real n_pdf = (y > y0) ? N_hot : N_cold;
        n_pdf += N_mix * exp(-(y - y0)*(y - y0) / (2.0 * sigma * sigma));
        
        lsum += (n_pdf * vol);
      }, total_weight);

#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &total_weight, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    Real weight_per_particle = total_weight / target_nparticles;

    // ---- 2. Per-cell particle count using custom PDF ----
    DualArray2D<int> nparticles_per_zone("partperzone", nmkji, 2);
    par_for("particle_count", DevExeSpace(), 0, nmkji-1,
    KOKKOS_LAMBDA(int idx) {
      int m = idx/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      
      Real y = CellCenterX(j, nx2, mbsize.d_view(m).x2min, mbsize.d_view(m).x2max);
      Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2*mbsize.d_view(m).dx3;
      
      Real n_pdf = (y > y0) ? N_hot : N_cold;
      n_pdf += N_mix * exp(-(y - y0)*(y - y0) / (2.0 * sigma * sigma));
      
      Real nppc = (n_pdf * vol) / weight_per_particle;
      int  np   = static_cast<int>(nppc);
      Real frac = fabs(fmod(nppc, 1.0));
      
      auto rng = rand_pool64.get_state();
      if (rng.frand() < frac) np += 1;
      rand_pool64.free_state(rng);
      
      nparticles_per_zone.d_view(idx,0) = np;
    });

    // ---- 3. Host prefix-sum -> per-zone starting index ----
    nparticles_per_zone.template modify<DevExeSpace>();
    nparticles_per_zone.template sync<HostMemSpace>();
    int nparticles_thispack = 0;
    for (int idx=0; idx<nmkji; ++idx) {
      nparticles_per_zone.h_view(idx,1) = nparticles_thispack;
      nparticles_thispack += nparticles_per_zone.h_view(idx,0);
    }
    nparticles_per_zone.template modify<HostMemSpace>();
    nparticles_per_zone.template sync<DevMemSpace>();

    int nptot = nparticles_thispack;
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &nptot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (global_variable::my_rank == 0) {
      std::cout << "[PARTICLES] custom_pdf target=" << target_nparticles
                << "  realised(domain)=" << nptot << std::endl;
    }
    std::cout << "[PARTICLES] rank-local pack count = " << nparticles_thispack << std::endl;

    // ---- 4. Allocate and place particles (STRICTLY CELL-CENTERED) ----
    pmy_mesh_->pmb_pack->ppart->ReallocateParticles(nparticles_thispack);
    auto &pr = pmy_mesh_->pmb_pack->ppart->prtcl_rdata;
    auto &pi = pmy_mesh_->pmb_pack->ppart->prtcl_idata;

    par_for("part_init", DevExeSpace(), 0, nmkji-1,
    KOKKOS_LAMBDA(int idx) {
      int m = idx/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is_;
      k += ks_; j += js_;

      int np    = nparticles_per_zone.d_view(idx,0);
      int pidx0 = nparticles_per_zone.d_view(idx,1);

      if (np > 0) {
        Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2*mbsize.d_view(m).dx3;
        Real cell_density = u0_(m,IDN,k,j,i);
        
        // Calculate the physical mass each particle in this cell must carry
        Real particle_mass = (cell_density * vol) / static_cast<Real>(np);

        for (int p=0; p<np; ++p) {
          int pidx = p + pidx0;
          pi(PGID,pidx)       = gids + m;
          
          // Must explicitly be 0 for active fresh-run MC tracers
          pi(PLASTMOVE,pidx)  = 0;               
          pi(PLASTLEVEL,pidx) = mblev.d_view(m);
          
          // NO RANDOM SCATTER: Particles must remain perfectly on-lattice 
          // because MC jumps are exactly one cell width.
          pr(IPX,pidx) = CellCenterX(i-is_, nx1, mbsize.d_view(m).x1min, mbsize.d_view(m).x1max);
          pr(IPY,pidx) = CellCenterX(j-js_, nx2, mbsize.d_view(m).x2min, mbsize.d_view(m).x2max);
          pr(IPZ,pidx) = CellCenterX(k-ks_, nx3, mbsize.d_view(m).x3min, mbsize.d_view(m).x3max);

          // Assign the specific mass/weight to the particle
          // NOTE: See the warning below regarding IPM
          pr(IPM, pidx) = particle_mass; 
        }
      }
    });

    Real total_particle_mass = 0.0;
    
    // Sum the mass of all local particles on this rank
    Kokkos::parallel_reduce("check_particle_mass",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nparticles_thispack),
      KOKKOS_LAMBDA(const int &p, Real &lsum) {
        lsum += pr(IPM, p);
      }, total_particle_mass);

    Real total_fluid_mass = 0.0;
    
    // Sum the Eulerian fluid mass on this rank
    Kokkos::parallel_reduce("check_fluid_mass",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
      KOKKOS_LAMBDA(const int &idx, Real &lsum) {
        int m = idx/nkji;
        int k = (idx - m*nkji)/nji;
        int j = (idx - m*nkji - k*nji)/nx1;
        int i = (idx - m*nkji - k*nji - j*nx1) + is_;
        k += ks_; j += js_;
        
        Real vol = mbsize.d_view(m).dx1 * mbsize.d_view(m).dx2 * mbsize.d_view(m).dx3;
        lsum += u0_(m,IDN,k,j,i) * vol;
      }, total_fluid_mass);

#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &total_particle_mass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &total_fluid_mass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

    if (global_variable::my_rank == 0) {
      std::cout << "[SANITY CHECK] Fluid Mass = " << total_fluid_mass 
                << " | Tracer Mass = " << total_particle_mass 
                << " | Diff = " << fabs(total_fluid_mass - total_particle_mass) 
                << std::endl;
    }
  
  }

  return;
}

void constant_bcs (Mesh *pm) {
    auto &indcs = pm->mb_indcs;
    int &ng = indcs.ng;
    int n1 = indcs.nx1 + 2*ng;
    int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
    int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
    int &is = indcs.is;  int &ie  = indcs.ie;
    int &js = indcs.js;  int &je  = indcs.je;
    int &ks = indcs.ks;  int &ke  = indcs.ke;
    auto &mb_bcs = pm->pmb_pack->pmb->mb_bcs;
    MeshBlockPack *pmbp = pm->pmb_pack;

    Real gm1 = pmbp->phydro->peos->eos_data.gamma - 1.0;

    DvceArray5D<Real> u0_, w0_;
    u0_ = pm->pmb_pack->phydro->u0;
    w0_ = pm->pmb_pack->phydro->w0;
    int nmb = pm->pmb_pack->nmb_thispack;
    int &nfluid = pmbp->phydro->nhydro;
    int &nscalars = pmbp->phydro->nscalars;

    if (pm->pmb_pack->phydro != nullptr) {
      pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),js-ng,js,0,(n3-1));
      pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),je,je+ng,0,(n3-1));
    }

    Real dens_cold = density_cold;
    Real dens_hot  = density_hot;
    Real pres0     = pressure;
    Real vx_cold   = velocityx_cold;
    Real vx_hot    = velocityx_hot;
    Real scal_cold = scalar_cold;
    Real scal_hot  = scalar_hot;
    Real gm1_loc   = gm1;
    int ng_loc     = ng;
    int js_loc     = js;
    int je_loc     = je;
    int nfluid_loc = nfluid;
    int nscalars_loc = nscalars;
    const int ix_age = xage::P.on ? xage::P.ix : -1;  // [XAGE] inflowing gas has age 0

    par_for("kh_bcs", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n1-1),
      KOKKOS_LAMBDA(int m, int k, int i) {
        if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
          for (int j=0; j<ng_loc; ++j) {
            w0_(m,IDN,k,js_loc-j-1,i) = dens_cold;
            w0_(m,IEN,k,js_loc-j-1,i) = pres0/gm1_loc;
            w0_(m,IVX,k,js_loc-j-1,i) = vx_cold;
            w0_(m,IVY,k,js_loc-j-1,i) = w0_(m,IVY,k,js_loc,i);
            w0_(m,IVZ,k,js_loc-j-1,i) = w0_(m,IVZ,k,js_loc,i);
            for (int n=nfluid_loc; n<(nfluid_loc+nscalars_loc); ++n) {
              w0_(m,n,k,js_loc-j-1,i) = (n == ix_age) ? 0.0 : scal_cold;  // [XAGE]
            }
          }
        }
        if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
          for (int j=0; j<ng_loc; ++j) {
            w0_(m,IDN,k,je_loc+j+1,i) = dens_hot;
            w0_(m,IEN,k,je_loc+j+1,i) = pres0/gm1_loc;
            w0_(m,IVX,k,je_loc+j+1,i) = vx_hot;
            w0_(m,IVY,k,je_loc+j+1,i) = w0_(m,IVY,k,je_loc,i);
            w0_(m,IVZ,k,je_loc+j+1,i) = w0_(m,IVZ,k,je_loc,i);
            for (int n=nfluid_loc; n<(nfluid_loc+nscalars_loc); ++n) {
              w0_(m,n,k,je_loc+j+1,i) = (n == ix_age) ? 0.0 : scal_hot;   // [XAGE]
            }
          }
        }
    });

    if (pm->pmb_pack->phydro != nullptr) {
      pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),js-ng,js-1,0,(n3-1));
      pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),je+1,je+ng,0,(n3-1));
    }
}

// [TRML] ================================================================================
//! \fn void TRMLSrcTerms
//! \brief Compute v_TRML from the Reynolds-decomposition formula and subtract it from
//!        every cell's y-velocity (IVY / IM2) each RK sub-step.
//!
//! Your box layout (from the input file):
//!   x1 (x) : periodic                   10 pc wide
//!   x2 (y) : outflow top & bottom  <--- drift direction, 40 pc tall
//!   x3 (z) : periodic                   10 pc wide
//!
//! The TRML interface drifts in y, so we:
//!   (a) average rho and rho*vy over thin slabs at the top (hot) and bottom (cold) of y
//!   (b) compute v_TRML_y = [ <rho*vy>_hot - <rho*vy>_cold ] / [ <rho>_hot - <rho>_cold ]
//!   (c) subtract v_TRML from every cell (Galilean boost in y)
//!
//! MPI: reductions stay on-device (Kokkos atomics), then a single Kokkos::deep_copy
//!      brings 6 scalars to host for MPI_Allreduce.  Safe with or without GPU-aware MPI.
// [TRML] ================================================================================
void TRMLSrcTerms(Mesh *pm, const Real bdt) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  if (pmbp->phydro == nullptr) {
    std::cout << "[TRML] WARNING: phydro is null, returning immediately" << std::endl;
    
    return;
  }

  if (global_variable::my_rank == 0) {
    static bool first_call = true;
    if (first_call) {
      std::cout << "[TRML] TRMLSrcTerms entered for the first time. Function is hooked correctly." << std::endl;
      std::cout.flush();
      first_call = false;
    }
  }

  auto &indcs = pm->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  int nmb1 = pmbp->nmb_thispack - 1;

  auto &size = pmbp->pmb->mb_size;
  auto &w0   = pmbp->phydro->w0;  // primitives (rho, vx, vy, vz, P)
  auto &u0   = pmbp->phydro->u0;  // conserved (rho, mx, my, mz, E)

  // y-extents of the full mesh
  Real ymin = pm->mesh_size.x2min;  // -20 pc (from your input file)
  Real ymax = pm->mesh_size.x2max;  // +20 pc
  Real Ly   = ymax - ymin;          // 40 pc

  // [TRML] Slab boundaries: outer slab_frac of the box on each side.
  // With slab_frac=0.1 these are the outermost 4 pc on each side,
  // well away from the turbulent interface.
  Real slab        = trml_slab_frac;
  Real y_cold_max  = ymin + slab * Ly;  // cold slab:  y  < y_cold_max  (bottom)
  Real y_hot_min   = ymax - slab * Ly;  // hot  slab:  y  > y_hot_min   (top)

  // [TRML] Six accumulation slots on the GPU:
  //   slot 0: sum(rho)   in hot  slab
  //   slot 1: sum(rho*vy) in hot  slab
  //   slot 2: sum(rho)   in cold slab
  //   slot 3: sum(rho*vy) in cold slab
  //   slot 4: cell count in hot  slab
  //   slot 5: cell count in cold slab
  Kokkos::View<Real[6], Kokkos::DefaultExecutionSpace> d_sums("trml_sums");
  Kokkos::deep_copy(d_sums, 0.0);

  int total_cells = (nmb1+1) * nx3 * nx2 * nx1;

  // [TRML] Flat parallel_for over every active cell.  Atomic adds accumulate the
  // six partial sums without race conditions on both CPU and GPU backends.
  Kokkos::parallel_for("trml_reduce",
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, total_cells),
    KOKKOS_LAMBDA(int idx) {
      // Unpack flat index → (m, k, j, i)
      int i   = idx % nx1 + is;
      int tmp = idx / nx1;
      int j   = tmp % nx2 + js;
          tmp = tmp / nx2;
      int k   = tmp % nx3 + ks;
      int m   = tmp / nx3;
      if (m > nmb1) return;

      // y-coordinate of this cell
      Real yv = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);

      Real rho  = w0(m, IDN, k, j, i);
      Real fluy = rho * w0(m, IVY, k, j, i);  // rho * vy  (from primitives)

      if (yv > y_hot_min) {                    // hot slab (top)
        Kokkos::atomic_add(&d_sums(0), rho);
        Kokkos::atomic_add(&d_sums(1), fluy);
        Kokkos::atomic_add(&d_sums(4), 1.0);
      } else if (yv < y_cold_max) {            // cold slab (bottom)
        Kokkos::atomic_add(&d_sums(2), rho);
        Kokkos::atomic_add(&d_sums(3), fluy);
        Kokkos::atomic_add(&d_sums(5), 1.0);
      }
    }
  );
  Kokkos::fence();

  // [TRML] Copy 6 scalars from GPU → CPU (tiny transfer, done every sub-step)
  auto h_sums = Kokkos::create_mirror_view(d_sums);
  Kokkos::deep_copy(h_sums, d_sums);

#if MPI_PARALLEL_ENABLED
  // [TRML] Sum the partial counts across all MPI ranks.
  // MPI_ATHENA_REAL is float or double depending on compilation flags (athena.hpp).
  Real local_buf[6], global_buf[6];
  for (int n = 0; n < 6; ++n) local_buf[n] = h_sums(n);
  MPI_Allreduce(local_buf, global_buf, 6, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  for (int n = 0; n < 6; ++n) h_sums(n) = global_buf[n];
#endif

  // if (global_variable::my_rank == 0) {
  //   static int dbg_count = 0;
  //   ++dbg_count;
  //   std::cout << "[TRML-DBG] call=" << dbg_count
  //             << "  N_h=" << h_sums(4) << "  N_c=" << h_sums(5)
  //             << "  rho_h=" << h_sums(0) << "  rho_c=" << h_sums(2)
  //             << "  flux_h=" << h_sums(1) << "  flux_c=" << h_sums(3)
  //             << "  ymin=" << pm->mesh_size.x2min
  //             << "  ymax=" << pm->mesh_size.x2max
  //             << "  slab=" << trml_slab_frac
  //             << std::endl;
  //   std::cout.flush();
  // }
  // ── END DEBUG ────────────────────────────────────────────────────────────

  Real N_h = h_sums(4), N_c = h_sums(5);
  if (N_h < 0.5 || N_c < 0.5) {
    if (global_variable::my_rank == 0)
      std::cout << "[TRML] WARNING: slab empty! N_h=" << N_h << " N_c=" << N_c
                << " -- check slab_frac and box extents" << std::endl;
    return;
  }

  // Real N_h = h_sums(4), N_c = h_sums(5);
  // if (N_h < 0.5 || N_c < 0.5) return;  // slabs empty – shouldn't happen

  // [TRML] Compute per-cell averages, then apply the formula:
  //   v_TRML_y = [ <rho*vy>_hot - <rho*vy>_cold ] / [ <rho>_hot - <rho>_cold ]
  Real rhobar_h = h_sums(0) / N_h;
  Real rhobar_c = h_sums(2) / N_c;
  Real flux_h   = h_sums(1) / N_h;
  Real flux_c   = h_sums(3) / N_c;

  Real denom = rhobar_h - rhobar_c;
  if (std::abs(denom) < 1.0e-14) return;  // no density contrast

  Real v_trml = (flux_h - flux_c) / denom;

  // [TRML] Galilean boost: subtract v_trml from every cell's y-velocity.
  //
  // Exact update to conserved variables for a velocity shift delta_v = -v_trml:
  //   IM2_new = IM2_old - rho * v_trml
  //   IEN_new = IEN_old - v_trml * IM2_old + 0.5 * rho * v_trml^2
  //
  // The energy correction preserves internal/thermal energy exactly
  // (only kinetic energy changes due to the frame shift).
  // We do NOT multiply by bdt – this is a frame transformation, not a force.
  Real v_shift = v_trml;

  par_for("trml_boost", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real rho  = u0(m, IDN, k, j, i);
    Real im2  = u0(m, IM2, k, j, i);                    // y-momentum before shift
    u0(m, IM2, k, j, i) -= rho * v_shift;               // shift y-momentum
    u0(m, IEN, k, j, i) -= v_shift*im2 - 0.5*rho*v_shift*v_shift; // correct kinetic energy
  });
  Kokkos::fence();

  // [TRML] Periodic diagnostic (every 100 calls on rank 0)
  if (global_variable::my_rank == 0) {
    static int call_count = 0;
    if (call_count % 1000 == 0) {
      std::cout << "[TRML] call=" << call_count
                << "  rhobar_h=" << rhobar_h  << "  rhobar_c=" << rhobar_c
                << "  flux_h="   << flux_h    << "  flux_c="   << flux_c
                << "  v_TRML="   << v_trml    << std::endl;
    }
    ++call_count;

  }
}

// [XAGE] ================================================================================
//! \fn void TRMLAllSrcTerms
//! \brief Enrolled user source: frame correction (unchanged, optional), then the Eulerian
//!        X-ray age update. Calling xage::Source here (not inside TRMLSrcTerms) means the
//!        early "return"s in TRMLSrcTerms can never skip the age update.
void TRMLAllSrcTerms(Mesh *pm, const Real bdt) {
  if (trml_boost) TRMLSrcTerms(pm, bdt);
  xage::Source(pm, bdt);
}

//! \fn void XageFinal
//! \brief Called once at the end of the run: writes the last partial histogram record.
void XageFinal(ParameterInput *pin, Mesh *pm) {
  xage::Finalize(pm);
}
