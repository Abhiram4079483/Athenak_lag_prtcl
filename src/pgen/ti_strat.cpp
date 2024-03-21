//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ti_strat.cpp
//! \brief Problem generator for thermal instability in a stratified medium
//! - written by Rajsekhar Mohapatra 2022

#include <algorithm>
#include <cmath>
#include <sstream>
#include <fstream>
#include <string>
#include <random>
#include <iomanip>
#include <Kokkos_Random.hpp>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "eos/ideal_c2p_hyd.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "pgen.hpp"
#include "diffusion/conduction.hpp"
#include "srcterms/srcterms.hpp"
#include "srcterms/ismcooling.hpp"
#include "globals.hpp"
#include "units/units.hpp"
#include "utils/random.hpp"
#include "turb_init.hpp"


namespace {
struct pgen_ti_strat {
  int ndiag;
  Real T_cold;          // temperature cutoff for defining cold phase gas
  Real T_warm;          // temperature cutoff for defining hot phase gas
  Real T_hot;           // temperature cutoff for defining hot phase gas
  bool cool_subc;       // toggle cooling subcycling on/off
  Real cool_subfac;     // ratio between cooling time and dt used for time stepping
                        // - used in user time step function 
  bool use_temp_ceiling;       // toggle temperature ceiling on/off
  Real T_ceiling;       // maximum allowed temperature in the system
  bool use_dens_ceiling;       // toggle density ceiling for cooling on/off
  Real dens_ceiling;        // switch off cooling for when density exceeds this value
  Real H;               // scale height of density, pressure at t=0
  Real z_width;         // window function parameter
  Real z_lim;           // window function parameter
  Real rho0;            // value of density at z=0, t=0
  Real pres0;           // value of pressure at z=0, t=0
  Real hrate_euv;       // heating rate by extragalactic UV background
  Real grav_acc;        // Acceleration due to gravity
};
  pgen_ti_strat ptistrat;

void AddUserSrcs(Mesh *pm, const Real bdt);
void UserZBoundaryConditions(Mesh *pm);
void StratCoolTimeStep(Mesh *pm);
void Diagnostic(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddISMCooling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void ApplyTempCeiling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void UserHistOutput(HistoryData *pdata, Mesh *pm);
} // namespace

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//! \brief Problem Generator for nonlinear thermal instability

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_srcs_func = AddUserSrcs;
  user_hist_func = UserHistOutput;
  user_bcs_func = UserZBoundaryConditions;
  user_time_step_func = StratCoolTimeStep;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr && pmbp->pmhd == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
       << "Stratified thermal instability problem generator can only be run with Hydro and/or MHD, "
       << "but no <hydro> or <mhd> block in input file" << std::endl;
    exit(EXIT_FAILURE);
  }

  // capture variables for kernel
  auto &indcs = pmbp->pmesh->mb_indcs;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  int nmb1 = (pmbp->nmb_thispack-1);

  int nx1 = indcs.nx1;
  int nx2 = indcs.nx2;
  int nx3 = indcs.nx3;
  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;

  // Get temperature in Kelvin
  Real temp_cgs = pin->GetOrAddReal("problem","temp",3e6);
  Real temp_0 = temp_cgs/pmbp->punit->temperature_cgs();
  ptistrat.T_cold = pin->GetOrAddReal("problem","temp_cold",2.58)/pmbp->punit->temperature_cgs();
  ptistrat.T_warm = pin->GetOrAddReal("problem","temp_warm",71.0)/pmbp->punit->temperature_cgs();
  ptistrat.T_hot = pin->GetOrAddReal("problem","temp_hot",2.81e2)/pmbp->punit->temperature_cgs();

  ptistrat.use_temp_ceiling = pin->GetOrAddBoolean("problem","use_temp_ceiling", false);
  if (ptistrat.use_temp_ceiling) ptistrat.T_ceiling = pin->GetOrAddReal("problem","temp_ceiling", 1e9)/pmbp->punit->temperature_cgs();
  ptistrat.cool_subc = pin->GetOrAddBoolean("problem","cool_subc",false);
  ptistrat.cool_subfac = pin->GetOrAddReal("problem","cool_subfac", 1.0);
  ptistrat.use_dens_ceiling = pin->GetOrAddBoolean("problem","use_dens_ceiling_cool", false);
  if (ptistrat.use_dens_ceiling){
    Real n0_ceiling = pin->GetOrAddReal("problem","n0_ceiling_cool", 20.0);
    ptistrat.dens_ceiling = n0_ceiling*pmbp->punit->mu()*pmbp->punit->atomic_mass_unit_cgs/pmbp->punit->density_cgs();
  }
  else{
    ptistrat.dens_ceiling = FLT_MAX;
  }
  ptistrat.ndiag = pin->GetOrAddInteger("problem","ndiag",-1);

  Real number_density = pin->GetOrAddReal("problem", "n0", 0.1);
  Real rho_0 = number_density*pmbp->punit->mu()*
               pmbp->punit->atomic_mass_unit_cgs/pmbp->punit->density_cgs();
  ptistrat.rho0 = rho_0;
  Real hc_ratio = pin->GetOrAddReal("problem","hc_ratio", 1.02);
  // default value is from Miao Li's fiducial run
  // Now convert into code units
  ptistrat.H = pin->GetOrAddReal("problem","H",1.0); // scale height of density and pressure

  ptistrat.z_width = pin->GetOrAddReal("problem","z_width",0.15); // z_width of window function
  ptistrat.z_lim = pin->GetOrAddReal("problem","z_lim",0.5); // z_lim beyond which window function is applied
  ptistrat.grav_acc = pin->GetOrAddReal("hydro","const_accel_val", -1.0); // scale height of density and pressure
  // scan the seeds from the .athinput file
  int64_t seed_perturb = pin->GetOrAddInteger("problem","seed_perturb",-1);
  Real sigma_perturb = pin->GetOrAddReal("problem","sigma_perturb",0.0);

  Real pres_0 = number_density*pmbp->punit->k_boltzmann_cgs*temp_cgs/pmbp->punit->pressure_cgs();
  ptistrat.pres0 = pres_0;


  // Initialize Hydro variables -------------------------------
  if (pmbp->phydro != nullptr) {
    auto &u0 = pmbp->phydro->u0;
    auto &w0 = pmbp->phydro->w0;
    EOS_Data &eos = pmbp->phydro->peos->eos_data;
    Real gm1 = eos.gamma - 1.0;
    int &nhydro = pmbp->phydro->nhydro;
    int &nscalars = pmbp->phydro->nscalars;

    // Print info
    if (global_variable::my_rank == 0) {
      std::cout << "============== Check Initialization ===============" << std::endl;
      std::cout << "  rho_0  (code) = " << rho_0  << std::endl;
      std::cout << "  pres_0 (code) = " << pres_0 << std::endl;
      std::cout << "  mu = " << pmbp->punit->mu() << std::endl;
      std::cout << "  temperature (c.g.s) = " << temp_cgs << std::endl;
      std::cout << "  temperature (code) = " << temp_0 << std::endl;
      std::cout << "  temperature floor (c.g.s) = " << eos.tfloor*pmbp->punit->temperature_cgs() << std::endl;
      std::cout << "  cooling function (c.g.s) = " << ISMCoolFn(temp_cgs) << std::endl;
    }
    // End print info


    // Calculate net cooling rate and then the heating;
    // TODO(@rajsekhar96): 
    // store the heating rate in the restart file - so that we can calculate 

    // Now we calculate the total initial cooling rate and set the heating rate accordingly
    ptistrat.hrate_euv = pin->GetReal("problem","hrate");
    Real heating_rate = ptistrat.hrate_euv;
    Real temp_unit = pmbp->punit->temperature_cgs();
    Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                  /pmbp->punit->atomic_mass_unit_cgs;
    Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                        /n_unit/n_unit;
    Real heating_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()/n_unit;

    auto &size = pmbp->pmb->mb_size;

    Real totcoolrate = 0.0;
    Real totheatrate = 0.0;
    Real H = ptistrat.H;
    Real z_lim = ptistrat.z_lim;
    if (global_variable::my_rank == 0) std::cout << "Now calculating total initial cooling rate" << std::endl;

    // Now calculate total cooling rate using a global sum
    Kokkos::parallel_reduce("PgenTotCoolRate", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &totcoolrate_, Real &totheatrate_) {
      // compute n,k,j,i indices of thread
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;

      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      int nx3 = indcs.nx3;
      Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
      Real rho_z = rho_0 * exp (-x3v/H);

      //use temperature in cgs unit
      Real lambda_cooling = ISMCoolFn(temp_cgs)/cooling_unit;
      Real gamma_heating = heating_rate/heating_unit;
      Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
      if(fabs(x3v) < z_lim){
        // We only compensate for cooling inside +-z_lim
        // Note that this implementation is only valid for an initial isothermal atmosphere, 
        // For non-isothermal initial conditions, we would have to update temp_cgs for each z-slice
        totcoolrate_ += dvol * rho_z * rho_z * lambda_cooling;
        totheatrate_ += dvol * rho_z * gamma_heating;
      }
    }, Kokkos::Sum<Real>(totcoolrate), Kokkos::Sum<Real>(totheatrate));
 
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &totcoolrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &totheatrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif 
    ptistrat.hrate_euv = fabs(hc_ratio * heating_rate * totcoolrate / totheatrate);
    if (global_variable::my_rank == 0) std::cout << "cooling rate = " << totcoolrate << ", heating rate = " << totheatrate * hc_ratio << std::endl;
    if (restart) return;

    // Set initial conditions
    par_for("pgen_ti_strat", DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {

      // Real &x2min = size.d_view(m).x2min;
      // Real &x2max = size.d_view(m).x2max;
      // Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
      // u0(m,IDN,k,j,i) = rho_0*(x2v+0.6);
      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      int nx3 = indcs.nx3;
      Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
      // Seed some density perturbations
      u0(m,IDN,k,j,i) = rho_0 * exp (-x3v/H) * (1.0 +  sigma_perturb * RanGaussian((int64_t*)(&seed_perturb)));
      u0(m,IM1,k,j,i) = 0.0;
      u0(m,IM2,k,j,i) = 0.0;
      u0(m,IM3,k,j,i) = 0.0;
      if (eos.is_ideal) {
        u0(m,IEN,k,j,i) = pres_0/gm1 * exp (-x3v/H);
      }
      // add passive scalars
      for (int n=nhydro; n<(nhydro+nscalars); ++n) {
        u0(m,n,k,j,i) = 0.0;
      }
    });

    // TurbulenceInit *pturb;
    // pturb = new TurbulenceInit("turb",pmbp, pin);
    // pturb->InitializeModes(1);
    // pturb->AddForcing(1);
    // delete pturb;
  }

  return;
}
namespace {

void StratCoolTimeStep(Mesh *pm){
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  auto pmy_pack = pm->pmb_pack;
  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  Real dtnew_loc = static_cast<Real>(std::numeric_limits<float>::max());
  auto &size = pmy_pack->pmb->mb_size;

  auto &w0 = pmy_pack->phydro->w0;
  const EOS_Data &eos_data = pm->pmb_pack->phydro->peos->eos_data;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real heating_rate = ptistrat.hrate_euv;
  Real temp_unit = pmy_pack->punit->temperature_cgs();
  Real n_unit = pmy_pack->punit->density_cgs()/pmy_pack->punit->mu()
                /pmy_pack->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                      /n_unit/n_unit;
  Real heating_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                      /n_unit;

  Real lxmin3 = pm->mesh_size.x3min;
  Real lxmax3 = pm->mesh_size.x3max;
  Real z_width = ptistrat.z_width; // parameter for window function to be applied
  Real z_lim = ptistrat.z_lim; // parameter for window function to be applied
  Real cool_subfactor = ptistrat.cool_subfac; // ratio between cooling time and dt used for time stepping

  // find smallest (e/cooling_rate) in each cell
  Kokkos::parallel_reduce("srcterms_cooling_newdt",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &min_dt) {
    // compute m,k,j,i indices of thread and call function
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    int nx3 = indcs.nx3;
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);


    // temperature in cgs unit
    Real temp = 1.0;
    Real eint = 1.0;
    if (use_e) {
      temp = temp_unit*w0(m,IEN,k,j,i)/w0(m,IDN,k,j,i)*gm1;
      eint = w0(m,IEN,k,j,i);
    } else {
      temp = temp_unit*w0(m,ITM,k,j,i);
      eint = w0(m,ITM,k,j,i)*w0(m,IDN,k,j,i)/gm1;
    }

    Real lambda_cooling = ISMCoolFn(temp)/cooling_unit;
    Real gamma_heating = heating_rate/heating_unit;

    // Apply a window function on the heating and cooling when outside the central cube
    Real window_z = 1.0;
    if(fabs(x3v) > z_lim){
      Real abs_z = (fabs(x3v)/z_lim -1.0)/(z_width/(lxmax3-lxmin3));
      window_z = exp(-abs_z * abs_z);
    }

    // add a tiny number
    // Add the weighting function here - maybe have a boolean flag to switch it on
    Real cooling_heating = FLT_MIN + window_z * fabs(w0(m,IDN,k,j,i) *
                            (w0(m,IDN,k,j,i) * lambda_cooling - gamma_heating));

    min_dt = fmin((eint/cooling_heating), min_dt);
  }, Kokkos::Min<Real>(dtnew_loc));
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &dtnew_loc, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
#endif 
  // if (global_variable::my_rank == 0) std::cout << "dtnew user " << dtnew_loc << std::endl;
  pm->pgen->dtnew = cool_subfactor * dtnew_loc;


  return;
}

//----------------------------------------------------------------------------------------
//! \fn void AddUserSrcs()
//! \brief Add User Source Terms
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddUserSrcs(Mesh *pm, const Real bdt) {

  DvceArray5D<Real> &u0 = pm->pmb_pack->phydro->u0;
  const DvceArray5D<Real> &w0 = pm->pmb_pack->phydro->w0;
  const EOS_Data &eos_data = pm->pmb_pack->phydro->peos->eos_data;
  if (ptistrat.ndiag>0 && pm->ncycle % ptistrat.ndiag == 0) {
    // std::cout << "Now adding user diagnostics" << std::endl;
    Diagnostic(pm,bdt,u0,w0,eos_data);
  }
  if (ptistrat.cool_subc) {
    //std::cout << "AddISMCooling" << std::endl;
    // The cooling function also includes the density dependent heating
    AddISMCooling(pm,bdt,u0,w0,eos_data); 
  }
  if (ptistrat.use_temp_ceiling) ApplyTempCeiling(pm,bdt,u0,w0,eos_data);
  // std::cout << "User srcs added" << std::endl;
  return;
}

//----------------------------------------------------------------------------------------
//! \fn UserZBoundaryConditions
//  \brief Sets boundary condition on surfaces of computational domain
// For this problem we shall set density and pressure to be constant along z boundaries
// For velocities and magnetic fields, we shall use diode boundary conditions
void UserZBoundaryConditions(Mesh *pm) {
  auto &indcs = pm->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  // int &is = indcs.is;  int &ie  = indcs.ie;
  // int &js = indcs.js;  int &je  = indcs.je;

  auto &mb_bcs = pm->pmb_pack->pmb->mb_bcs;
  auto &size = pm->pmb_pack->pmb->mb_size;

  bool use_dens_ceiling = ptistrat.use_dens_ceiling;
  Real dens_ceiling = ptistrat.dens_ceiling;

  // Select either Hydro or MHD
  DvceArray5D<Real> u0_, w0_;
  if (pm->pmb_pack->phydro != nullptr) {
    u0_ = pm->pmb_pack->phydro->u0;
    w0_ = pm->pmb_pack->phydro->w0;
  } else if (pm->pmb_pack->pmhd != nullptr) {
    u0_ = pm->pmb_pack->pmhd->u0;
    w0_ = pm->pmb_pack->pmhd->w0;
  }
  int nmb = pm->pmb_pack->nmb_thispack;
  int nvar = u0_.extent_int(1);


  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  int &ke  = indcs.ke;
  const int nmji = nmb*nx2*nx1;
  const int nji  = nx2*nx1;

  Real min_dens = std::numeric_limits<Real>::max();
  Real max_temp = std::numeric_limits<Real>::min();

  // x3-Boundary
  // ConsToPrim over all x3 ghost zones *and* at the innermost/outermost x3-active zones
  // of Meshblocks, even if Meshblock face is not at the edge of computational domain
  if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ks-ng,ks);
    pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ke,ke+ng);
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    auto &bcc = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),0,(n2-1),ks-ng,ks);
    pm->pmb_pack->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),0,(n2-1),ke,ke+ng);
  }
  else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
        << "Should be either hydro or MHD setup" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // Get rho0, P0 and H0
  // This needs to be changed for a MHD setup
  EOS_Data &eos = pm->pmb_pack->phydro->peos->eos_data; 
  auto gm1 = eos.gamma - 1.0;
  Real use_e = eos.use_e;
  auto H=ptistrat.H;
  auto rho_0=ptistrat.rho0;
  auto pres_0=ptistrat.pres0;
  Real g = ptistrat.grav_acc;

  // Floor values
  Real dfloor = eos.dfloor;
  Real tfloor = eos.tfloor;
  Real efloor = eos.pfloor/gm1;
  int ncycle = pm->ncycle;
  // Set x3-BCs on w0 if Meshblock face is at the edge of computational domain
  // If density of all cells near the boundary is at density ceiling, then we set vz 
  // at bottom boundary to diode. If not, we use zero v_z at bottom boundary.

  // find smallest (e/cooling_rate) in each cell

//   Kokkos::parallel_reduce("Checking density ceiling",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmji),
//   KOKKOS_LAMBDA(const int &idx, Real &min_d, Real &max_T) {
//     // compute m,k,j,i indices of thread and call function
//     int m = (idx)/nji;
//     int j = (idx - m*nji)/nx1;
//     int i = (idx - m*nji - j*nx1) + is;
//     j += js;

//     // if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
//     Real dens=1.0;
//     dens = w0_(m,IDN,ks,j,i);
//     min_d = fmin(dens, min_d);
//     // printf("Min Density = %.6f\n", min_d);
//     // }
//     // temperature in cgs unit
//     Real temp = 1.0;
//     Real eint = 1.0;
//     if (use_e) {
//       temp = w0_(m,IEN,ks,j,i)/w0_(m,IDN,ks,j,i)*gm1;
//     } else {
//       temp = w0_(m,ITM,ks,j,i);
//     }
//     max_T = fmax(temp, max_T);

//   }, Kokkos::Min<Real>(min_dens), Kokkos::Max<Real>(max_temp));
     
// #if MPI_PARALLEL_ENABLED
//   MPI_Allreduce(MPI_IN_PLACE, &min_dens, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
//   MPI_Allreduce(MPI_IN_PLACE, &max_temp, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
// #endif

  // std::cout << std::setprecision(16) << " min_d=" << min_dens << std::endl;


  par_for("noinflow_hydro_x3", DevExeSpace(),0,(nmb-1),0,(nvar-1),0,(n2-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int n, int j, int i) {
    if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
      for (int k=0; k<ng; ++k) {
        Real &x3min = size.d_view(m).x3min;
        Real &x3max = size.d_view(m).x3max;
        int nx3 = indcs.nx3;
        Real x3v = CellCenterX(-k-1, nx3, x3min, x3max);
        
        // For copying temperature across HSE BC (P/rho stays constant in the ghost cells)

        Real dz = size.d_view(m).dx3;
        // Real g = -(pres_0/rho_0/H);
        Real PRES0 = w0_(m,IEN,ks-k,j,i) * gm1;
        Real RHO0  = w0_(m,IDN,ks-k,j,i);
        Real RHOp1 = w0_(m,IDN,ks-k+1,j,i);
        Real PRESp1= w0_(m,IEN,ks-k+1,j,i) * gm1;
        Real h = (- dz) * g * RHO0 / PRES0; // Negative sign since we are traversing along negative z direction
        // However, since g is negative, the overall sign is positive.
        Real P_boundary   = pres_0 * exp(-x3v/H);
        Real Rho_boundary = rho_0  * exp(-x3v/H);
        if (ncycle > 1)
        {
          P_boundary   = PRES0 * exp (h/H);
          Rho_boundary = RHO0  * exp (h/H);
        }
        // Real h = (- dz) * g * RHO0 / PRES0; // Negative sign since we are traversing along negative z direction
        // However, since g is negative, the overall sign is positive.

        // Real P_boundary   = PRES0 * (1.0 + 2.0 * h / 3.0 - (RHOp1/RHO0) * h / 12.0) / ( 1.0 - 5.0 * h / 12.0);
        // Real Rho_boundary =  RHO0 * (1.0 + 2.0 * h / 3.0 - (RHOp1/RHO0) * h / 12.0) / ( 1.0 - 5.0 * h / 12.0);

        Real pres_ratio = P_boundary   / (pres_0 * exp (-x3v/H));
        Real dens_ratio = Rho_boundary / (rho_0  * exp (-x3v/H));

        // if(ncycle == 2 && k == 0) printf("Ratio of calculated/analytic pressures %.6f\n", pres_ratio);
        // if(ncycle == 2 && k == 0) printf("Ratio of calculated/analytic densities %.6f\n", dens_ratio);

        // printf("-k-1= %d, x3v=%f\n", -k-1, x3v);
        if (n==(IVZ)) {
          Real temp = 1.0;
          Real dens = w0_(m,IDN,ks,j,i);
          if (use_e) {
            temp = w0_(m,IEN,ks,j,i)/dens*gm1;
          } else {
            temp = w0_(m,ITM,ks,j,i);
          }

          if ((dens >= 0.9999 * dens_ceiling || temp <= 1.0001 * tfloor) && ncycle > 1) {
          // if ((min_dens >= 0.9999 * dens_ceiling || max_temp <= 1.0001 * tfloor) && ncycle > 1) {
            w0_(m,n,ks-k-1,j,i) = fmin(0.0,w0_(m,n,ks,j,i)); 
            // printf("Density ceiling diode activated, min_dens = %.6f, dens_ceiling=%.6f\n", dens, dens_ceiling);
            // printf("Temperature floor diode activated, max_temp = %.6f, temp_floor=%.6f\n", temp, tfloor);
          }
          else w0_(m,n,ks-k-1,j,i) = 0.0;
        } 
        else if (n == (IDN)){
          // Constant density throughout the simulation
          // w0_(m,n,ks-k-1,j,i) = rho_0 * exp (-x3v/H);
          // This one maintains HSE equilibrium and copies the temperature to the boundary cell
          w0_(m,n,ks-k-1,j,i) = fmax(Rho_boundary, dfloor);
          // if (w0_(m,n,ks-k-1,j,i) == dfloor) printf("Warning, density floor implemented at inner x3.\n");
        }
        else if (n == (IEN)){
          // This one maintains constant pressure throughout the simulation
          //w0_(m,n,ks-k-1,j,i) = pres_0 * exp (-x3v/H) /gm1 ;
          // This one maintains HSE equilibrium and copies the temperature to the boundary cell
          w0_(m,n,ks-k-1,j,i) = fmax(P_boundary / gm1, efloor);
          // if (w0_(m,n,ks-k-1,j,i) == efloor) printf("Warning, pressure floor implemented at inner x3.\n");
        }
        else {
          w0_(m,n,ks-k-1,j,i) = w0_(m,n,ks,j,i);
        }
      }
    }
    if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
      for (int k=0; k<ng; ++k) {
        Real &x3min = size.d_view(m).x3min;
        Real &x3max = size.d_view(m).x3max;
        int nx3 = indcs.nx3;
        Real x3v = CellCenterX(ke-ks+k+1, nx3, x3min, x3max);
        // printf("ke-ks+k+1= %d, x3v=%f\n", ke-ks+k+1, x3v);

        // For copying temperature across HSE BC (P/rho stays constant in the ghost cells)

        Real dz = size.d_view(m).dx3;
        // Real g = -(pres_0/rho_0/H);
        Real PRES0 = w0_(m,IEN,ke+k,j,i) * gm1;
        Real RHO0  = w0_(m,IDN,ke+k,j,i);
        Real RHOm1 = w0_(m,IDN,ke+k-1,j,i);
        Real PRESm1= w0_(m,IEN,ke+k-1,j,i) * gm1;
        Real h = dz * g * RHO0 / PRES0; // Positive sign since we are traversing along positive z direction
        Real P_boundary   = pres_0 * exp (-x3v/H);
        Real Rho_boundary = rho_0  * exp (-x3v/H);
        if(ncycle>1)
        {
          P_boundary   = PRES0 * exp (h/H);
          Rho_boundary = RHO0  * exp (h/H);
        }
        // However, since g is negative, the overall sign is positive.
        // Real h = dz * g * RHO0 / PRES0;
        // Since g is negative, the overall sign of h is negative.
        // we are solving eq (42) in Zingale etal 2002 for densp1 = rho_{+1}
        // P_{+1} - P_{0}  =  g*delta/12 * (5 rho_{+1} + 8 rho_{0} - rho_{-1})
        // were P_{+1} = P(rho_{+1}, T)
        // Real P_boundary   = PRES0 * (1.0 + 2.0 * h / 3.0 - (RHOm1/RHO0) * h / 12.0) / ( 1.0 - 5.0 * h / 12.0);
        // Real Rho_boundary =  RHO0 * (1.0 + 2.0 * h / 3.0 - (RHOm1/RHO0) * h / 12.0) / ( 1.0 - 5.0 * h / 12.0);
        // Use constant density and pressure at upper z boundary

        Real pres_ratio = P_boundary   / (pres_0 * exp (-x3v/H));
        Real dens_ratio = Rho_boundary / (rho_0  * exp (-x3v/H));

        // if(ncycle == 1 && k == 0) printf("Ratio of calculated/analytic pressures %.6f\n", pres_ratio);
        // if(ncycle == 1 && k == 0) printf("Ratio of calculated/analytic densities %.6f\n", dens_ratio);

        if (n==(IVZ)) {
          w0_(m,n,ke+k+1,j,i) = fmax(0.0,w0_(m,n,ke,j,i));
          // w0_(m,n,ke+k+1,j,i) = 0.0;
        }
        else if (n == (IDN)){
          // w0_(m,n,ke+k+1,j,i) = rho_0 * exp (-x3v/H);
          w0_(m,n,ke+k+1,j,i) = fmax(Rho_boundary, dfloor);
          // if (w0_(m,n,ke+k+1,j,i) == dfloor) printf("Warning, density floor implemented at outer x3.\n");
        }
        else if (n == (IEN)){
          // w0_(m,n,ke+k+1,j,i) = pres_0 * exp (-x3v/H) /gm1 ;
          w0_(m,n,ke+k+1,j,i) = fmax(P_boundary / gm1, efloor);
          // if (w0_(m,n,ke+k+1,j,i) == efloor) printf("Warning, pressure floor implemented at outer x3.\n");
        }
        else {
          w0_(m,n,ke+k+1,j,i) = w0_(m,n,ke,j,i);
        }
      }
    }
  });

  // Set x3-BCs on b0 and bcc0 if Meshblock face is at the edge of computational domain
  if (pm->pmb_pack->pmhd != nullptr) {
    auto &b0 = pm->pmb_pack->pmhd->b0;
    auto &bcc_ = pm->pmb_pack->pmhd->bcc0;
    par_for("noinflow_field_x3", DevExeSpace(),0,(nmb-1),0,(n2-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int j, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          b0.x1f(m,ks-k-1,j,i) = b0.x1f(m,ks,j,i);
          if (i == n1-1) {b0.x1f(m,ks-k-1,j,i+1) = b0.x1f(m,ks,j,i+1);}
          b0.x2f(m,ks-k-1,j,i) = b0.x2f(m,ks,j,i);
          if (j == n2-1) {b0.x2f(m,ks-k-1,j+1,i) = b0.x2f(m,ks,j+1,i);}
          b0.x3f(m,ks-k-1,j,i) = b0.x3f(m,ks,j,i);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          b0.x1f(m,ke+k+1,j,i) = b0.x1f(m,ke,j,i);
          if (i == n1-1) {b0.x1f(m,ke+k+1,j,i+1) = b0.x1f(m,ke,j,i+1);}
          b0.x2f(m,ke+k+1,j,i) = b0.x2f(m,ke,j,i);
          if (j == n2-1) {b0.x2f(m,ke+k+1,j+1,i) = b0.x2f(m,ke,j+1,i);}
          b0.x3f(m,ke+k+2,j,i) = b0.x3f(m,ke+1,j,i);
        }
      }
    });
    par_for("noinflow_field_x3", DevExeSpace(),0,(nmb-1),0,(n2-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int j, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          bcc_(m,IBX,ks-k-1,j,i) = 0.5*(b0.x1f(m,ks-k-1,j,i) + b0.x1f(m,ks-k-1,j  ,i+1));
          bcc_(m,IBY,ks-k-1,j,i) = 0.5*(b0.x2f(m,ks-k-1,j,i) + b0.x2f(m,ks-k-1,j+1,i  ));
          bcc_(m,IBZ,ks-k-1,j,i) = 0.5*(b0.x3f(m,ks-k-1,j,i) + b0.x3f(m,ks-k  ,j  ,i  ));
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          bcc_(m,IBX,ke+k+1,j,i) = 0.5*(b0.x1f(m,ke+k+1,j,i) + b0.x1f(m,ke+k+1,j  ,i+1));
          bcc_(m,IBY,ke+k+1,j,i) = 0.5*(b0.x2f(m,ke+k+1,j,i) + b0.x2f(m,ke+k+1,j+1,i  ));
          bcc_(m,IBZ,ke+k+1,j,i) = 0.5*(b0.x3f(m,ke+k+1,j,i) + b0.x3f(m,ke+k+2,j  ,i  ));
        }
      }
    });
  }
  // PrimToCons on x3 ghost zones
  if (pm->pmb_pack->phydro != nullptr) {
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ks-ng,ks-1);
    pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ke+1,ke+ng);
  } else if (pm->pmb_pack->pmhd != nullptr) {
    auto &bcc0_ = pm->pmb_pack->pmhd->bcc0;
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),0,(n2-1),ks-ng,ks-1);
    pm->pmb_pack->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),0,(n2-1),ke+1,ke+ng);
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::AddISMCooling()
//! \brief Add explict ISM cooling and heating source terms in the energy equations.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddISMCooling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  auto pmy_pack = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  auto &size = pm->pmb_pack->pmb->mb_size;
  Real beta = bdt/pm->dt;
  Real cfl_no = pm->cfl_no;
  auto &eos = eos_data;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real heating_rate = ptistrat.hrate_euv;
  Real temp_unit = pmy_pack->punit->temperature_cgs();
  Real n_unit = pmy_pack->punit->density_cgs()/pmy_pack->punit->mu()
                /pmy_pack->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                      /n_unit/n_unit;
  Real heating_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()/n_unit;


  Real lxmin3 = pm->mesh_size.x3min;
  Real lxmax3 = pm->mesh_size.x3max;
  Real z_width = ptistrat.z_width; // parameter for window function to be applied
  Real z_lim = ptistrat.z_lim; // parameter for window function to be applied

  int nsubcycle=0, nsubcycle_count=0;
  Kokkos::parallel_reduce("cooling", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, int &sum0, int &sum1) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real dens=1.0, temp = 1.0, eint = 1.0;
    dens = w0(m,IDN,k,j,i);
    if (use_e) {
      temp = w0(m,IEN,k,j,i)/dens*gm1;
      eint = w0(m,IEN,k,j,i);
    } else {
      temp = w0(m,ITM,k,j,i);
      eint = w0(m,ITM,k,j,i)*dens/gm1;
    }

    Real gamma_heating = heating_rate/heating_unit;
    bool sub_cycling = true;
    bool sub_cycling_used = false;
    Real bdt_now = 0.0;
    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    int nx3 = indcs.nx3;
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
    
    // Apply a window function on the heating and cooling when outside the central cube
    Real window_z = 1.0;
    if(fabs(x3v) > z_lim){
      Real abs_z = (fabs(x3v)/z_lim -1.0)/(z_width/(lxmax3-lxmin3));
      window_z = exp(-abs_z * abs_z);
    }
    while (sub_cycling) {
      Real lambda_cooling = ISMCoolFn(temp*temp_unit)/cooling_unit;
      Real cooling_heating =  window_z * dens * (dens * lambda_cooling - gamma_heating);
      Real dt_cool = (eint/(FLT_MIN + fabs(cooling_heating)));
      Real bdt_cool = beta*cfl_no*dt_cool;
      if (bdt_now+bdt_cool<bdt) {
        // printf("Cooling time step = %.16f\n",bdt_cool);
        u0(m,IEN,k,j,i) -= bdt_cool * cooling_heating;

        // compute new temperature and internal energy
        
        // load single state conserved variables
        HydCons1D u;
        u.d  = u0(m,IDN,k,j,i);
        u.mx = u0(m,IM1,k,j,i);
        u.my = u0(m,IM2,k,j,i);
        u.mz = u0(m,IM3,k,j,i);
        u.e  = u0(m,IEN,k,j,i);

        // call c2p function
        // (inline function in ideal_c2p_hyd.hpp file)
        HydPrim1D w;
        bool dfloor_used=false, efloor_used=false, tfloor_used=false;
        SingleC2P_IdealHyd(u, eos, w, dfloor_used, efloor_used, tfloor_used);
        dens = w.d;
        temp = gm1*w.e/w.d;
        eint = w.e;
        sub_cycling_used = true;
        sum1++;
      } else {
        u0(m,IEN,k,j,i) -= (bdt-bdt_now) * cooling_heating;
        sub_cycling = false;
      }
      bdt_now += bdt_cool;
    }
    if (sub_cycling_used) {
      sum0++;
    }
  }, Kokkos::Sum<int>(nsubcycle), Kokkos::Sum<int>(nsubcycle_count));
#if MPI_PARALLEL_ENABLED
  int* pnsubcycle = &(nsubcycle);
  int* pnsubcycle_count = &(nsubcycle_count);
  MPI_Allreduce(MPI_IN_PLACE, pnsubcycle, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, pnsubcycle_count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank == 0) {
    if (ptistrat.ndiag>0 && pm->ncycle % ptistrat.ndiag == 0) {
      if (nsubcycle>0 || nsubcycle_count >0) {
        std::cout << " nsubcycle_cell=" << nsubcycle << std::endl
                  << " nsubcycle_count=" << nsubcycle_count << std::endl;
      }
      std::cout << " Subcycling cooling implementation is active." << std::endl;
    }
  }
  return;
}


//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::ApplyTempCeiling()
//! \brief Set a temperature ceiling as specified in the input file.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void ApplyTempCeiling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  auto pmy_pack = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  Real beta = bdt/pm->dt;
  auto &eos = eos_data;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real temp_unit = pmy_pack->punit->temperature_cgs();
  int nceiling_count=0;
  Real T_ceiling_ = ptistrat.T_ceiling;
  Kokkos::parallel_reduce("Temp_ceiling", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, int &sum) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real dens=1.0, temp = 1.0, eint = 1.0; 
    Real eint_ceiling = 1.0; Real deint = 0.0;
    Real dTemp = 0.0; 
    dens = w0(m,IDN,k,j,i);
    if (use_e) {
      temp = w0(m,IEN,k,j,i)/dens*gm1;
      eint = w0(m,IEN,k,j,i);
      if(temp>T_ceiling_) {
        eint_ceiling = T_ceiling_ * dens/gm1;
        deint = eint_ceiling - eint;
        sum ++; 
        // Now update internal energy
        u0(m,IEN,k,j,i) = u0(m,IEN,k,j,i) + beta * deint;
      }
    } else {
      temp = w0(m,ITM,k,j,i);
      eint = w0(m,ITM,k,j,i)*dens/gm1;
      if(temp>T_ceiling_) {
        dTemp = T_ceiling_ - temp;
        deint = dTemp*dens/gm1;
        sum ++; 
        // Now update internal energy
        u0(m,IEN,k,j,i) = u0(m,IEN,k,j,i) + beta * deint;
      }
    } 
  }, Kokkos::Sum<int>(nceiling_count));
  // Can print a statement here if temperature ceiling is applied
  #if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &nceiling_count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank == 0) {
    if (ptistrat.ndiag>0 && pm->ncycle % ptistrat.ndiag == 0) {
      if (nceiling_count >0) {
        std::cout << " Temperature ceiling implementation is active." << std::endl;
        std::cout << " nceiling_count=" << nceiling_count << std::endl;
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::ISMCoolingNewTimeStep()
//! \brief Compute new time step for ISM cooling.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void Diagnostic(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pmbp->pmesh->mb_indcs;
  int is = indcs.is; int nx1 = indcs.nx1;
  int js = indcs.js; int nx2 = indcs.nx2;
  int ks = indcs.ks; int nx3 = indcs.nx3;
  auto &size = pmbp->pmb->mb_size;
  const int nmkji = (pm->pmb_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;

  // For calculating cooling rate

  Real temp_unit = pmbp->punit->temperature_cgs();
  Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                /pmbp->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit/n_unit;
  Real heating_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()/n_unit;
  Real heating_rate = ptistrat.hrate_euv;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;

  Real H = ptistrat.H;
  Real z_lim = ptistrat.z_lim;
  Real z_width = ptistrat.z_width; // parameter for window function to be applied

  Real dtnew = std::numeric_limits<Real>::max();

  Real min_dens = std::numeric_limits<Real>::max();
  Real min_vtot = std::numeric_limits<Real>::max();
  Real min_temp = std::numeric_limits<Real>::max();
  Real min_eint = std::numeric_limits<Real>::max();
  Real max_dens = std::numeric_limits<Real>::min();
  Real max_vtot = std::numeric_limits<Real>::min();
  Real max_temp = std::numeric_limits<Real>::min();
  Real max_eint = std::numeric_limits<Real>::min();
  Real tot_mass = 0.;
  Real tot_eint = 0.;
  Real totcoolrate = 0.0;
  Real totheatrate = 0.0;

  // find smallest (e/cooling_rate) in each cell
  Kokkos::parallel_reduce("diagnostic", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &min_dt, Real &min_d, Real &min_v, Real &min_t,
  Real &min_e, Real &max_d, Real &max_v, Real &max_t, Real &max_e, Real &tot_m, 
  Real &tot_e, Real &totcoolrate_, Real &totheatrate_) {
    // compute m,k,j,i indices of thread and call function
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    int nx3 = indcs.nx3;
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);

    if(fabs(x3v) < z_lim){
      Real dx = fmin(fmin(size.d_view(m).dx1,size.d_view(m).dx2),size.d_view(m).dx3);
      Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

      // temperature in cgs unit
      Real dens=1.0, temp = 1.0, eint = 1.0;
      dens = w0(m,IDN,k,j,i);
      if (use_e) {
        temp = w0(m,IEN,k,j,i)/dens*gm1;
        eint = w0(m,IEN,k,j,i);
      } else {
        temp = w0(m,ITM,k,j,i);
        eint = w0(m,ITM,k,j,i)*dens/gm1;
      }

      Real vtot = sqrt(SQR(w0(m,IVX,k,j,i))+SQR(w0(m,IVY,k,j,i))+SQR(w0(m,IVZ,k,j,i)));
      min_dt = fmin(dx/sqrt(gamma*temp), min_dt);
      min_d = fmin(dens, min_d);
      min_v = fmin(vtot,min_v);
      min_t = fmin(temp, min_t);
      min_e = fmin(eint, min_e);
      max_d = fmax(dens, max_d);
      max_v = fmax(vtot,max_v);
      max_t = fmax(temp, max_t);
      max_e = fmax(eint, max_e);
      tot_m += dens*vol;
      tot_e += w0(m,IEN,k,j,i)*vol;

      //use temperature in cgs unit
      Real lambda_cooling = ISMCoolFn(temp*temp_unit)/cooling_unit;
      totcoolrate_ += vol * dens * dens * lambda_cooling;
      Real gamma_heating = heating_rate/heating_unit;
      totheatrate_ += vol * dens * gamma_heating;
    }
  }, Kokkos::Min<Real>(dtnew),
     Kokkos::Min<Real>(min_dens),
     Kokkos::Min<Real>(min_vtot),
     Kokkos::Min<Real>(min_temp),
     Kokkos::Min<Real>(min_eint),
     Kokkos::Max<Real>(max_dens),
     Kokkos::Max<Real>(max_vtot),
     Kokkos::Max<Real>(max_temp),
     Kokkos::Max<Real>(max_eint),
     Kokkos::Sum<Real>(tot_mass), 
     Kokkos::Sum<Real>(tot_eint),
     Kokkos::Sum<Real>(totcoolrate),
     Kokkos::Sum<Real>(totheatrate));
  Real dt_hyd  = pmbp->phydro->dtnew;
  Real dt_cond = pmbp->phydro->pcond->dtnew;
  Real dt_src  = pmbp->phydro->psrc->dtnew;
  Real dt_user  = pmbp->pmesh->pgen->dtnew;
#if MPI_PARALLEL_ENABLED
  Real m_min[9] = {dtnew,min_dens,min_vtot,min_temp,min_eint,dt_hyd,dt_cond,dt_src,dt_user};
  Real m_max[4] = {max_dens,max_vtot,max_temp,max_eint};
  Real gm_min[8];
  Real gm_max[4];
  //MPI_Allreduce(MPI_IN_PLACE, &dtnew, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(m_min, gm_min, 9, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(m_max, gm_max, 4, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &tot_mass, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &tot_eint, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &totcoolrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &totheatrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  dtnew = gm_min[0];
  min_dens = gm_min[1];
  min_vtot = gm_min[2];
  min_temp = gm_min[3];
  min_eint = gm_min[4];
  dt_hyd   = gm_min[5];
  dt_cond  = gm_min[6];
  dt_src   = gm_min[7];
  dt_user  = gm_min[8];
  max_dens = gm_max[0];
  max_vtot = gm_max[1];
  max_temp = gm_max[2];
  max_eint = gm_max[3];
#endif
  if (global_variable::my_rank == 0) {
    std::cout << std::setprecision(16)  
              << " min_d=" << min_dens*pmbp->punit->density_cgs()     << " max_d=" << max_dens*pmbp->punit->density_cgs()     << std::endl
              << " min_v=" << min_vtot*pmbp->punit->velocity_cgs()    << " max_v=" << max_vtot*pmbp->punit->velocity_cgs()    << std::endl
              << " min_T=" << min_temp*pmbp->punit->temperature_cgs() << " max_T=" << max_temp*pmbp->punit->temperature_cgs() << std::endl
              << " min_e=" << min_eint << " max_e=" << max_eint << std::endl
              << " tot_m=" << tot_mass << " tot_e=" << tot_eint << std::endl
              << " dt_temp=" << dtnew   << " dt_hyd=" << dt_hyd << std::endl
              << " dt_cond=" << dt_cond << " dt_src=" << dt_src << std::endl
              << " dt_user=" << dt_user 
              << " inst_hc_ratio=" << totheatrate/(totcoolrate+std::numeric_limits<Real>::min()) << std::endl;
  }
  return;
}


//----------------------------------------------------------------------------------------
//! \fn UserHistOutput
//! \brief Sets user-defined history output

void UserHistOutput(HistoryData *pdata, Mesh *pm) {
  int n0 = pdata->nhist;
  int nuser = 3;
  pdata->nhist = nuser;
    // std::cout << "nhist = " << pdata->nhist << std::endl;
  if (pdata->nhist > NHISTORY_VARIABLES) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "User history function specified pdata->nhist larger than"
              << " NHISTORY_VARIABLES" << std::endl;
    exit(EXIT_FAILURE);
  }
  pdata->label[n0+0] = "E-int";
  pdata->label[n0+1] = "Coolr ";
  pdata->label[n0+2]= "Heatr ";
  //pdata->label[n0+1] = "Mdot ";
  EOS_Data &eos = pm->pmb_pack->phydro->peos->eos_data;
  Real use_e = eos.use_e;
  Real gm1 = eos.gamma - 1.0;
  // capture class variables for kernel
  //auto &u0_ = pm->pmb_pack->phydro->u0;
  auto &w0 = pm->pmb_pack->phydro->w0;
  auto &size = pm->pmb_pack->pmb->mb_size;

  // loop over all MeshBlocks in this pack
  auto &indcs = pm->pmb_pack->pmesh->mb_indcs;
  int is = indcs.is; int nx1 = indcs.nx1;
  int js = indcs.js; int nx2 = indcs.nx2;
  int ks = indcs.ks; int nx3 = indcs.nx3;
  const int nmkji = (pm->pmb_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  array_sum::GlobalSum sum_this_mb;
  // store data into hdata array
  for (int n=0; n<NREDUCTION_VARIABLES; ++n) {
    sum_this_mb.the_array[n] = 0.0;
  }
  Real z_lim   = ptistrat.z_lim; // parameter for window function to be applied
  Real z_width = ptistrat.z_width; // parameter for window function to be applied
  Real heating_rate = ptistrat.hrate_euv; // Variable to store the scaled density-dependent heating rate
  // For calculating the cooling rate
  Real temp_unit = pm->pmb_pack->punit->temperature_cgs();
  Real n_unit = pm->pmb_pack->punit->density_cgs()/pm->pmb_pack->punit->mu()
                /pm->pmb_pack->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pm->pmb_pack->punit->pressure_cgs()/pm->pmb_pack->punit->time_cgs()
                      /n_unit/n_unit;
  Real heating_unit = pm->pmb_pack->punit->pressure_cgs()/pm->pmb_pack->punit->time_cgs()/n_unit;

  Kokkos::parallel_reduce("UserHistSums",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

    Real dens = w0(m,IDN,k,j,i);
    //Real momsqr = SQR(u0_(m,IM1,k,j,i))+SQR(u0_(m,IM2,k,j,i))+SQR(u0_(m,IM3,k,j,i));
    //Real temp = gm1 * (u0_(m,IEN,k,j,i) - momsqr/u0_(m,IDN,k,j,i)) / u0_(m,IDN,k,j,i);
    Real temp = 0.0;
    Real eint = 0.0;
    if (use_e) {
      temp = w0(m,IEN,k,j,i)/dens*gm1;
      eint = w0(m,IEN,k,j,i);
    } else {
      temp = w0(m,ITM,k,j,i);
      eint = w0(m,ITM,k,j,i)*dens/gm1;
    }

    // To calculate cooling rate
    Real lambda_cooling = ISMCoolFn(temp*temp_unit)/cooling_unit;
    Real gamma_heating = heating_rate/heating_unit;
    Real cooling_rate =  dens * dens * lambda_cooling;
    Real heating_rate_euv =  dens * gamma_heating;


    // Hydro conserved variables:
    array_sum::GlobalSum hvars;
    hvars.the_array[0] = eint*vol;
    hvars.the_array[1] = cooling_rate*vol;
    // The calculation below assumes that totvol=1.0 in code units
    hvars.the_array[2]= heating_rate_euv*vol;

    // fill rest of the_array with zeros, if nhist < NHISTORY_VARIABLES
    for (int n=nuser; n<NREDUCTION_VARIABLES; ++n) {
      hvars.the_array[n] = 0.0;
    }

    // sum into parallel reduce
    mb_sum += hvars;
  }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb));

  // store data into hdata array
  for (int n=0; n<nuser; ++n) {
    pdata->hdata[n0+n] = sum_this_mb.the_array[n];
  }
  return;
}



} //namespace