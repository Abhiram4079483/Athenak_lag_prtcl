//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file turb_ti.cpp
//! \brief Problem generator for supernovae injection and thermal instability
//! - written by Rajsekhar Mohapatra 2022-2023

#include <algorithm>
#include <cmath>
#include <sstream>
#include <fstream>
#include <string>
#include <cstring>
#include <random>
#include <iomanip>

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
#include "srcterms/turb_driver.hpp"
#include "turb_init.hpp"
// #include "srcterms/TurbGen.h"

#include <Kokkos_Random.hpp>

#define NREDUCTION_SLAB 24 // number of slabs into which the z-direction is decomposed

namespace {
struct pgen_turb {
  int  ndiag;
  Real T_cold;          // temperature cutoff for defining cold phase gas
  Real T_hot;           // temperature cutoff for defining hot phase gas
  bool cool_subc;       // toggle cooling subcycling on/off
  Real cool_subfac;     // ratio between cooling time and dt used for time stepping
                        // - used in user time step function 
  bool use_temp_floor_cool; // turn on a floor for the radiative cooling
  Real T_floor_cool;    // switch off radiative cooling below for T<T_floor_cool
  bool use_temp_ceiling;// toggle temperature ceiling on/off
  Real T_ceiling;       // maximum allowed temperature in the system
  bool use_dens_ceiling;// toggle density ceiling for cooling on/off
  bool use_equ_heating; // toggle equilibrium heating on/off
  bool equ_thot_only;   // option to balance cooling of gas only above T=T_hot
  int  heat_cycle;      // equilibrium heating rate updated every ncycles
  int heat_weight;      // 1 for density-weighted heating, 0 for volume heating
  bool use_equ_heat_ceiling; // Ceiling on maximum heating rate due to equilibrium heating
  bool const_ratio_equ_heating; // Sets equ_heating to cooling*(1-hc_ratio) after each update
  bool const_ratio_equ_heating_L0; // Sets equ_heating to cooling-heating_sn after each update
  Real max_equ_heat_rate; // set a maximum heating rate for the equ heating
  Real edot_equheat;    // store total heating rate
  Real tot_vol;         // store total volume here
  Real tot_mass;        // store total mass here
  Real tot_coolrate;    // store total cooling rate
  Real tot_turbheatrate;// store total turbulent heatinging rate
  Real dens_ceiling;    // switch off cooling for when density exceeds this value
  Real rho0;            // value of density at z=0, t=0
  Real pres0;           // value of pressure at z=0, t=0
  Real hrate_euv;       // heating rate by extragalactic UV background
  Real hc_ratio;        // ratio between heating due to SN and net cooling at t=0

  Real dt_turb_update;  // steps in which the turbulent acceleration is updated
};
  pgen_turb pti_turb;

void AddUserSrcs(Mesh *pm, const Real bdt);
void UserTimeStep(Mesh *pm);
void Diagnostic(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddISMCooling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void ApplyTempCeiling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddEquHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);

// void UserHistOutput(HistoryData *pdata, Mesh *pm);
} // namespace

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//! \brief Problem Generator for nonlinear thermal instability

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_srcs_func = AddUserSrcs;
  // user_hist_func = UserHistOutput;
  user_time_step_func = UserTimeStep;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr && pmbp->pmhd == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
       << "Supernovae-thermal instability problem generator can only be run with Hydro and/or MHD, "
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

  pti_turb.dt_turb_update=pin->GetOrAddReal("turb_driving","dt_turb_update",0.01);
  // Get temperature in Kelvin
  Real temp_cgs = pin->GetOrAddReal("problem","temp",3e6);
  Real temp_0 = temp_cgs/pmbp->punit->temperature_cgs();
  pti_turb.T_cold = pin->GetOrAddReal("problem","temp_cold",2e4)/pmbp->punit->temperature_cgs();
  pti_turb.T_hot = pin->GetOrAddReal("problem","temp_hot",1e6)/pmbp->punit->temperature_cgs();
  pti_turb.hc_ratio = pin->GetOrAddReal("problem","hc_ratio", 1.02);
  pti_turb.use_temp_floor_cool = pin->GetOrAddBoolean("problem","use_temp_floor_cool", false);
  if (pti_turb.use_temp_floor_cool) pti_turb.T_floor_cool = pin->GetOrAddReal("problem","temp_floor_cool", 2e4)/pmbp->punit->temperature_cgs();
  else pti_turb.T_floor_cool = pmbp->phydro->peos->eos_data.tfloor; // If user has not set a floor on the cooling, pass the eos floor
  // Would need to change the above for mhd

  pti_turb.use_temp_ceiling = pin->GetOrAddBoolean("problem","use_temp_ceiling", false);
  if (pti_turb.use_temp_ceiling) pti_turb.T_ceiling = pin->GetOrAddReal("problem","temp_ceiling", 1e9)/pmbp->punit->temperature_cgs();
  pti_turb.cool_subc = pin->GetOrAddBoolean("problem","cool_subc",false);
  pti_turb.cool_subfac = pin->GetOrAddReal("problem","cool_subfac", 1.0);
  pti_turb.use_dens_ceiling = pin->GetOrAddBoolean("problem","use_dens_ceiling_cool", false);
  if (pti_turb.use_dens_ceiling){
    Real n0_ceiling = pin->GetOrAddReal("problem","n0_ceiling_cool", 20.0);
    pti_turb.dens_ceiling = n0_ceiling*pmbp->punit->mu()*pmbp->punit->atomic_mass_unit_cgs/pmbp->punit->density_cgs();
  }
  else{
    pti_turb.dens_ceiling = FLT_MAX;
  } 
  pti_turb.ndiag = pin->GetOrAddInteger("problem","ndiag",-1);

  Real number_density = pin->GetOrAddReal("problem", "n0", 0.1);
  Real rho_0 = number_density*pmbp->punit->mu()*
               pmbp->punit->atomic_mass_unit_cgs/pmbp->punit->density_cgs();
  pti_turb.rho0 = rho_0;
  int64_t seed_perturb = pin->GetOrAddInteger("problem","seed_perturb",-1);
  Real sigma_perturb = pin->GetOrAddReal("problem","sigma_perturb",0.0);

  pti_turb.use_equ_heating = pin->GetOrAddBoolean("problem","use_equ_heating", false);
  // Switch off equilibrium heating if hc ratio is greater than 1
  Real equ_ceiling_factor = 1.0;
  if(pti_turb.use_equ_heating ==true){
    if (global_variable::my_rank == 0){
      std::cout << "Equilibrium heating turned on." << std::endl;
    }
    pti_turb.heat_cycle = pin->GetOrAddInteger("problem","equ_heat_cycle", 10); // number of cycles in which we update the equilibrium heating rate
    pti_turb.equ_thot_only = pin->GetOrAddBoolean("problem","equ_thot_only", false); // Equilibrium heating will only balance cooling of hot gas
    pti_turb.heat_weight = pin->GetOrAddInteger("problem","heat_weight",1); // 1 for density-weighted heating, 0 for volume heating
    pti_turb.const_ratio_equ_heating = pin->GetOrAddBoolean("problem","const_ratio_equ_heating", false); // equilibrium heating is set to cooling*(1-hc_ratio) after each update
    pti_turb.const_ratio_equ_heating_L0 = pin->GetOrAddBoolean("problem","const_ratio_equ_heating_L0", false); // equilibrium heating is set to cooling-heating_sn after each update
    pti_turb.use_equ_heat_ceiling = pin->GetOrAddBoolean("problem","use_equ_heat_ceiling", false); // Ceiling on maximum heating rate due to equilibrium heating 
    if (pti_turb.use_equ_heat_ceiling) equ_ceiling_factor = pin->GetOrAddReal("problem","equ_ceiling_factor",10.0); // Ratio between maximum equlibrium heating rate and initial cooling rate
  }
  Real pres_0 = number_density*pmbp->punit->k_boltzmann_cgs*temp_cgs/pmbp->punit->pressure_cgs();
  pti_turb.pres0 = pres_0;
  Real T_floor_cool_cgs = pti_turb.T_floor_cool*pmbp->punit->temperature_cgs();


  // Initialize Hydro variables -------------------------------
  if (pmbp->phydro != nullptr) {
    auto &u0 = pmbp->phydro->u0;
    auto &w0 = pmbp->phydro->w0;
    EOS_Data &eos = pmbp->phydro->peos->eos_data;
    Real gm1 = eos.gamma - 1.0;
    int &nhydro = pmbp->phydro->nhydro;
    int &nscalars = pmbp->phydro->nscalars;

    Real totcoolrate = 0.0;
    Real totvol = 0.0;
    Real totmass = 0.0;
    if (global_variable::my_rank == 0) std::cout << "Now calculating total initial cooling rate" << std::endl;

    bool thot_only = pti_turb.equ_thot_only;
    Real tfloor = eos.tfloor;
    Real T_hot = pti_turb.T_hot;
    Real temp_unit = pmbp->punit->temperature_cgs();
    Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                  /pmbp->punit->atomic_mass_unit_cgs;
    Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                        /n_unit/n_unit;
    Real heating_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()/n_unit;
    Real heating_rate = pti_turb.hrate_euv;
    seed_perturb += global_variable::my_rank;
    auto &size = pmbp->pmb->mb_size;
    // Now calculate total cooling rate using a global sum
    Kokkos::parallel_reduce("PgenTotCoolRate", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &totcoolrate_, Real &totvol_, Real &totmass_) {
      // compute n,k,j,i indices of thread
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;
      Real rho = rho_0;
      if(sigma_perturb > FLT_MIN){
        int64_t seed_perturb_loc = seed_perturb*nmb1-m;
        rho *= (1.0 +  sigma_perturb * RanGaussian((int64_t*)(&seed_perturb_loc)));
      } 
      Real lambda_cooling = ISMCoolFn(temp_cgs, T_floor_cool_cgs)/cooling_unit;
      Real gamma_heating = heating_rate/heating_unit;
      Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
      totvol_ += dvol;
      totmass_ += rho*dvol;
      totcoolrate_ += dvol * rho * (rho * lambda_cooling - gamma_heating);
    }, Kokkos::Sum<Real>(totcoolrate),
       Kokkos::Sum<Real>(totvol), 
       Kokkos::Sum<Real>(totmass));

#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &totcoolrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &totvol, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &totmass,1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif 
    pti_turb.tot_coolrate = totcoolrate;
    pti_turb.max_equ_heat_rate = equ_ceiling_factor * totcoolrate / totvol;

    // Print info
    if (global_variable::my_rank == 0) {
      std::cout << "============== Check Initialization ===============" << std::endl;
      std::cout << "  rho_0  (code) = " << rho_0  << std::endl;
      std::cout << "  pres_0 (code) = " << pres_0 << std::endl;
      std::cout << "  total mass (code) = " << totmass << std::endl;
      std::cout << "  total volume (code) = " << totvol << std::endl;
      std::cout << "  total cooling rate (code) = " << totcoolrate << std::endl;
      std::cout << "  mu = " << pmbp->punit->mu() << std::endl;
      std::cout << "  temperature (c.g.s) = " << temp_cgs << std::endl;
      std::cout << "  temperature (code) = " << temp_0 << std::endl;
      std::cout << "  temperature floor (c.g.s) = " << T_floor_cool_cgs << std::endl;
      std::cout << "  cooling function (c.g.s) = " << ISMCoolFn(temp_cgs, T_floor_cool_cgs) << std::endl;
    }
    // End print info


  }

  if (restart) return;

  auto &u0 = pmbp->phydro->u0;
  EOS_Data &eos = pmbp->phydro->peos->eos_data;
  Real gm1 = eos.gamma - 1.0;
  // Set initial conditions
  par_for("pgen_turb", DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {

    u0(m,IDN,k,j,i) = rho_0;
    if(sigma_perturb > FLT_MIN){
      int64_t seed_perturb_loc = seed_perturb*nmb1-m;
      u0(m,IDN,k,j,i) *= (1.0 +  sigma_perturb * RanGaussian((int64_t*)(&seed_perturb_loc)));
    } 
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    if (eos.is_ideal) {
      u0(m,IEN,k,j,i) = pres_0/gm1;
    }
    // add passive scalars
    // int &nhydro = pmbp->phydro->nhydro;
    // int &nscalars = pmbp->phydro->nscalars;
    // for (int n=nhydro; n<(nhydro+nscalars); ++n) {
    //   u0(m,n,k,j,i) = 0.0;
    // }

  });
  // Initialise the turbulence module
  bool use_turb_init = pin->GetOrAddBoolean("problem","use_turb_init", false);
  if (use_turb_init){
    for (auto it = pin->block.begin(); it != pin->block.end(); ++it) {
      if (it->block_name.compare(0, 9, "turb_init") == 0) {
        TurbulenceInit *pturb_init;
        pturb_init = new TurbulenceInit(it->block_name,pmbp, pin);
        pturb_init->InitializeModes(1);
        pturb_init->AddForcing(1);
        delete pturb_init;
      }
    }
  }

  return;
}
namespace {
//----------------------------------------------------------------------------------------
// ! \fn UserTimeStep
// ! \brief Sets the time step for cooling, and turbulence updates
// ----------------------------------------------------------------------------------------

void UserTimeStep(Mesh *pm){
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  auto pmbp = pm->pmb_pack;
  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  Real dtnew_loc = static_cast<Real>(std::numeric_limits<float>::max());
  auto &size = pmbp->pmb->mb_size;

  auto &w0 = pmbp->phydro->w0;
  const EOS_Data &eos_data = pm->pmb_pack->phydro->peos->eos_data;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real heating_rate = pti_turb.hrate_euv;
  Real temp_unit = pmbp->punit->temperature_cgs();
  Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                /pmbp->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit/n_unit;
  Real heating_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit;

  Real cool_subfactor = pti_turb.cool_subfac; // ratio between cooling time and dt used for time stepping

  Real T_floor_cool_cgs = pti_turb.T_floor_cool*temp_unit;

  // For applying density ceiling
  bool use_dens_ceiling = pti_turb.use_dens_ceiling;
  Real dens_ceiling = pti_turb.dens_ceiling;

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

    Real lambda_cooling = ISMCoolFn(temp, T_floor_cool_cgs)/cooling_unit;
    Real gamma_heating = heating_rate/heating_unit;

    // add a tiny number
    // Add the weighting function here - maybe have a boolean flag to switch it on
    Real cooling_heating = FLT_MIN + fabs(w0(m,IDN,k,j,i) *
                            (w0(m,IDN,k,j,i) * lambda_cooling - gamma_heating));

    if(use_dens_ceiling && (w0(m,IDN,k,j,i) > dens_ceiling)) cooling_heating = FLT_MIN;

    min_dt = fmin((eint/cooling_heating), min_dt);
  }, Kokkos::Min<Real>(dtnew_loc));
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &dtnew_loc, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
#endif 
  pm->pgen->dtnew = dtnew_loc;
  // if (global_variable::my_rank == 0) std::cout << "dtnew user " << dtnew_loc << std::endl;
  // Real current_time = pm->time;
  // Real dt_turb_update = pti_turb.dt_turb_update;

  // int n_turb_updates_yet = (int)(current_time/dt_turb_update);
  // Real next_update_time = dt_turb_update*((Real)(n_turb_updates_yet+1));
  // Real dtnew_turb = fmax(1e-6,fmin(dt_turb_update, next_update_time-current_time));
  // dtnew_loc  = fmax(1e-8, dtnew_loc);
  // pm->pgen->dtnew = fmin(dtnew_loc,dtnew_turb);
  // This ensures that the turbulent acceleration is updated almost exactly after each dt_turb_update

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
  if (pti_turb.cool_subc) {
    AddISMCooling(pm,bdt,u0,w0,eos_data);
  }
  if (pti_turb.ndiag>0 && pm->ncycle % pti_turb.ndiag == 0) {
    Diagnostic(pm,bdt,u0,w0,eos_data);
  }
  if (pti_turb.use_equ_heating){
    AddEquHeating(pm,bdt,u0,w0,eos_data);
  }
  if (pti_turb.use_temp_ceiling) ApplyTempCeiling(pm,bdt,u0,w0,eos_data);
  return;
}


//----------------------------------------------------------------------------------------
// ! \fn void SourceTerms::Diagnostic()
// ! \brief Compute volume and mass averages and print them to the screen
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
  Real T_floor_cool_cgs = pti_turb.T_floor_cool*temp_unit;

  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;

  Real beta = bdt/pm->dt; // Ratio between RK time step and code time-step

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
  Real totturbheatrate = 0.0;
  Real tot_vsq = 0.0;
  Real tot_vol = 0.0;

  auto force_ = pmbp->pturb->force;

  // find smallest (e/cooling_rate) in each cell
  Kokkos::parallel_reduce("diagnostic", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &min_dt, Real &min_d, Real &min_v, Real &min_t,
  Real &min_e, Real &max_d, Real &max_v, Real &max_t, Real &max_e, Real &tot_m,
  Real &tot_e, Real &totcoolrate_, Real &totturbheatrate_, Real &totvol_, Real &totvsq_) {
    // compute m,k,j,i indices of thread and call function
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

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
    Real lambda_cooling = ISMCoolFn(temp*temp_unit, T_floor_cool_cgs)/cooling_unit;
    totcoolrate_ += vol * dens * dens * lambda_cooling;

    Real a1 = force_(m,0,k,j,i);
    Real a2 = force_(m,1,k,j,i);
    Real a3 = force_(m,2,k,j,i);

    Real turb_heating = vol*dens*(a1*w0(m,IVX,k,j,i) + a2*w0(m,IVY,k,j,i) + a3*w0(m,IVZ,k,j,i));
    totturbheatrate_ += turb_heating;
    totvol_ += vol;
    totvsq_ += vol*SQR(vtot);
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
     Kokkos::Sum<Real>(totturbheatrate),
     Kokkos::Sum<Real>(tot_vol),
     Kokkos::Sum<Real>(tot_vsq));
  Real dt_hyd  = pmbp->phydro->dtnew;
  Real dt_cond = pmbp->phydro->pcond->dtnew;
  Real dt_src  = pmbp->phydro->psrc->dtnew;
  Real dt_user  = pmbp->pmesh->pgen->dtnew;
#if MPI_PARALLEL_ENABLED
  Real m_min[9] = {dtnew,min_dens,min_vtot,min_temp,min_eint,dt_hyd,dt_cond,dt_src,dt_user};
  Real m_max[4] = {max_dens,max_vtot,max_temp,max_eint};
  Real gm_min[9];
  Real gm_max[4];
  Real loc_sum[6] = {tot_mass,tot_eint,totcoolrate,totturbheatrate,tot_vol,tot_vsq};
  Real glob_sum[6];
  for(int index=0; index<6; index++) glob_sum[index]=0.0;
  //MPI_Allreduce(MPI_IN_PLACE, &dtnew, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(m_min, gm_min, 9, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(m_max, gm_max, 4, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  // MPI_Allreduce(MPI_IN_PLACE, &tot_mass, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  // MPI_Allreduce(MPI_IN_PLACE, &tot_eint, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  // MPI_Allreduce(MPI_IN_PLACE, &totcoolrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  // MPI_Allreduce(MPI_IN_PLACE, &totturbheatrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(loc_sum, glob_sum, 6, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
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

  tot_mass = glob_sum[0];
  tot_eint = glob_sum[1];
  totcoolrate = glob_sum[2];
  totturbheatrate = glob_sum[3];
  tot_vol = glob_sum[4];
  tot_vsq = glob_sum[5];
#endif
  pti_turb.tot_mass = tot_mass;
  pti_turb.tot_coolrate = totcoolrate;
  pti_turb.tot_turbheatrate = totturbheatrate;
  Real vrms = sqrt(tot_vsq/tot_vol);
  if (global_variable::my_rank == 0 && beta > 0.99) {
    std::cout << std::setprecision(16)  
              << " min_d=" << min_dens*pmbp->punit->density_cgs()     << " max_d=" << max_dens*pmbp->punit->density_cgs()     << std::endl
              << " min_T=" << min_temp*pmbp->punit->temperature_cgs() << " max_T=" << max_temp*pmbp->punit->temperature_cgs() << std::endl
              << " min_v_cgs=" << min_vtot*pmbp->punit->velocity_cgs()    << " max_v_cgs=" << max_vtot*pmbp->punit->velocity_cgs()    << std::endl
              << " min_v=" << min_vtot    << " max_v=" << max_vtot    << std::endl
              << " min_e=" << min_eint << " max_e=" << max_eint << std::endl
              << " tot_m=" << tot_mass << " tot_e=" << tot_eint << std::endl
              << " dt_temp=" << dtnew   << " dt_hyd=" << dt_hyd << std::endl
              << " dt_cond=" << dt_cond << " dt_src=" << dt_src << std::endl
              << " dt_user=" << dt_user << " totcoolrate=" << totcoolrate << std::endl
              << " totturbheatrate=" << totturbheatrate << " v_rms=" << vrms << std::endl;
  }
  return;
}

// ----------------------------------------------------------------------------------------
// ! \fn void SourceTerms::AddISMCooling()
// ! \brief Add explict ISM cooling and heating source terms in the energy equations.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddISMCooling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  auto pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  int nmb1 = pmbp->nmb_thispack - 1;
  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  auto &size = pm->pmb_pack->pmb->mb_size;
  Real beta = bdt/pm->dt;
  Real cfl_no = pm->cfl_no;
  auto &eos = eos_data;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real heating_rate = pti_turb.hrate_euv;
  Real temp_unit = pmbp->punit->temperature_cgs();
  Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                /pmbp->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit/n_unit;
  Real heating_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()/n_unit;

  // For applying density ceiling
  bool use_dens_ceiling = pti_turb.use_dens_ceiling;
  Real dens_ceiling = pti_turb.dens_ceiling;

  Real T_floor_cool_cgs = pti_turb.T_floor_cool*temp_unit;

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
    while (sub_cycling) {
      Real lambda_cooling = ISMCoolFn(temp*temp_unit, T_floor_cool_cgs)/cooling_unit;
      Real cooling_heating =  dens * (dens * lambda_cooling - gamma_heating);

      // Do not cool if density is above the density ceiling value
      if(use_dens_ceiling && (w0(m,IDN,k,j,i) > dens_ceiling)) cooling_heating = FLT_MIN;
      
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
    if (pti_turb.ndiag>0 && pm->ncycle % pti_turb.ndiag == 0) {
      if (nsubcycle>0 || nsubcycle_count >0) {
        std::cout << " nsubcycle_cell=" << nsubcycle << std::endl
                  << " nsubcycle_count=" << nsubcycle_count << std::endl;
      }
      std::cout << " Subcycling cooling implementation is active." << std::endl;
    }
  }
  return;
}


// ----------------------------------------------------------------------------------------
// ! \fn void SourceTerms::ApplyTempCeiling()
// ! \brief Set a temperature ceiling as specified in the input file.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void ApplyTempCeiling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  auto pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  int nmb1 = pmbp->nmb_thispack - 1;
  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  Real beta = bdt/pm->dt;
  auto &eos = eos_data;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real temp_unit = pmbp->punit->temperature_cgs();
  int nceiling_count=0;
  Real T_ceiling_ = pti_turb.T_ceiling;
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
    if (pti_turb.ndiag>0 && pm->ncycle % pti_turb.ndiag == 0) {
      if (nceiling_count >0) {
        std::cout << " Temperature ceiling implementation is active." << std::endl;
        std::cout << " nceiling_count=" << nceiling_count << std::endl;
      }
    }
  }
  return;
}


// ----------------------------------------------------------------------------------------
// ! \fn void SourceTerms::AddEquHeating()
// ! \brief Add heating source terms in the energy equations.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars

void AddEquHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pmbp->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie; int nx1 = indcs.nx1;
  int js = indcs.js, je = indcs.je; int nx2 = indcs.nx2;
  int ks = indcs.ks, ke = indcs.ke; int nx3 = indcs.nx3;
  auto &size = pmbp->pmb->mb_size;
  int nmb1 = pmbp->nmb_thispack - 1;
  const int nmkji = (pm->pmb_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  Real use_e = eos_data.use_e;
  Real dfloor = eos_data.dfloor;
  Real tfloor = eos_data.tfloor;
  Real gm1 = eos_data.gamma - 1.0;
  Real efloor = eos_data.pfloor/gm1;
  Real temp_unit = pmbp->punit->temperature_cgs();
  Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                /pmbp->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit/n_unit;
  Real T_floor_cool_cgs = pti_turb.T_floor_cool*temp_unit;
  // Real T_floor_cool = pti_turb.T_floor_cool;
  Real beta = bdt/pm->dt; // Ratio between RK time step and code time step

  bool thot_only = pti_turb.equ_thot_only; // only balance cooling of gas above thot
  bool const_ratio_equ_heating = pti_turb.const_ratio_equ_heating; // Sets equ_heating to cooling*(1-hc_ratio) after each update 
  bool const_ratio_equ_heating_L0 = pti_turb.const_ratio_equ_heating_L0; // Sets equ_heating to cooling-heating_sn after each update 
  Real T_hot = pti_turb.T_hot; // hot gas temperature threshold
  Real hc_ratio = pti_turb.hc_ratio; // ratio between heating due to SN and net cooling at t=0
  Real q_max = pti_turb.max_equ_heat_rate; // Maximum heating rate per volume


  // Real rmin_heat = pti_turb.rmin_heat;
  // Real rmax_heat = pti_turb.rmax_heat;
  int weight = pti_turb.heat_weight;
  Real q_cool_tot = pti_turb.tot_coolrate; // to calculate total cooling rate
  Real q_turb_tot = fmax(0.0,pti_turb.tot_turbheatrate); // total turbulent heating rate
  Real q_compensate_per_wt = (weight == 0)? (q_cool_tot-q_turb_tot)/pti_turb.tot_vol : (q_cool_tot-q_turb_tot)/pti_turb.tot_mass; // total cooling normalised by the weight
  q_compensate_per_wt = fmax(q_compensate_per_wt, 0.0);
  Real q_equ_tot = 0.0; // to calculate total equilibrium heating rate

  // For calculating the cooling rate at t=0
  Real pres_0 = pti_turb.pres0;
  Real rho_0  = pti_turb.rho0;
  Real n_0 = rho_0*pmbp->punit->density_cgs()/(pmbp->punit->mu()*pmbp->punit->atomic_mass_unit_cgs);
  Real temp_cgs_0 = pres_0*pmbp->punit->pressure_cgs()/(n_0*pmbp->punit->k_boltzmann_cgs);
  
  
  Kokkos::parallel_reduce("add_and_sum_qheat", Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &q_equ_tot_) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    // Estimate average heat injected by supernovae in the slab
    Real q_comp_per_wt = q_compensate_per_wt;
    Real q_heating = (weight == 0)? q_comp_per_wt : q_comp_per_wt*w0(m,IDN,k,j,i);
    // Make sure this heating rate is less than the maximum heating rate/volume
    // We use equilibrium to cooling to offset any additional cooling, which are not balanced by supernovae. 
    if(const_ratio_equ_heating) q_heating = fmax(fmin( (1.0-hc_ratio) * q_heating, q_max), 0.0);
    else if(const_ratio_equ_heating_L0){
      Real q_cooling0 = rho_0*rho_0*ISMCoolFn(temp_cgs_0, T_floor_cool_cgs)/cooling_unit;
      Real q_cooling0_per_wt = q_cooling0;
      q_comp_per_wt = q_comp_per_wt-hc_ratio*q_cooling0_per_wt;
      q_heating = (weight == 0)? q_comp_per_wt : q_comp_per_wt*w0(m,IDN,k,j,i);
      q_heating = fmax(fmin(q_heating, q_max), 0.0);
    } 
    // else q_heating = fmax(fmin(q_heating, q_max) - q_heating_sn/bdt, 0.0); 
    u0(m,IEN,k,j,i) += bdt * q_heating;
    q_equ_tot_ += bdt * q_heating * vol;
  }, Kokkos::Sum<Real>(q_equ_tot));

  #if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &q_equ_tot, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  #endif


  pti_turb.edot_equheat = q_equ_tot/bdt; // Now store this in the global variable

  if (pm->ncycle % pti_turb.ndiag == 0 && pm->ncycle % pti_turb.heat_cycle == 0 && global_variable::my_rank == 0 && beta > 0.99){
    std::cout << "tot_cool_rate =  " << q_cool_tot    << std::endl;
    std::cout << "equ_heat_rate =  " << q_equ_tot/bdt << std::endl;
  }

  return;
}

} //namespace