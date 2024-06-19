//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file sn_ti.cpp
//! \brief Problem generator for supernovae injection and thermal instability
//! - written by Rajsekhar Mohapatra 2022-2023

#include <algorithm>
#include <cmath>
#include <sstream>
#include <fstream>
#include <string>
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

#include "turb_init.hpp"
#include <Kokkos_Random.hpp>

#define NREDUCTION_SLAB 24 // number of slabs into which the z-direction is decomposed
namespace array_sn_ti {  // namespace helps with name resolution in reduction identity
typedef array_sum::array_type<Real,(NREDUCTION_SLAB)> ZSum;  // simplifies code below
} // namespace array_sn_ti
namespace Kokkos { //reduction identity must be defined in Kokkos namespace
template<>
struct reduction_identity< array_sn_ti::ZSum > {
  KOKKOS_FORCEINLINE_FUNCTION static array_sn_ti::ZSum sum() {
    return array_sn_ti::ZSum();
  }
};
}

namespace {
struct pgen_sn_ti {
  int  ndiag;
  Real T_cold;          // temperature cutoff for defining cold phase gas
  Real T_hot;           // temperature cutoff for defining hot phase gas
  bool use_const_BC_low;// Fix density and pressure at the lower boundary only
  bool use_const_BC_upp;// Fix density and pressure at the upper boundary only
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
  DualArray1D<Real> coolingz_arr; // Array to store cooling rate in zshells
  array_sn_ti::ZSum v_arr; // array to store weight
  array_sn_ti::ZSum vol_arr; // array to store slab volumes
  array_sn_ti::ZSum c_arr; // array to store cooling rate as a function of radius
  int heat_weight;      // 1 for density-weighted heating, 0 for volume heating
  bool use_equ_heat_ceiling; // Ceiling on maximum heating rate due to equilibrium heating
  bool const_ratio_equ_heating; // Sets equ_heating to cooling*(1-hc_ratio) after each update
  bool const_ratio_equ_heating_L0; // Sets equ_heating to cooling-heating_sn after each update
  Real max_equ_heat_rate; // set a maximum heating rate for the equ heating
  Real edot_inn_equheat; // store total heating rate in the inner regions of the box for the equ heating
  Real dens_ceiling;    // switch off cooling for when density exceeds this value
  Real H;               // scale height of density, pressure at t=0
  Real z_width;         // window function parameter
  Real z_lim;           // window function parameter
  Real rho0;            // value of density at z=0, t=0
  Real pres0;           // value of pressure at z=0, t=0
  Real hrate_sn;        // heating rate by supernovae
  Real hrate_euv;       // heating rate by extragalactic UV background
  Real grav_acc;        // Acceleration due to gravity
  Real e_sn;            // energy injected by a supernova
  Real m_sn;            // mass injected by a supernova
  Real r_sn;            // radius of injection by a single supernova
  Real H_sn;            // scale height of injected supernovae
  Real hc_ratio;        // ratio between heating due to SN and net cooling at t=0
  int  tot_n_sn_inn;        // total number of supernovae injected in a single time step
  int  max_n_sn;        // maximum number of supernovae allowed in a single time step
  int  n_slabs;         // slabs for distributing supernovae
  DualArray1D<int> n_sn_arr; // Array to store number of supernovae in different slabs
  // int64_t seed_sn;      // seed for obtaining injection point of supernova
  // int64_t seed_poisson; // seed for generating no of supernova using poisson distribution
  bool use_mass_increase_cool;  // Add some mass in each cell so that net cooling balances the sn heating rate
  bool use_mass_increase_mdot;  // Add some mass in each cell so that net cooling balances the sn heating rate
  int mass_increase_cycle;  // Update the mass in each cell ever ncycles
  Real max_mass_scale_factor; // upper limit on the maximum mass increase in a cycle
  Real q_cool_tot_target_inn; // target cooling rate in the inner zone
  Real m_tot_target_inn; // target mass in the inner zone
  Real mdot_inn_massadd; // store total heating rate in the inner regions of the box for the mass addition
  Real edot_inn_massadd; // store total heating rate in the inner regions of the box for the mass addition
  bool use_stellar_mass_loss; // Switch on/off mass and energy input due to stellar mass loss
  Real mdot_stellar_norm; // Mass loss from evolved stars normalised to no of supernovae per Myr
  Real sig_v_stellar; // Dispersion velocity of evolved stars
  Real mdot_stellar; // Mass addition rate due to loss from evolved stars
  Real edot_stellar; // Energy addition rate due to loss from evolved stars
  bool scale_edot_stellar; // Scale sigv_stellar so that mdot_*\times\sig_v^2 matches net radiative losses 
};
  pgen_sn_ti* psn_ti;

void AddUserSrcs(Mesh *pm, const Real bdt);
void UserZBoundaryConditions(Mesh *pm);
void StratCoolTimeStep(Mesh *pm);
void UserWorkInLoop(Mesh *pm);
void Diagnostic(Mesh *pm);
void AddISMCooling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void ApplyTempCeiling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddSNHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddStellarMdot(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddEquHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddMass(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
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
  user_work_in_loop_func = UserWorkInLoop;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr && pmbp->pmhd == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
       << "Supernovae-thermal instability problem generator can only be run with Hydro and/or MHD, "
       << "but no <hydro> or <mhd> block in input file" << std::endl;
    exit(EXIT_FAILURE);
  }
  bool is_mhd = (pmbp->pmhd != nullptr);

  const EOS_Data &eos = (is_mhd) ? pmbp->pmhd->peos->eos_data : pmbp->phydro->peos->eos_data;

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

  // Check if we have specified using a constant boundary condition
  psn_ti->use_const_BC_low = pin->GetOrAddBoolean("problem","use_const_BC_low", false);
  psn_ti->use_const_BC_upp = pin->GetOrAddBoolean("problem","use_const_BC_upp", false);
  // Get temperature in Kelvin
  Real temp_cgs = pin->GetOrAddReal("problem","temp",3e6);
  Real temp_0 = temp_cgs/pmbp->punit->temperature_cgs();
  psn_ti->T_cold = pin->GetOrAddReal("problem","temp_cold",2e4)/pmbp->punit->temperature_cgs();
  psn_ti->T_hot = pin->GetOrAddReal("problem","temp_hot",1e6)/pmbp->punit->temperature_cgs();
  psn_ti->use_temp_floor_cool = pin->GetOrAddBoolean("problem","use_temp_floor_cool", false);
  if (psn_ti->use_temp_floor_cool) psn_ti->T_floor_cool = pin->GetOrAddReal("problem","temp_floor_cool", 2e4)/pmbp->punit->temperature_cgs();
  else psn_ti->T_floor_cool = eos.tfloor; // If user has not set a floor on the cooling, pass the eos floor
  // Would need to change the above for mhd

  psn_ti->use_temp_ceiling = pin->GetOrAddBoolean("problem","use_temp_ceiling", false);
  if (psn_ti->use_temp_ceiling) psn_ti->T_ceiling = pin->GetOrAddReal("problem","temp_ceiling", 1e9)/pmbp->punit->temperature_cgs();
  psn_ti->cool_subc = pin->GetOrAddBoolean("problem","cool_subc",false);
  psn_ti->cool_subfac = pin->GetOrAddReal("problem","cool_subfac", 1.0);
  psn_ti->use_dens_ceiling = pin->GetOrAddBoolean("problem","use_dens_ceiling_cool", false);
  if (psn_ti->use_dens_ceiling){
    Real n0_ceiling = pin->GetOrAddReal("problem","n0_ceiling_cool", 20.0);
    psn_ti->dens_ceiling = n0_ceiling*pmbp->punit->mu()*pmbp->punit->atomic_mass_unit_cgs/pmbp->punit->density_cgs();
  }
  else{
    psn_ti->dens_ceiling = FLT_MAX;
  } 
  psn_ti->ndiag = pin->GetOrAddInteger("problem","ndiag",-1);

  Real number_density = pin->GetOrAddReal("problem", "n0", 0.1);
  Real rho_0 = number_density*pmbp->punit->mu()*
               pmbp->punit->atomic_mass_unit_cgs/pmbp->punit->density_cgs();
  psn_ti->rho0 = rho_0;
  psn_ti->hc_ratio = pin->GetOrAddReal("problem","hc_ratio", 1.02);
  // in .athinput file e_sn is in units of ergs and m_sn is in unit of solar masses
    //     std::cout << "Equilibrium heating switched off because h/c ratio>1.0." << std::endl;
  Real e_sn_cgs = pin->GetOrAddReal("problem","e_sn", 1.0e51);
  Real m_sn_sol = pin->GetOrAddReal("problem","m_sn", 1.0);
  // Maybe better to calculate r_sn from primitive variables
  Real r_sn_pc = pin->GetOrAddReal("problem","r_sn", 24.4); // in pc 
  // default value is from Miao Li's fiducial run
  // Now convert into code units
  psn_ti->e_sn = e_sn_cgs*pmbp->punit->erg();
  psn_ti->m_sn = m_sn_sol*pmbp->punit->msun();
  psn_ti->r_sn = r_sn_pc*pmbp->punit->pc();
  psn_ti->H_sn = pin->GetOrAddReal("problem","H_sn",1.0); // scale height of supenovae injected
  psn_ti->max_n_sn = pin->GetOrAddInteger("problem","max_n_sn",800); // maximum allowed number of supernovae
  psn_ti->H = pin->GetOrAddReal("problem","H",1.0); // scale height of density and pressure
  // Store the value of acceleration due to gravity locally
  psn_ti->grav_acc = (is_mhd) ? pin->GetOrAddReal("mhd","const_accel_val", -1.0) : 
                                pin->GetOrAddReal("hydro","const_accel_val", -1.0); 
  // scan the seeds from the .athinput file
  int64_t seed_perturb = pin->GetOrAddInteger("problem","seed_perturb",-1);
  Real sigma_perturb = pin->GetOrAddReal("problem","sigma_perturb",0.0);

  psn_ti->z_width = pin->GetOrAddReal("problem","z_width",0.15); // z_width of window function
  psn_ti->z_lim = pin->GetOrAddReal("problem","z_lim",1.0); // z_lim beyond which window function is applied
  psn_ti->n_slabs = pin->GetOrAddInteger("problem","n_slabs", NREDUCTION_SLAB); // number of slabs along the z-axis into which supernovae are distributed

  psn_ti->use_stellar_mass_loss = pin->GetOrAddBoolean("problem","use_stellar_mass_loss", false); // Switch on/off mass and energy input due to stellar mass loss
  psn_ti->mdot_stellar_norm = pin->GetOrAddReal("problem", "mdot_stellar", 0.0);   // Mass loss from evolved stars normalised wrt no of supernovae per Myr
  psn_ti->sig_v_stellar = pin->GetOrAddReal("problem", "sig_v_stellar", 0.0)*pmbp->punit->km_s();   // Dispersion velocity of evolved stars
  psn_ti->scale_edot_stellar = pin->GetOrAddBoolean("problem","scale_edot_stellar", false); // Scale sigv_stellar so that mdot_*\times\sig_v^2 matches net radiative losses

  psn_ti->use_equ_heating = pin->GetOrAddBoolean("problem","use_equ_heating", false);
  // Switch off equilibrium heating if hc ratio is greater than 1
  Real equ_ceiling_factor = 1.0;
  if(psn_ti->use_equ_heating ==true){
    // if(psn_ti->hc_ratio >= 1.0){
    //   if (global_variable::my_rank == 0){
    //     std::cout << "Equilibrium heating switched off because h/c ratio>1.0." << std::endl;
    //   } 
    //   psn_ti->use_equ_heating = false;
    // } 
    // else{
    if (global_variable::my_rank == 0){
      std::cout << "Equilibrium heating turned on." << std::endl;
    }
    psn_ti->heat_cycle = pin->GetOrAddInteger("problem","equ_heat_cycle", 10); // number of cycles in which we update the equilibrium heating rate
    psn_ti->equ_thot_only = pin->GetOrAddBoolean("problem","equ_thot_only", false); // Equilibrium heating will only balance cooling of hot gas
    psn_ti->heat_weight = pin->GetOrAddInteger("problem","heat_weight",1); // 1 for density-weighted heating, 0 for volume heating
    psn_ti->const_ratio_equ_heating = pin->GetOrAddBoolean("problem","const_ratio_equ_heating", true); // equilibrium heating is set to cooling*(1-hc_ratio) after each update
    psn_ti->const_ratio_equ_heating_L0 = pin->GetOrAddBoolean("problem","const_ratio_equ_heating_L0", false); // equilibrium heating is set to cooling-heating_sn after each update
    psn_ti->use_equ_heat_ceiling = pin->GetOrAddBoolean("problem","use_equ_heat_ceiling", false); // Ceiling on maximum heating rate due to equilibrium heating 
    if (psn_ti->use_equ_heat_ceiling) equ_ceiling_factor = pin->GetOrAddReal("problem","equ_ceiling_factor",10.0); // Ratio between maximum equlibrium heating rate and initial cooling rate
    psn_ti->use_mass_increase_cool = pin->GetOrAddBoolean("problem","use_mass_increase_cool", false);
    psn_ti->use_mass_increase_mdot = pin->GetOrAddBoolean("problem","use_mass_increase_mdot", false);
    if(psn_ti->hc_ratio <= 0.0) psn_ti->use_mass_increase_cool = false;
    if(psn_ti->use_mass_increase_cool || psn_ti->use_mass_increase_mdot){
      psn_ti->mass_increase_cycle = pin->GetOrAddInteger("problem","mass_increase_cycle", 10); // number of cycles in which we update the mass to balance the SN heating rate
      psn_ti->max_mass_scale_factor = pin->GetOrAddReal("problem", "max_mass_scale_factor", 1.0);   // upper limit on the maximum mass increase in a cycle
    }

    // Allocate memory to cooling array
    Kokkos::realloc(psn_ti->coolingz_arr, psn_ti->n_slabs);
    Kokkos::realloc(psn_ti->n_sn_arr, psn_ti->n_slabs);
    for(int i = 0; i < psn_ti->n_slabs; i++){
      psn_ti->n_sn_arr.h_view[i] = 0.0;
      psn_ti->v_arr.the_array[i] = 0.0;
      psn_ti->c_arr.the_array[i] = 0.0;
      psn_ti->coolingz_arr.h_view[i] = 0.0;
    }
    psn_ti->coolingz_arr.template modify<HostMemSpace>();
    psn_ti->coolingz_arr.template sync<DevExeSpace>();
    psn_ti->n_sn_arr.template modify<HostMemSpace>();
    psn_ti->n_sn_arr.template sync<DevExeSpace>();
    // }
  }
  // scan the seeds from the .athinput file
  // psn_ti->seed_poisson = pin->GetOrAddInteger("problem","seed_poisson",-1);
  // psn_ti->seed_sn = pin->GetOrAddInteger("problem","seed_sn",-10);

  Real pres_0 = number_density*pmbp->punit->k_boltzmann_cgs*temp_cgs/pmbp->punit->pressure_cgs();
  psn_ti->pres0 = pres_0;
  Real T_floor_cool_cgs = psn_ti->T_floor_cool*pmbp->punit->temperature_cgs();


  // Initialize Hydro/MHD variables -------------------------------
  if (pmbp->phydro != nullptr || pmbp->pmhd != nullptr) {
    auto &w0 = (is_mhd) ? pmbp->pmhd->w0 : pmbp->phydro->w0;
    auto &u0 = (is_mhd) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
    int &nscalars = (is_mhd) ? pmbp->pmhd->nscalars : pmbp->phydro->nscalars;
    int &nfluid = (is_mhd) ? pmbp->pmhd->nmhd : pmbp->phydro->nhydro;
    Real g_ratio = psn_ti->grav_acc/(pres_0/rho_0/psn_ti->H);
    Real gamma = eos.gamma;
    Real gm1 = eos.gamma - 1.0;

    // Print info
    if (global_variable::my_rank == 0) {
      std::cout << "============== Check Initialization ===============" << std::endl;
      std::cout << "  rho_0  (code) = " << rho_0  << std::endl;
      std::cout << "  pres_0 (code) = " << pres_0 << std::endl;
      std::cout << "  g (code)/ (pres_0/rho_0/H) = " << g_ratio << std::endl;
      std::cout << "  mu = " << pmbp->punit->mu() << std::endl;
      std::cout << "  temperature (c.g.s) = " << temp_cgs << std::endl;
      std::cout << "  temperature (code) = " << temp_0 << std::endl;
      std::cout << "  temperature floor (c.g.s) = " << T_floor_cool_cgs << std::endl;
      std::cout << "  cooling function (c.g.s) = " << ISMCoolFn(temp_cgs, T_floor_cool_cgs) << std::endl;
    }
    // End print info


    // Calculate net cooling rate and then the heating;
    // TODO(@rajsekhar96): 
    // store the heating rate in the restart file - so that we can calculate 

    // Now we calculate the total initial cooling rate and set the heating rate accordingly
    psn_ti->hrate_euv = pin->GetReal("problem","hrate");
    Real heating_rate = psn_ti->hrate_euv;
    Real temp_unit = pmbp->punit->temperature_cgs();
    Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                  /pmbp->punit->atomic_mass_unit_cgs;
    Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                        /n_unit/n_unit;
    Real heating_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()/n_unit;

    auto &size = pmbp->pmb->mb_size;

    Real totcoolrate = 0.0;
    Real totcoolrate_inn = 0.0;
    Real totvol = 0.0;
    Real totvol_inn = 0.0;
    Real totmass_inn = 0.0;
    Real H = psn_ti->H;
    Real z_lim = psn_ti->z_lim;
    Real lxmax1 = pmbp->pmesh->mesh_size.x1max;
    Real lxmin1 = pmbp->pmesh->mesh_size.x1min;
    Real lxmax2 = pmbp->pmesh->mesh_size.x2max;
    Real lxmin2 = pmbp->pmesh->mesh_size.x2min;
    Real lxmin3 = pmbp->pmesh->mesh_size.x3min;
    Real lxmax3 = pmbp->pmesh->mesh_size.x3max;
    Real z_width = psn_ti->z_width; // parameter for window function to be applied
    if (global_variable::my_rank == 0) std::cout << "Now calculating total initial cooling rate" << std::endl;

    bool thot_only = psn_ti->equ_thot_only;
    Real tfloor = eos.tfloor;
    Real T_hot = psn_ti->T_hot;

    seed_perturb += global_variable::my_rank;
    // Now calculate total cooling rate using a global sum
    Kokkos::parallel_reduce("PgenTotCoolRate", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &totcoolrate_, Real &totvol_,
     Real &totcoolrate_inn_, Real &totvol_inn_, Real &totmass_inn_) {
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
      // Real pres_z = pres_0 * exp (-x3v/H);
      if(sigma_perturb > FLT_MIN){
        int64_t seed_perturb_loc = seed_perturb*nmb1-m;
        rho_z *= (1.0 +  sigma_perturb * RanGaussian((int64_t*)(&seed_perturb_loc)));
      } 
      // Real temp_z = pres_z/rho_z; // In code units
      // Real temp_cgs_z = temp_z * temp_unit;
      //use temperature in cgs unit
      Real lambda_cooling = ISMCoolFn(temp_cgs, T_floor_cool_cgs)/cooling_unit;
      // lambda_cooling *= exp(-1.0e1*pow(tfloor/temp_0,4.0));
      // if (thot_only) lambda_cooling *= exp(-1.0e1*pow(T_hot/temp_0,4.0));
      Real gamma_heating = heating_rate/heating_unit;
      Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
      totvol_ += dvol;

      // Apply a window function on the heating and cooling when outside the central cube
      Real window_z = 1.0;
      if(fabs(x3v) > z_lim){
        Real abs_z = (fabs(x3v)/z_lim -1.0)/(z_width/(lxmax3-lxmin3));
        window_z = exp(-abs_z * abs_z);
      }
      else{
        totvol_inn_ += dvol;
        totmass_inn_ += rho_z*dvol;
        totcoolrate_inn_ += dvol * rho_z * (rho_z * window_z*lambda_cooling - gamma_heating);
      }
      // We only compensate for cooling inside +-z_lim
      // Note that this implementation is only valid for an initial isothermal atmosphere, 
      // For non-isothermal initial conditions, we would have to update temp_cgs for each z-slice
      totcoolrate_ += dvol * rho_z * (rho_z * window_z*lambda_cooling - gamma_heating);
    }, Kokkos::Sum<Real>(totcoolrate),
       Kokkos::Sum<Real>(totvol), 
       Kokkos::Sum<Real>(totcoolrate_inn), 
       Kokkos::Sum<Real>(totvol_inn), 
       Kokkos::Sum<Real>(totmass_inn));

#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &totcoolrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &totcoolrate_inn, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &totvol, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &totvol_inn, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &totmass_inn, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif 
    psn_ti->hrate_sn = psn_ti->hc_ratio * totcoolrate;
    psn_ti->max_equ_heat_rate = equ_ceiling_factor * totcoolrate / totvol;
    // Store the net cooling rate inside the inner zone
    psn_ti->q_cool_tot_target_inn = totcoolrate_inn; // Let's target to match the initial cooling rate (if use_mass_increase_cool is true)
    psn_ti->m_tot_target_inn = totmass_inn; // Let's target to keep the inner mass constant (if use_mass_increase_mdot is true)

    // For stellar mass loss
    // Expected number of supernovae - to use as lambda for Poisson distribution
    Real n_sn_rate = psn_ti->hrate_sn/psn_ti->e_sn;
    // Calculate mass and energy addition due to mass loss from evolved stars 
    // based on eq 2 in Voit et al 2015 and Scannapieco & Bildsten 2005
    psn_ti->mdot_stellar = psn_ti->mdot_stellar_norm*pmbp->punit->msun()*n_sn_rate;
    psn_ti->edot_stellar = (3.0/2.0)*psn_ti->mdot_stellar*SQR(psn_ti->sig_v_stellar);
    if (psn_ti->scale_edot_stellar) {
      Real edot_stellar_orig = psn_ti->edot_stellar;
      Real mdot_stellar_orig = psn_ti->mdot_stellar;
      psn_ti->edot_stellar = psn_ti->hrate_sn;
      Real rescale_factor = psn_ti->edot_stellar/edot_stellar_orig;
      Real sig_v_stellar_rescaled = psn_ti->sig_v_stellar*sqrt(rescale_factor);
    if (global_variable::my_rank == 0) std::cout << "sig_v_stellar rescaled (km/s) = " << sig_v_stellar_rescaled/pmbp->punit->km_s() << std::endl;
      // psn_ti->mdot_stellar = (psn_ti->edot_stellar/edot_stellar_orig) * mdot_stellar_orig; // Here we assume that mdot is scaled and not sigv
      // if we do not change mdot_stellar, we assume that the stellar velocity dispersion is larger
    }


    if (global_variable::my_rank == 0) std::cout << "cooling rate = " << totcoolrate << ", heating rate = " << psn_ti->hrate_sn << std::endl;
    if (global_variable::my_rank == 0) std::cout << "n_sn_per_myr = " << n_sn_rate*pmbp->punit->myr() << std::endl;
    if (global_variable::my_rank == 0) std::cout << "mdot_stellar (Msol/Myr) = " << psn_ti->mdot_stellar/pmbp->punit->msun()*pmbp->punit->myr() << ", edot_stellar (1e51/Myr) = " << psn_ti->edot_stellar/psn_ti->e_sn*pmbp->punit->myr() << std::endl;

    if (restart) return;

    // In this pgen we'll add a supernova at the center of the box at t=0

    Real totvol_sn = 0.0;
    Real r_sn = psn_ti->r_sn;
    Real m_sn = psn_ti->m_sn;
    Real e_sn = psn_ti->e_sn;
    Real use_e = eos.use_e;
    auto &mesh_bcs_ = pmbp->pmesh->mesh_bcs;
    auto &mesh_size_ = pmbp->pmesh->mesh_size;
    DualArray1D<Real> xcenter_sn_;   // array for x-center of supernovae
    // Allocate memory to xcenter_sn_
    Kokkos::realloc(xcenter_sn_, 3);
    
    xcenter_sn_.h_view(0) = 0.5*(lxmax1-lxmin1)+lxmin1;
    xcenter_sn_.h_view(1) = 0.5*(lxmax2-lxmin2)+lxmin2;
    xcenter_sn_.h_view(1) = 0.5*(lxmax2-lxmin2)+lxmin2;
    xcenter_sn_.template modify<HostMemSpace>();
    xcenter_sn_.template sync<DevExeSpace>();
    Kokkos::parallel_reduce("PgenTotCoolRate", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &totvol_sn_) {
      // compute n,k,j,i indices of thread
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;

      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real x1v = CellCenterX(i-is, nx1, x1min, x1max);

      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real x2v = CellCenterX(j-js, nx2, x2min, x2max);

      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
      Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

      // check if cell is within r_sn of the SN
      Real del_x1 = fabs(x1v-xcenter_sn_.d_view(0));
      Real del_x2 = fabs(x2v-xcenter_sn_.d_view(1));
      Real del_x3 = fabs(x3v-xcenter_sn_.d_view(2));

      if (mesh_bcs_[BoundaryFace::inner_x1] == BoundaryFlag::periodic){
        Real l1 = mesh_size_.x1max - mesh_size_.x1min;
        del_x1 = fmin(del_x1, fabs(x1v-xcenter_sn_.d_view(0)-l1));
        del_x1 = fmin(del_x1, fabs(x1v-xcenter_sn_.d_view(0)+l1));
      }

      if (mesh_bcs_[BoundaryFace::inner_x2] == BoundaryFlag::periodic){
        Real l2 = mesh_size_.x2max - mesh_size_.x2min;
        del_x2 = fmin(del_x2, fabs(x2v-xcenter_sn_.d_view(1)-l2));
        del_x2 = fmin(del_x2, fabs(x2v-xcenter_sn_.d_view(1)+l2));
      }

      if (mesh_bcs_[BoundaryFace::inner_x3] == BoundaryFlag::periodic){
        Real l3 = mesh_size_.x3max - mesh_size_.x3min;
        del_x3 = fmin(del_x3, fabs(x3v-xcenter_sn_.d_view(2)-l3));
        del_x3 = fmin(del_x3, fabs(x3v-xcenter_sn_.d_view(2)+l3));
      }

      Real rad = sqrt(SQR(del_x1) + SQR(del_x2) + SQR(del_x3));


      if(fabs(rad) <= r_sn){
        totvol_sn_ += dvol;
      }
    }, Kokkos::Sum<Real>(totvol_sn));

#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &totvol_sn, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif 

    // Set initial conditions
    par_for("pgen_sn_ti", DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {

      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      Real x1v = CellCenterX(i-is, nx1, x1min, x1max);

      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      Real x2v = CellCenterX(j-js, nx2, x2min, x2max);

      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);

      u0(m,IDN,k,j,i) = rho_0 * exp (-x3v/H);
      if(sigma_perturb > FLT_MIN){
        int64_t seed_perturb_loc = seed_perturb*nmb1-m;
        u0(m,IDN,k,j,i) *= (1.0 +  sigma_perturb * RanGaussian((int64_t*)(&seed_perturb_loc)));
      } 
      u0(m,IM1,k,j,i) = 0.0;
      u0(m,IM2,k,j,i) = 0.0;
      u0(m,IM3,k,j,i) = 0.0;
      if (eos.is_ideal) {
        u0(m,IEN,k,j,i) = pres_0/gm1 * exp (-x3v/H);
      }
      // add passive scalars
      for (int n=nfluid; n<(nfluid+nscalars); ++n) {
        u0(m,n,k,j,i) = 0.0;
      }

      // Add supernovae at the center of the box
      

      Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

      // check if cell is within r_sn of the SN
      Real del_x1 = fabs(x1v-xcenter_sn_.d_view(0));
      Real del_x2 = fabs(x2v-xcenter_sn_.d_view(1));
      Real del_x3 = fabs(x3v-xcenter_sn_.d_view(2));

      if (mesh_bcs_[BoundaryFace::inner_x1] == BoundaryFlag::periodic){
        Real l1 = mesh_size_.x1max - mesh_size_.x1min;
        del_x1 = fmin(del_x1, fabs(x1v-xcenter_sn_.d_view(0)-l1));
        del_x1 = fmin(del_x1, fabs(x1v-xcenter_sn_.d_view(0)+l1));
      }

      if (mesh_bcs_[BoundaryFace::inner_x2] == BoundaryFlag::periodic){
        Real l2 = mesh_size_.x2max - mesh_size_.x2min;
        del_x2 = fmin(del_x2, fabs(x2v-xcenter_sn_.d_view(1)-l2));
        del_x2 = fmin(del_x2, fabs(x2v-xcenter_sn_.d_view(1)+l2));
      }

      if (mesh_bcs_[BoundaryFace::inner_x3] == BoundaryFlag::periodic){
        Real l3 = mesh_size_.x3max - mesh_size_.x3min;
        del_x3 = fmin(del_x3, fabs(x3v-xcenter_sn_.d_view(2)-l3));
        del_x3 = fmin(del_x3, fabs(x3v-xcenter_sn_.d_view(2)+l3));
      }

      Real rad = sqrt(SQR(del_x1) + SQR(del_x2) + SQR(del_x3));


      if(rad<r_sn) {
        Real dmass_inj_per_cell = m_sn /totvol_sn;
        Real deint_inj_per_cell = e_sn /totvol_sn;
        Real dtracer_inj_per_cell = dmass_inj_per_cell;
        Real dens = w0(m,IDN,k,j,i);
        Real ekin = w0(m,IDN,k,j,i) * (SQR(w0(m,IVX,k,j,i))+SQR(w0(m,IVY,k,j,i))+SQR(w0(m,IVZ,k,j,i)));
        Real temp, eint;
        if (use_e) {
          eint = w0(m,IEN,k,j,i);
          temp = eint*gm1/dens;
        }
        else {
          temp = w0(m,ITM,k,j,i);
          eint = temp*dens/gm1;
        }
        Real etot = ekin+eint;

        u0(m,IDN,k,j,i) += dmass_inj_per_cell;
        u0(m,IEN,k,j,i) += deint_inj_per_cell;
        if(nscalars>0){
          u0(m,nfluid,k,j,i) += dtracer_inj_per_cell;
        }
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
//----------------------------------------------------------------------------------------
//! \fn StratCoolTimeStep
//! \brief Sets the time step for cooling, uses window function beyond the analysis domain

void StratCoolTimeStep(Mesh *pm){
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

  const auto &w0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;
  const EOS_Data &eos_data = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->peos->eos_data : pmbp->phydro->peos->eos_data;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real heating_rate = psn_ti->hrate_euv;
  Real temp_unit = pmbp->punit->temperature_cgs();
  Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                /pmbp->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit/n_unit;
  Real heating_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit;

  Real lxmin3 = pm->mesh_size.x3min;
  Real lxmax3 = pm->mesh_size.x3max;
  Real z_width = psn_ti->z_width; // parameter for window function to be applied
  Real z_lim = psn_ti->z_lim; // parameter for window function to be applied
  Real cool_subfactor = psn_ti->cool_subfac; // ratio between cooling time and dt used for time stepping

  Real T_floor_cool_cgs = psn_ti->T_floor_cool*temp_unit;

  // For applying density ceiling
  bool use_dens_ceiling = psn_ti->use_dens_ceiling;
  Real dens_ceiling = psn_ti->dens_ceiling;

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

    Real lambda_cooling = ISMCoolFn(temp, T_floor_cool_cgs)/cooling_unit;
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

    if(use_dens_ceiling && (w0(m,IDN,k,j,i) > dens_ceiling)) cooling_heating = FLT_MIN;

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

  MeshBlockPack *pmbp = pm->pmb_pack;
  const auto &w0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;
  auto &u0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
  const EOS_Data &eos_data = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->peos->eos_data : pmbp->phydro->peos->eos_data;

  if (psn_ti->cool_subc) {
    AddISMCooling(pm,bdt,u0,w0,eos_data);
  }
  // if(global_variable::my_rank == 0) std::cout << "AddSNHeating" << std::endl;

  AddSNHeating(pm,bdt,u0,w0,eos_data);
  if (psn_ti->use_stellar_mass_loss) {
    AddStellarMdot(pm,bdt,u0,w0,eos_data);
  }
  if (psn_ti->use_equ_heating){
    AddEquHeating(pm,bdt,u0,w0,eos_data);
  }   
  if (psn_ti->use_mass_increase_cool || psn_ti->use_mass_increase_mdot) {
    AddMass(pm,bdt,u0,w0,eos_data);
  }
  if (psn_ti->use_temp_ceiling) ApplyTempCeiling(pm,bdt,u0,w0,eos_data);
  return;
}


//----------------------------------------------------------------------------------------
//! \fn UserZBoundaryConditions
//  \brief Sets boundary condition on surfaces of computational domain
// For this problem we shall set density and pressure to be constant along z boundaries
// For velocities and magnetic fields, we shall use diode boundary conditions
void UserZBoundaryConditions(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;

  Real T_hot = psn_ti->T_hot;

  // int &is = indcs.is;  int &ie  = indcs.ie;
  // int &js = indcs.js;  int &je  = indcs.je;

  auto &mb_bcs = pmbp->pmb->mb_bcs;
  auto &size = pmbp->pmb->mb_size;

  bool use_const_BC_low = psn_ti->use_const_BC_low;
  bool use_const_BC_upp = psn_ti->use_const_BC_upp;

  bool use_dens_ceiling = psn_ti->use_dens_ceiling;
  Real dens_ceiling = psn_ti->dens_ceiling;

  // Select either Hydro or MHD
  auto u0_ = (pmbp->pmhd != nullptr) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
  auto w0_ = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;
  int nmb = pmbp->nmb_thispack;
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
  if (pmbp->phydro != nullptr) {
    pmbp->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ks-ng,ks);
    pmbp->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ke,ke+ng);
  } else if (pmbp->pmhd != nullptr) {
    auto &b0 = pmbp->pmhd->b0;
    auto &bcc = pmbp->pmhd->bcc0;
    pmbp->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),0,(n2-1),ks-ng,ks);
    pmbp->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),0,(n2-1),ke,ke+ng);
  }
  else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
        << "Should be either hydro or MHD setup" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // Get rho0, P0 and H0
  // This needs to be changed for a MHD setup
  EOS_Data &eos = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->peos->eos_data : pmbp->phydro->peos->eos_data; 
  auto gm1 = eos.gamma - 1.0;
  Real use_e = eos.use_e;
  auto H=psn_ti->H;
  auto rho_0=psn_ti->rho0;
  auto pres_0=psn_ti->pres0;

  // Floor values
  Real dfloor = eos.dfloor;
  Real tfloor = eos.tfloor;
  Real efloor = eos.pfloor/gm1;
  Real T_floor_cool = psn_ti->T_floor_cool;
  Real g = psn_ti->grav_acc;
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

          if ((dens >= 0.9999 * dens_ceiling || temp <= 1.0001 * T_floor_cool || use_const_BC_low) && ncycle > 1) {
          // if ((min_dens >= 0.9999 * dens_ceiling || max_temp <= 1.0001 * T_floor_cool) && ncycle > 1) {
            w0_(m,n,ks-k-1,j,i) = fmin(0.0,w0_(m,n,ks,j,i)); 
            // printf("Density ceiling diode activated, min_dens = %.6f, dens_ceiling=%.6f\n", dens, dens_ceiling);
            // printf("Temperature floor diode activated, max_temp = %.6f, temp_floor=%.6f\n", temp, T_floor_cool);
          }
          // else if (temp < T_hot && dens >= 10.*rho_0) w0_(m,n,ks-k-1,j,i) = fmin(0.0,w0_(m,n,ks,j,i));  
          else w0_(m,n,ks-k-1,j,i) = 0.0;
        } 
        else if (n == (IDN)){
          if(use_const_BC_low){
            // Constant density throughout the simulation
            w0_(m,n,ks-k-1,j,i) = rho_0 * exp (-x3v/H);
          }
          else{
            // This one maintains HSE equilibrium and copies the temperature to the boundary cell
            w0_(m,n,ks-k-1,j,i) = fmax(Rho_boundary, dfloor);
          } 
          // if (w0_(m,n,ks-k-1,j,i) == dfloor) printf("Warning, density floor implemented at inner x3.\n");
        }
        else if (n == (IEN)){
          if(use_const_BC_low){
            // This one maintains constant pressure throughout the simulation
            w0_(m,n,ks-k-1,j,i) = pres_0 * exp (-x3v/H) /gm1 ;
          }
          else{
            // This one maintains HSE equilibrium and copies the temperature to the boundary cell
            w0_(m,n,ks-k-1,j,i) = fmax(P_boundary / gm1, efloor);
          }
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
          if(use_const_BC_upp){
            w0_(m,n,ke+k+1,j,i) = rho_0 * exp (-x3v/H);
          }
          else{
            w0_(m,n,ke+k+1,j,i) = fmax(Rho_boundary, dfloor);
          }
          // if (w0_(m,n,ke+k+1,j,i) == dfloor) printf("Warning, density floor implemented at outer x3.\n");
        }
        else if (n == (IEN)){
          if(use_const_BC_upp){
            w0_(m,n,ke+k+1,j,i) = pres_0 * exp (-x3v/H) /gm1 ;
          }
          else{
            w0_(m,n,ke+k+1,j,i) = fmax(P_boundary / gm1, efloor);
          }
          // if (w0_(m,n,ke+k+1,j,i) == efloor) printf("Warning, pressure floor implemented at outer x3.\n");
        }
        else if (n==(IVZ) && use_const_BC_upp && ncycle > 1){
          w0_(m,n,ke+k+1,j,i) = fmax(0.0,w0_(m,n,ke,j,i)); // Use diode at upper boundary if we want constant boundary conditions
        } 
        else {
          w0_(m,n,ke+k+1,j,i) = w0_(m,n,ke,j,i);
        }
      }
    }
  });

  // Set x3-BCs on b0 and bcc0 if Meshblock face is at the edge of computational domain
  if (pmbp->pmhd != nullptr) {
    auto &b0 = pmbp->pmhd->b0;
    auto &bcc_ = pmbp->pmhd->bcc0;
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
  if (pmbp->phydro != nullptr) {
    pmbp->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ks-ng,ks-1);
    pmbp->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ke+1,ke+ng);
  } else if (pmbp->pmhd != nullptr) {
    auto &bcc0_ = pmbp->pmhd->bcc0;
    pmbp->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),0,(n2-1),ks-ng,ks-1);
    pmbp->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),0,(n2-1),ke+1,ke+ng);
  }

  return;
}
//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::AddISMCooling()
//! \brief Add explict ISM cooling and heating source terms in the energy equations.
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
  auto &size = pmbp->pmb->mb_size;
  Real beta = bdt/pm->dt;
  Real cfl_no = pm->cfl_no;
  auto &eos = eos_data;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real heating_rate = psn_ti->hrate_euv;
  Real temp_unit = pmbp->punit->temperature_cgs();
  Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                /pmbp->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit/n_unit;
  Real heating_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()/n_unit;


  Real lxmin3 = pm->mesh_size.x3min;
  Real lxmax3 = pm->mesh_size.x3max;
  Real z_width = psn_ti->z_width; // parameter for window function to be applied
  Real z_lim = psn_ti->z_lim; // parameter for window function to be applied

  // For applying density ceiling
  bool use_dens_ceiling = psn_ti->use_dens_ceiling;
  Real dens_ceiling = psn_ti->dens_ceiling;

  Real T_floor_cool_cgs = psn_ti->T_floor_cool*temp_unit;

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
      Real lambda_cooling = ISMCoolFn(temp*temp_unit, T_floor_cool_cgs)/cooling_unit;
      Real cooling_heating =  window_z * dens * (dens * lambda_cooling - gamma_heating);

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
    if (psn_ti->ndiag>0 && pm->ncycle % psn_ti->ndiag == 0) {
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
  Real T_ceiling_ = psn_ti->T_ceiling;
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
    if (psn_ti->ndiag>0 && pm->ncycle % psn_ti->ndiag == 0) {
      if (nceiling_count >0) {
        std::cout << " Temperature ceiling implementation is active." << std::endl;
        std::cout << " nceiling_count=" << nceiling_count << std::endl;
      }
    }
  }
  return;
}




//----------------------------------------------------------------------------------------
//! \fn UserHistOutput
//! \brief Sets user-defined history output

void UserHistOutput(HistoryData *pdata, Mesh *pm) {
  int nuser = 10;
  pdata->nhist = nuser;
    // std::cout << "nhist = " << pdata->nhist << std::endl;
  if (pdata->nhist > NHISTORY_VARIABLES) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "User history function specified pdata->nhist larger than"
              << " NHISTORY_VARIABLES" << std::endl;
    exit(EXIT_FAILURE);
  }
  pdata->label[0] = "Mass_inn";
  pdata->label[1] = "Etot_inn ";
  pdata->label[2] = "Coolr_inn ";
  pdata->label[3] = "Mdot_out ";
  pdata->label[4] = "Edot_out ";
  pdata->label[5] = "Mdot_sn_inn ";
  pdata->label[6] = "Heatr_sn_inn ";
  pdata->label[7] = "Edot_equ_inn ";
  pdata->label[8] = "Mdot_massadd_inn ";
  pdata->label[9] = "Edot_massadd_inn ";
  MeshBlockPack *pmbp = pm->pmb_pack;
  const EOS_Data &eos = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->peos->eos_data : pmbp->phydro->peos->eos_data;
  Real use_e = eos.use_e;
  Real gm1 = eos.gamma - 1.0;
  Real gamma = eos.gamma;

  int &nscalars = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->nscalars : pmbp->phydro->nscalars;
  int &nfluid = (pmbp->pmhd != nullptr) ? pmbp->pmhd->nmhd : pmbp->phydro->nhydro;

  // capture class variables for kernel  
  auto &w0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;
  // auto &u0_ = (pmbp->pmhd != nullptr) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
  auto &size = pmbp->pmb->mb_size;

  // loop over all MeshBlocks in this pack
  auto &indcs = pmbp->pmesh->mb_indcs;
  int is = indcs.is; int nx1 = indcs.nx1;
  int js = indcs.js; int nx2 = indcs.nx2;
  int ks = indcs.ks; int nx3 = indcs.nx3;
  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  array_sum::GlobalSum sum_this_mb;
  // store data into hdata array
  for (int n=0; n<NREDUCTION_VARIABLES; ++n) {
    sum_this_mb.the_array[n] = 0.0;
  }
  Real z_lim   = psn_ti->z_lim; // parameter for window function to be applied
  Real z_width = psn_ti->z_width; // parameter for window function to be applied
  int n_slabs  = psn_ti->n_slabs; // number of slabs into which SN will be distributed 

  Real heating_rate = 0.0; // Variable to store heating rate due to SN injection

  // Calculate SN heating rate
  // First we loop over slabs along the z axis
  Real lxmax3 = pm->mesh_size.x3max;
  Real lxmin3 = pm->mesh_size.x3min;

  // The history variables are added undergo an MPI_Reduce before writing the output. 
  // Since we have already reduced the following variables, we shall only store them in the master processor.

  // For calculating the cooling rate
  Real temp_unit = pmbp->punit->temperature_cgs();
  Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                /pmbp->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit/n_unit;
  Real T_floor_cool_cgs = psn_ti->T_floor_cool*temp_unit;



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

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    int nx3 = indcs.nx3;
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
    Real dz = size.d_view(m).dx3;
    Real dA = size.d_view(m).dx1*size.d_view(m).dx2; 

    Real dens = w0(m,IDN,k,j,i);
    Real velz = w0(m,IVZ,k,j,i);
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
    Real ekin = w0(m,IDN,k,j,i) * (SQR(w0(m,IVX,k,j,i))+SQR(w0(m,IVY,k,j,i))+SQR(w0(m,IVZ,k,j,i)));
    Real etot = eint+ekin;
    Real work = (gamma-1.0)*eint;

    // To calculate cooling rate
    Real lambda_cooling = ISMCoolFn(temp*temp_unit, T_floor_cool_cgs)/cooling_unit;
    Real cooling_rate =  dens * dens * lambda_cooling;


    // Hydro/MHD conserved variables:
    array_sum::GlobalSum hvars;
    if(fabs(x3v) <= z_lim){
      hvars.the_array[0] = dens*vol;
      hvars.the_array[1] = etot*vol;
      hvars.the_array[2] = cooling_rate*vol;
      // Now calculate the mass and energy fluxes
      if((x3v>0 && x3v+dz>z_lim)){
        hvars.the_array[3] = dens*dA*velz; // dmassout
        hvars.the_array[4] = (etot+work)*dA*velz; // detotout
      }
      else if(x3v<0 && fabs(x3v-dz)>z_lim){
        hvars.the_array[3] = -dens*dA*velz; // dmassout
        hvars.the_array[4] = -(etot+work)*dA*velz; // detotout
      }
    }

    // fill rest of the_array with zeros, if nhist < NHISTORY_VARIABLES
    for (int n=nuser; n<NREDUCTION_VARIABLES; ++n) {
      hvars.the_array[n] = 0.0;
    }

    // sum into parallel reduce
    mb_sum += hvars;
  }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb));

  // store data into hdata array
  for (int n=0; n<5; ++n) {
    pdata->hdata[n] = sum_this_mb.the_array[n];
  }

  if (global_variable::my_rank == 0){
    Real mdot_sn = 0.0;
    mdot_sn = psn_ti->tot_n_sn_inn*psn_ti->m_sn/pm->dt;
    Real heat_rate_sn = psn_ti->tot_n_sn_inn*psn_ti->e_sn/pm->dt;
    pdata->hdata[5] = mdot_sn;
    pdata->hdata[6] = heat_rate_sn;

    if(psn_ti->use_equ_heating) pdata->hdata[7] = psn_ti->edot_inn_equheat;
    else pdata->hdata[7] = 0.0;

    if(psn_ti->use_mass_increase_cool || psn_ti->use_mass_increase_mdot){
      pdata->hdata[8] = psn_ti->mdot_inn_massadd;
      pdata->hdata[9] = psn_ti->edot_inn_massadd;
    }
    else{
      pdata->hdata[8] = 0.0;
      pdata->hdata[9] = 0.0;
    }
  }
  else{
    for (int index=5; index<nuser; index++) pdata->hdata[index] = 0.0;
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::AddSNHeating()
//! \brief Add SN heating source terms using randomly generated injection points.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddSNHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0, 
                const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  auto pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  int &nmb = pmbp->nmb_thispack;
  Real use_e = eos_data.use_e;
  Real gm1 = eos_data.gamma - 1.0;
  int is = indcs.is, ie = indcs.ie, nx1 = indcs.nx1;
  int js = indcs.js, je = indcs.je, nx2 = indcs.nx2;
  int ks = indcs.ks, ke = indcs.ke, nx3 = indcs.nx3;

  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;

  Real z_lim   = psn_ti->z_lim; // parameter for window function to be applied
  Real z_width = psn_ti->z_width; // parameter for window function to be applied
  int n_slabs  = psn_ti->n_slabs; // number of slabs into which SN will be distributed 

  Real H_sn    = psn_ti->H_sn;    // scale height of SN distribution function

  // If we are using RK3 or similar methods, then we only  inject a 
  // beta fraction of the mass or energy in the sub-time steps.
  Real beta = bdt/pm->dt;


  // std::string OutputFilename = "";

  //The next few lines are similar to the blast wave problem generator
  DualArray1D<Real> xcenter_sn;   // array for x-center of supernovae
  // Allocate memory to xcenter_sn_
  Kokkos::realloc(xcenter_sn, 3);

  // Get the extent of the boxes

  Real lxmax1 = pm->mesh_size.x1max;
  Real lxmin1 = pm->mesh_size.x1min;
  Real lxmax2 = pm->mesh_size.x2max;
  Real lxmin2 = pm->mesh_size.x2min;
  Real lxmax3 = pm->mesh_size.x3max;
  Real lxmin3 = pm->mesh_size.x3min;

  // Total number of supernovae injected in a time-step
  psn_ti->tot_n_sn_inn = 0;
  int tot_sn = 0; // local variable to store total number of supernovae injected in this time step
  int tot_sn_inn = 0; // local variable to store total number of supernovae injected in this time step in the inner cube

  // First we loop over slabs along the z axis
  for(int i_slab = 0; i_slab < n_slabs; i_slab ++){
    // Apply a window function on the heating and cooling when outside the central cube
    Real window_z = 1.0;
    Real x3_slab = lxmin3 + (lxmax3-lxmin3) * (float(i_slab)+0.5)/float(n_slabs);
    Real lslabmin3 = lxmin3 + (lxmax3-lxmin3) * float(i_slab)/float(n_slabs); 
    Real lslabmax3 = lxmin3 + (lxmax3-lxmin3) * float(i_slab+1.0)/float(n_slabs);
    
    if(fabs(x3_slab) > z_lim){
      Real abs_z = (fabs(x3_slab)/z_lim -1.0)/(z_width/(lxmax3-lxmin3));
      window_z = exp(-abs_z*abs_z);
    }
    // Now apply the exponential distribution of the SN with appropriate normalisation factors
    // Also include the window funciton in this normalisation
    Real slab_normalisation = (exp(-lslabmin3/H_sn)-exp(-lslabmax3/H_sn))/
                        (exp(z_lim/H_sn)-exp(-z_lim/H_sn)) * window_z;

    // Expected number of supernovae - to use as lambda for Poisson distribution
    Real expmean_n_sn = psn_ti->hrate_sn/psn_ti->e_sn * pm->dt * slab_normalisation;
    int64_t seed_sn_ = (-pm->ncycle-1)*n_slabs - i_slab;
    std::default_random_engine generator;
    generator.seed(seed_sn_);
    std::poisson_distribution<int> distribution(expmean_n_sn); 
    
    int n_sn = fmin(distribution(generator), psn_ti->max_n_sn);
    tot_sn += n_sn;
    if(fabs(x3_slab) <= z_lim) tot_sn_inn += n_sn;
    psn_ti->n_sn_arr.h_view[i_slab] = n_sn;

    // std::cout << "n_sn = " << n_sn << std::endl;

    if(n_sn>0 && pm->ncycle>0){

      // if(global_variable::my_rank == 0 && bdt==pm->dt) std::cout << "n_sn " << n_sn << " exp sn rate " << psn_ti->hrate_sn/psn_ti->e_sn << " expmean_n_sn in this time step " << expmean_n_sn << std::endl;
      if(global_variable::my_rank == 0 && beta > 0.99) std::cout << "i_slab " << i_slab << " n_sn " << n_sn << std::endl;
      // if(bdt==pm->dt) std::cout << "Memory allocated to SN locations." << std::endl;

      // first generate co-ordinates for each supernova to be injected

      // Initialise the location of SN injection points

      // We shall generate the x1, x2 and x3 center of the supernovae using 
      // the uniform random number generator 

      
      auto xcenter_sn_ = xcenter_sn;
      for(int i_sn = 0; i_sn < n_sn; i_sn ++)
      {
        Real xrand_array[3];
        if (global_variable::my_rank == 0){
          for (int dirn = 0; dirn < 3; dirn++){
            xrand_array[dirn] = Ran2((int64_t*)&seed_sn_);
            // xrand_array[dirn] = 0.0; // This is just for the test case
          }
        }
  #if MPI_PARALLEL_ENABLED
        MPI_Bcast(xrand_array, 3, MPI_ATHENA_REAL, 0, MPI_COMM_WORLD);
  #endif
        xcenter_sn_.h_view(0) = xrand_array[0]*(lxmax1-lxmin1)+lxmin1;
        xcenter_sn_.h_view(1) = xrand_array[1]*(lxmax2-lxmin2)+lxmin2;
        // xrand_array has a normal distribution, but we want SN to be 
        // distributed according to an exponential function within the
        // the slab so we make the following modifications
        Real x3rand_slabmin = exp(-lslabmax3/H_sn);
        Real x3rand_slabmax = exp(-lslabmin3/H_sn);
        Real x3_rand = xrand_array[2] * (x3rand_slabmax - x3rand_slabmin) + x3rand_slabmin;
        xcenter_sn_.h_view(2) = -H_sn*log(x3_rand);
      // Write SN locations into this data file
        if (global_variable::my_rank == 0 && beta>0.99) {
          std :: cout << std::scientific << "xcenter_sn, " << pm->time << ", " << xcenter_sn_.h_view(0) << ", " << xcenter_sn_.h_view(1) << ", " << xcenter_sn_.h_view(2) <<"\n";
        }
        xcenter_sn_.template modify<HostMemSpace>();
        xcenter_sn_.template sync<DevExeSpace>();
        // std::cout << "random locations of supernovae generated" << std::endl;

        auto r_sn = psn_ti->r_sn;
        // std::cout << "beta " << beta << std::endl;
        auto m_sn = psn_ti->m_sn*beta;
        auto e_sn = psn_ti->e_sn*beta;

        auto &mesh_bcs_ = pm->mesh_bcs;
        auto &mesh_size_ = pm->mesh_size;

        Real totvol = 0.0; // to store total volume of cells within r_sn
        // Now calculate total volume of cells inside the injection region

        Kokkos::parallel_reduce("SNHeat_totvol",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
        KOKKOS_LAMBDA(const int &idx, Real &totvol_) {
          // compute n,k,j,i indices of thread
          int m = (idx)/nkji;
          int k = (idx - m*nkji)/nji;
          int j = (idx - m*nkji - k*nji)/nx1;
          int i = (idx - m*nkji - k*nji - j*nx1) + is;
          k += ks;
          j += js;

          Real &x1min = size.d_view(m).x1min;
          Real &x1max = size.d_view(m).x1max;
          Real x1v = CellCenterX(i-is, nx1, x1min, x1max);

          Real &x2min = size.d_view(m).x2min;
          Real &x2max = size.d_view(m).x2max;
          Real x2v = CellCenterX(j-js, nx2, x2min, x2max);

          Real &x3min = size.d_view(m).x3min;
          Real &x3max = size.d_view(m).x3max;
          Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);

          auto dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

          // check if cell is within r_sn of the SN
          Real del_x1 = fabs(x1v-xcenter_sn_.d_view(0));
          Real del_x2 = fabs(x2v-xcenter_sn_.d_view(1));
          Real del_x3 = fabs(x3v-xcenter_sn_.d_view(2));

          if (mesh_bcs_[BoundaryFace::inner_x1] == BoundaryFlag::periodic){
            Real l1 = mesh_size_.x1max - mesh_size_.x1min;
            del_x1 = fmin(del_x1, fabs(x1v-xcenter_sn_.d_view(0)-l1));
            del_x1 = fmin(del_x1, fabs(x1v-xcenter_sn_.d_view(0)+l1));
          }

          if (mesh_bcs_[BoundaryFace::inner_x2] == BoundaryFlag::periodic){
            Real l2 = mesh_size_.x2max - mesh_size_.x2min;
            del_x2 = fmin(del_x2, fabs(x2v-xcenter_sn_.d_view(1)-l2));
            del_x2 = fmin(del_x2, fabs(x2v-xcenter_sn_.d_view(1)+l2));
          }

          if (mesh_bcs_[BoundaryFace::inner_x3] == BoundaryFlag::periodic){
            Real l3 = mesh_size_.x3max - mesh_size_.x3min;
            del_x3 = fmin(del_x3, fabs(x3v-xcenter_sn_.d_view(2)-l3));
            del_x3 = fmin(del_x3, fabs(x3v-xcenter_sn_.d_view(2)+l3));
          }

          Real rad = sqrt(SQR(del_x1) + SQR(del_x2) + SQR(del_x3));

          if(rad<r_sn) totvol_ = totvol_+dvol;

        }, Kokkos::Sum<Real>(totvol));

      #if MPI_PARALLEL_ENABLED
        MPI_Allreduce(MPI_IN_PLACE, &totvol, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
      #endif

        // auto dvol_ = size.d_view(0).dx1*size.d_view(0).dx2*size.d_view(0).dx3;

        par_for("sn_inj_rad",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
        KOKKOS_LAMBDA(int m,int k,int j,int i) {

          Real &x1min = size.d_view(m).x1min;
          Real &x1max = size.d_view(m).x1max;
          Real x1v = CellCenterX(i-is, nx1, x1min, x1max);

          Real &x2min = size.d_view(m).x2min;
          Real &x2max = size.d_view(m).x2max;
          Real x2v = CellCenterX(j-js, nx2, x2min, x2max);

          Real &x3min = size.d_view(m).x3min;
          Real &x3max = size.d_view(m).x3max;
          Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);

          Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

          // check if cell is within r_sn of the SN

          Real del_x1 = fabs(x1v-xcenter_sn_.d_view(0));
          Real del_x2 = fabs(x2v-xcenter_sn_.d_view(1));
          Real del_x3 = fabs(x3v-xcenter_sn_.d_view(2));

          if (mesh_bcs_[BoundaryFace::inner_x1] == BoundaryFlag::periodic){
            Real l1 = mesh_size_.x1max - mesh_size_.x1min;
            del_x1 = fmin(del_x1, fabs(x1v-xcenter_sn_.d_view(0)-l1));
            del_x1 = fmin(del_x1, fabs(x1v-xcenter_sn_.d_view(0)+l1));
          }

          if (mesh_bcs_[BoundaryFace::inner_x2] == BoundaryFlag::periodic){
            Real l2 = mesh_size_.x2max - mesh_size_.x2min;
            del_x2 = fmin(del_x2, fabs(x2v-xcenter_sn_.d_view(1)-l2));
            del_x2 = fmin(del_x2, fabs(x2v-xcenter_sn_.d_view(1)+l2));
          }

          if (mesh_bcs_[BoundaryFace::inner_x3] == BoundaryFlag::periodic){
            Real l3 = mesh_size_.x3max - mesh_size_.x3min;
            del_x3 = fmin(del_x3, fabs(x3v-xcenter_sn_.d_view(2)-l3));
            del_x3 = fmin(del_x3, fabs(x3v-xcenter_sn_.d_view(2)+l3));
          }

          Real rad = sqrt(SQR(del_x1) + SQR(del_x2) + SQR(del_x3));


          if(rad<r_sn) {
            Real dmass_inj_per_cell = m_sn /totvol;
            Real deint_inj_per_cell = e_sn /totvol;
            Real dens = w0(m,IDN,k,j,i);
            Real ekin = w0(m,IDN,k,j,i) * (SQR(w0(m,IVX,k,j,i))+SQR(w0(m,IVY,k,j,i))+SQR(w0(m,IVZ,k,j,i)));
            Real temp, eint;
            if (use_e) {
              eint = w0(m,IEN,k,j,i);
              temp = eint*gm1/dens;
            }
            else {
              temp = w0(m,ITM,k,j,i);
              eint = temp*dens/gm1;
            }
            Real etot = ekin+eint;

            u0(m,IDN,k,j,i) += dmass_inj_per_cell;
            u0(m,IEN,k,j,i) += deint_inj_per_cell;
            // Real detot_per_cell = dmass_inj_per_cell/dens*etot+deint_inj_per_cell;
            // u0(m,IEN,k,j,i) += detot_per_cell;
          }
        });
      } // end loop over n_sn

      // For Momentum correction
      Real momx = 0.;
      Real momy = 0.;
      Real momz = 0.0;
      Real tot_mass = 0.0;

      Kokkos::parallel_reduce("Momentum calculation", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
      KOKKOS_LAMBDA(const int &idx, Real &momx_, Real &momy_, Real &momz_, Real &tot_m) {
        // compute m,k,j,i indices of thread and call function
        int m = (idx)/nkji;
        int k = (idx - m*nkji)/nji;
        int j = (idx - m*nkji - k*nji)/nx1;
        int i = (idx - m*nkji - k*nji - j*nx1) + is;
        k += ks;
        j += js;

        Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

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
        SingleC2P_IdealHyd(u, eos_data, w, dfloor_used, efloor_used, tfloor_used);
        
        momx_ += w.d*w.vx*vol;
        momy_ += w.d*w.vy*vol;
        momz_ += w.d*w.vz*vol;

        tot_m += w.d*vol;

      },Kokkos::Sum<Real>(momx), 
        Kokkos::Sum<Real>(momy), 
        Kokkos::Sum<Real>(momz), 
        Kokkos::Sum<Real>(tot_mass)); 
  #if MPI_PARALLEL_ENABLED
      MPI_Allreduce(MPI_IN_PLACE, &momx, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &momy, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &momz, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &tot_mass, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  #endif
      auto velx_corr = momx/tot_mass;
      auto vely_corr = momy/tot_mass;
      auto velz_corr = momz/tot_mass;

      // if (global_variable::my_rank == 0) {
      //     std::cout << "velx_corr " << velx_corr << std::endl;
      //     std::cout << "vely_corr " << vely_corr << std::endl;
      //     std::cout << "velz_corr " << velz_corr << std::endl;
      //   }

      par_for("Momentum correction",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
      KOKKOS_LAMBDA(int m,int k,int j,int i) {

        Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
        
        u0(m,IM1,k,j,i) -= velx_corr*u0(m,IDN,k,j,i)*vol;
        u0(m,IM2,k,j,i) -= vely_corr*u0(m,IDN,k,j,i)*vol;
        // Do not correct for momentum in the z direction for stratified setup
        // u0(m,IM3,k,j,i) -= velz_corr*u0(m,IDN,k,j,i)*vol;

        // if(m==0 && i==is && j==js && k==ks) printf("velx_corr = %.20f, vely_corr = %.20f, velz_corr = %.20f\n", velx_corr, vely_corr, velz_corr);
      });
      // Close the SN locations output file
      // if (global_variable::my_rank == 0 && beta>0.99) {
      //   OutputFilename="SN_injection_points.data";
      //   std::ofstream Outputfile(OutputFilename.c_str());
      //   Outputfile.close();
      //   Outputfile.clear();
      // }
    } // end if n_sn>0
  } // end loop over slabs

  psn_ti->n_sn_arr.template modify<HostMemSpace>();
  psn_ti->n_sn_arr.template sync<DevExeSpace>();

  if (global_variable::my_rank == 0 && pm->ncycle % psn_ti->ndiag == 0 && beta > 0.99) {
    std::cout << "Total number of supernovae injected in this time step = " << tot_sn << std::endl;
    std::cout << "Total number of supernovae injected in the inner region = " << tot_sn_inn << std::endl;
    std::cout << "SN energy injection rate in this time step = " << tot_sn*psn_ti->e_sn/pm->dt << std::endl;
  }
  psn_ti->tot_n_sn_inn = tot_sn_inn;

  return;
}


//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::AddStellarMdot()
//! \brief Add mass loss due to evolved stars according to the stellar scale-height distribution.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddStellarMdot(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0, 
                const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  auto pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  int &nmb = pmbp->nmb_thispack;
  int is = indcs.is, ie = indcs.ie, nx1 = indcs.nx1;
  int js = indcs.js, je = indcs.je, nx2 = indcs.nx2;
  int ks = indcs.ks, ke = indcs.ke, nx3 = indcs.nx3;

  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;

  Real z_lim   = psn_ti->z_lim; // parameter for window function to be applied
  Real z_width = psn_ti->z_width; // parameter for window function to be applied
  Real H_sn    = psn_ti->H_sn;    // scale height of SN distribution function

  // If we are using RK3 or similar methods, then we only  inject a 
  // beta fraction of the mass or energy in the sub-time steps.
  Real beta = bdt/pm->dt;

  // Get the extent of the boxes

  Real lxmax1 = pm->mesh_size.x1max;
  Real lxmin1 = pm->mesh_size.x1min;
  Real lxmax2 = pm->mesh_size.x2max;
  Real lxmin2 = pm->mesh_size.x2min;
  Real lxmax3 = pm->mesh_size.x3max;
  Real lxmin3 = pm->mesh_size.x3min;

  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;


  Real totvol = z_lim*2.0*(lxmax1-lxmin1)*(lxmax2-lxmin2);
  Real mass_added_per_volume = bdt*psn_ti->mdot_stellar/totvol/(exp(z_lim/H_sn)-exp(-z_lim/H_sn))/H_sn;
  Real etot_added_per_volume = bdt*psn_ti->edot_stellar/totvol/(exp(z_lim/H_sn)-exp(-z_lim/H_sn))/H_sn;

  array_sum::GlobalSum sum_this_mb; // This can take in a maximum of NREDUCTION_VARIABLES (=20) variables
  // store data into hdata array
  for (int n=0; n<NREDUCTION_VARIABLES; ++n) {
    sum_this_mb.the_array[n] = 0.0;
  }

  Kokkos::parallel_reduce("Stellar_Mdot", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum) {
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

    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

    Real dens=1.0, temp = 1.0, eint = 1.0, ekin=1.0; 
    
    dens = w0(m,IDN,k,j,i);
    ekin = w0(m,IDN,k,j,i) * (SQR(w0(m,IVX,k,j,i))+SQR(w0(m,IVY,k,j,i))+SQR(w0(m,IVZ,k,j,i)));
    if (use_e) {
      eint = w0(m,IEN,k,j,i);
      temp = eint*gm1/dens;
    }
    else {
      temp = w0(m,ITM,k,j,i);
      eint = temp*dens/gm1;
    }

    // Apply a window function on the heating and cooling when outside the central cube
    Real window_z = 1.0;
    if(fabs(x3v) > z_lim){
      Real abs_z = (fabs(x3v)/z_lim -1.0)/(z_width/(lxmax3-lxmin3));
      window_z = exp(-abs_z * abs_z);
    }

    Real ddens = mass_added_per_volume * exp(-x3v/H_sn) * window_z;
    // Real detot = etot_added_per_volume * exp(-x3v/H_sn) * window_z + ddens/dens * (ekin+eint); 
    Real detot = etot_added_per_volume * exp(-x3v/H_sn) * window_z;
    // Real dmomx = ddens * w0(m,IVX,k,j,i); 
    // Real dmomy = ddens * w0(m,IVY,k,j,i); 
    // Real dmomz = ddens * w0(m,IVZ,k,j,i); 

    // Now update density, momenta and energy
    u0(m,IDN,k,j,i) += ddens;
    // u0(m,IM1,k,j,i) += dmomx;
    // u0(m,IM2,k,j,i) += dmomy;
    // u0(m,IM3,k,j,i) += dmomz;
    u0(m,IEN,k,j,i) += detot;

    array_sum::GlobalSum hvars;
    hvars.the_array[0] += ddens*vol;
    hvars.the_array[2] += detot*vol;
    if(fabs(x3v)<=z_lim){
      hvars.the_array[1] += ddens*vol;
      hvars.the_array[3] += detot*vol;
    }
    // sum into parallel reduce
    mb_sum += hvars;

  }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb));
  // Can print a statement here if temperature ceiling is applied
  #if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &(sum_this_mb.the_array[0]), 4, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  #endif

  if (global_variable::my_rank == 0 && pm->ncycle % psn_ti->ndiag == 0 && beta > 0.99) {
    std::cout << "stellar mass added =  " << sum_this_mb.the_array[1] << std::endl;
    // std::cout << "mdot_stellar (Msol/Myr) = " << sum_this_mb.the_array[1]/bdt/pmbp->punit->msun()*pmbp->punit->myr() << std::endl;
    std::cout << "stellar etot added =  " << sum_this_mb.the_array[3] << std::endl;
    // std::cout << "edot_stellar (1e51/Myr) = " << sum_this_mb.the_array[3]/bdt/psn_ti->e_sn*pmbp->punit->myr() << std::endl;
  }

  return;
}




//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::AddEquHeating()
//! \brief Add heating source terms in the energy equations.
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
  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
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
  Real T_floor_cool_cgs = psn_ti->T_floor_cool*temp_unit;
  // Real T_floor_cool = psn_ti->T_floor_cool;
  Real beta = bdt/pm->dt; // Ratio between RK time step and code time step

  Real lxmin1 = pm->mesh_size.x1min;
  Real lxmax1 = pm->mesh_size.x1max;
  Real lxmin2 = pm->mesh_size.x2min;
  Real lxmax2 = pm->mesh_size.x2max;
  Real lxmin3 = pm->mesh_size.x3min;
  Real lxmax3 = pm->mesh_size.x3max;

  Real z_lim   = psn_ti->z_lim; // parameter for window function to be applied
  Real z_width = psn_ti->z_width; // parameter for window function to be applied
  int n_slabs  = psn_ti->n_slabs; // number of slabs into which heat will be distributed
  bool thot_only = psn_ti->equ_thot_only; // only balance cooling of gas above thot
  bool const_ratio_equ_heating = psn_ti->const_ratio_equ_heating; // Sets equ_heating to cooling*(1-hc_ratio) after each update 
  bool const_ratio_equ_heating_L0 = psn_ti->const_ratio_equ_heating_L0; // Sets equ_heating to cooling-heating_sn after each update 
  Real T_hot = psn_ti->T_hot; // hot gas temperature threshold
  Real hc_ratio = psn_ti->hc_ratio; // ratio between heating due to SN and net cooling at t=0
  Real q_max = psn_ti->max_equ_heat_rate; // Maximum heating rate per volume

  Real H_sn    = psn_ti->H_sn;    // scale height of SN distribution function
  int max_n_sn = psn_ti->max_n_sn;
  Real e_sn = psn_ti->e_sn;
  Real hrate_sn = psn_ti->hrate_sn;

  // Real rmin_heat = psn_ti->rmin_heat;
  // Real rmax_heat = psn_ti->rmax_heat;
  int weight = psn_ti->heat_weight;
  auto &vol_arr = psn_ti->vol_arr;
  auto &v_arr = psn_ti->v_arr;
  auto &c_arr = psn_ti->c_arr;
  auto &logcoolarr = psn_ti->coolingz_arr;
  Real q_cool_tot = 0.0; // to calculate total cooling rate
  Real q_equ_tot = 0.0; // to calculate total equilibrium heating rate
  Real q_equ_tot_inn = 0.0; // to calculate total equilibrium heating rate inside the inner cube
  Real q_sn_tot = 0.0; // to calculate total supernovae heating rate

  // For calculating the cooling rate at t=0
  Real pres_0 = psn_ti->pres0;
  Real rho_0  = psn_ti->rho0;
  Real H      = psn_ti->H;
  Real n_0 = rho_0*pmbp->punit->density_cgs()/(pmbp->punit->mu()*pmbp->punit->atomic_mass_unit_cgs);
  Real temp_cgs_0 = pres_0*pmbp->punit->pressure_cgs()/(n_0*pmbp->punit->k_boltzmann_cgs);
  if (pm->ncycle % psn_ti->heat_cycle == 0) {

    for ( int i = 0; i < n_slabs; i++ ) {
      v_arr.the_array[i] = 0.0;
      c_arr.the_array[i] = 0.0;
      logcoolarr.h_view(i) = 0.0;
    }

    Real window_z = 1.0;

    Kokkos::parallel_reduce("sum_alongXY",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, array_sn_ti::ZSum &volarr, array_sn_ti::ZSum &varr, array_sn_ti::ZSum &carr) {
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

      int i_slab = (int)((x3v-lxmin3)*n_slabs/(lxmax3-lxmin3));

      Real window_z = 1.0;
      if(fabs(x3v) > z_lim){
        Real abs_z = (fabs(x3v)/z_lim -1.0)/(z_width/(lxmax3-lxmin3));
        window_z = exp(-abs_z * abs_z);
      }
      Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

      // temperature in code unit
      Real w_dens = w0(m,IDN,k,j,i);
      Real w_temp = 1.0;
      Real w_eint = 1.0;
      if (use_e) {
        w_temp = w0(m,IEN,k,j,i)/w_dens*gm1;
        w_eint = w0(m,IEN,k,j,i);
      } else {
        w_temp = w0(m,ITM,k,j,i);
        w_eint = w0(m,ITM,k,j,i)*w_dens/gm1;
      }
      Real u_d = fmax(u0(m,IDN,k,j,i), dfloor);
      Real e_k = 0.5*(SQR(u0(m,IM1,k,j,i))+SQR(u0(m,IM2,k,j,i))+SQR(u0(m,IM3,k,j,i)))/u_d;
      Real u_eint = fmax(u0(m,IEN,k,j,i) - e_k, efloor);
      Real u_temp = gm1*u_eint/u_d;

      Real lambda_cooling = ISMCoolFn(temp_unit*w_temp, T_floor_cool_cgs)/cooling_unit;
      // soft function
      lambda_cooling *= exp(-1.0e1*pow(tfloor/w_temp,4.0));
      if (thot_only) lambda_cooling *= exp(-1.0e1*pow(T_hot/w_temp,4.0));
      Real q_cooling = w_dens*w_dens*lambda_cooling * window_z;
      q_cooling = fmax(q_cooling,0.0);
      Real dvar = (weight == 0)? vol : vol*w_dens;

      // Apply window function on the cooling here

      volarr.the_array[i_slab] += vol;
      varr.the_array[i_slab] += dvar;
      carr.the_array[i_slab] += vol*q_cooling;
    }, Kokkos::Sum<array_sn_ti::ZSum>(vol_arr), Kokkos::Sum<array_sn_ti::ZSum>(v_arr), Kokkos::Sum<array_sn_ti::ZSum>(c_arr));

    // Real tmpfac = psn_ti->fac_heat;
    // if (pm->time-psn_ti->heat_beg_time < psn_ti->heat_sof_time) {
    //   tmpfac *= SQR(sin(0.5*M_PI*(pm->time-psn_ti->heat_beg_time)/psn_ti->heat_sof_time));
    // } 
    #if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &(vol_arr.the_array[0]), n_slabs, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &(v_arr.the_array[0]), n_slabs, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &(c_arr.the_array[0]), n_slabs, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    #endif
    for ( int i = 0; i < n_slabs; i++ ) {
      if (v_arr.the_array[i]>0.0) {
        q_cool_tot += c_arr.the_array[i];
        c_arr.the_array[i] /= v_arr.the_array[i]; // normalise by the weighting factor
        if (c_arr.the_array[i]>0.0) {
          logcoolarr.h_view(i) = std::log10(c_arr.the_array[i]);
        } else {
          logcoolarr.h_view(i) = -100.0; //1e-100
        }
      }
    }

    logcoolarr.template modify<HostMemSpace>();
    logcoolarr.template sync<DevExeSpace>();

  }
  // par_for("add_equ_heating", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  // KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {

  //   Real &x3min = size.d_view(m).x3min;
  //   Real &x3max = size.d_view(m).x3max;
  //   int nx3 = indcs.nx3;
  //   Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);

  //   int i_slab = (int)((x3v-lxmin3)*n_slabs/(lxmax3-lxmin3));

  //   Real q_cooling_per_wt = (1.0-hc_ratio) * pow(10.0, logcoolarr.d_view[i_slab]);
  //   Real q_heating = (weight == 0)? q_cooling_per_wt : q_cooling_per_wt*w0(m,IDN,k,j,i);

  //   // Make sure this heating rate is less than the maximum heating rate/volume
  //   q_heating = fmin(q_heating, q_max);

  //   u0(m,IEN,k,j,i) += bdt * q_heating;
  // });
    // Calculate the number of supernovae per slab and store it in a 1D array
  int tot_n_sn = 0; // Variable to store total number of supernovae injected
  auto &n_sn_arr = psn_ti->n_sn_arr;
  DualArray1D<Real> q_sn_slab;   // array for storing the total number supernovae normalised by the slab volume
  
  // Allocate memory 
  Kokkos::realloc(q_sn_slab, n_slabs);
  for(int i_slab = 0; i_slab < n_slabs; i_slab ++){
    tot_n_sn += psn_ti->n_sn_arr.h_view[i_slab];
    q_sn_slab.h_view[i_slab] = n_sn_arr.h_view[i_slab] * e_sn * beta/vol_arr.the_array[i_slab];
  }
  q_sn_slab.template modify<HostMemSpace>();
  q_sn_slab.template sync<DevExeSpace>();

  // Add equilibrium heating only if net heating due to supernovae is insufficient 
  // or if it is set to a constant fraction of the net cooling rate

  if(const_ratio_equ_heating || const_ratio_equ_heating_L0 || tot_n_sn*e_sn/pm->dt < q_cool_tot){
    Kokkos::parallel_reduce("add_and_sum_qheat", Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &q_equ_tot_, Real &q_sn_tot_, Real &q_equ_tot_inn_) {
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

      Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

      int i_slab = (int)((x3v-lxmin3)*n_slabs/(lxmax3-lxmin3));
      // Estimate average heat injected by supernovae in the slab
      Real q_heating_sn = q_sn_slab.d_view[i_slab]; // This is already normalised for beta and slab volume
      q_sn_tot_ += q_heating_sn*vol;

      // Real q_cooling_per_wt = (1.0-hc_ratio) * pow(10.0, logcoolarr.d_view[i_slab]);
      Real q_cooling_per_wt = pow(10.0, logcoolarr.d_view[i_slab]);

      Real q_heating = (weight == 0)? q_cooling_per_wt : q_cooling_per_wt*w0(m,IDN,k,j,i);
      // Apply a window function on the heating and cooling when outside the central cube

      // Make sure this heating rate is less than the maximum heating rate/volume
      // We use equilibrium to cooling to offset any additional cooling, which are not balanced by supernovae. 
      // Here we assume that supernovae deposit their energy within the slab.
      // if(m==0 && i==is && j==js && k==ks && beta>0.99) printf("q_heating=%.16f\n", q_heating);
      if(const_ratio_equ_heating) q_heating = fmax(fmin( (1.0-hc_ratio) * q_heating, q_max), 0.0);
      else if(const_ratio_equ_heating_L0){
        Real window_z = 1.0;
        if(fabs(x3v) > z_lim){
          Real abs_z = (fabs(x3v)/z_lim -1.0)/(z_width/(lxmax3-lxmin3));
          window_z = exp(-abs_z * abs_z);
        }
        // Real q_sn_heating_exp = hrate_sn * exp(-x3v/H_sn)/(exp(z_lim/H_sn)-exp(-z_lim/H_sn)) * window_z/((lxmax1-lxmin1)*(lxmax2-lxmin2)*H_sn);
        // q_heating = fmax(fmin(q_heating - q_sn_heating_exp, q_max), 0.0);
        Real rho_z_0 = rho_0*exp (-x3v/H);
        Real q_cooling0 = rho_z_0*rho_z_0*ISMCoolFn(temp_cgs_0, T_floor_cool_cgs)* window_z/cooling_unit;
        Real q_cooling0_per_wt = q_cooling0*vol_arr.the_array[i_slab]/v_arr.the_array[i_slab];
        // if(m==0 && i==is && j==js && k==ks && beta>0.99) printf("q_cooling_ratio_current/initial=%.16f\n", q_cooling_per_wt/q_cooling0_per_wt);
        q_cooling_per_wt = q_cooling_per_wt-hc_ratio*q_cooling0_per_wt;
        q_heating = (weight == 0)? q_cooling_per_wt : q_cooling_per_wt*w0(m,IDN,k,j,i);
        q_heating = fmax(fmin(q_heating, q_max), 0.0);

      } 
      else q_heating = fmax(fmin(q_heating, q_max) - q_heating_sn/bdt, 0.0); 
      // if(m==0 && i==is && j==js && k==ks && beta>0.99) printf("q_heating=%.16f\n", q_heating);
      u0(m,IEN,k,j,i) += bdt * q_heating;

      q_equ_tot_ += bdt * q_heating * vol;

      if(fabs(x3v) <= z_lim)  q_equ_tot_inn_ += bdt * q_heating * vol;

    }, Kokkos::Sum<Real>(q_equ_tot), Kokkos::Sum<Real>(q_sn_tot), Kokkos::Sum<Real>(q_equ_tot_inn));

    #if MPI_PARALLEL_ENABLED
      MPI_Allreduce(MPI_IN_PLACE, &q_equ_tot, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &q_sn_tot,  1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &q_equ_tot_inn, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    #endif
  }

  psn_ti->edot_inn_equheat = q_equ_tot_inn/bdt; // Now store this in the global variable

  if (pm->ncycle % psn_ti->ndiag == 0 && pm->ncycle % psn_ti->heat_cycle == 0 && global_variable::my_rank == 0 && beta > 0.99){
    std::cout << "tot_cool_rate =  " << q_cool_tot    << std::endl;
    std::cout << "equ_heat_rate =  " << q_equ_tot/bdt << std::endl;
    // std::cout << "SN1a_heat_rate1 =  " << q_sn_tot/bdt << std::endl;
    std::cout << "SN1a_heat_rate = " << tot_n_sn*e_sn/pm->dt  << std::endl;
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::AddMass()
//! \brief Add mass (and internal energy) to the system to maintain global thermal balance.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddMass(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  auto pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;

  Real lxmin3 = pm->mesh_size.x3min;
  Real lxmax3 = pm->mesh_size.x3max;


  int nmb1 = pmbp->nmb_thispack - 1;
  auto &size = pmbp->pmb->mb_size;
  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  Real beta = bdt/pm->dt;
  auto &eos = eos_data;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real tfloor = eos_data.tfloor;
  Real gm1 = gamma - 1.0;

  Real hrate_sn = psn_ti->hrate_sn;
  Real hc_ratio = psn_ti->hc_ratio;
  Real m_tot_inn=0.0;
  Real m_tot_target_inn=0.0;
  Real q_cool_tot_inn=0.0;
  Real q_cool_tot_target_inn=0.0;
  int n_slabs  = psn_ti->n_slabs; // number of slabs into which heat will be distributed
  auto &c_arr = psn_ti->c_arr;
  auto &v_arr = psn_ti->v_arr;

  Real scale_factor = 1.0;
  Real max_mass_scale_factor = psn_ti->max_mass_scale_factor;
  Real z_lim   = psn_ti->z_lim; // parameter for window function to be applied
  Real H = psn_ti->H; // Scale height of density and pressure
  Real T_hot = psn_ti->T_hot; // hot gas temperature threshold
  bool thot_only = psn_ti->equ_thot_only; // only add gas with temperature above thot


  if(hc_ratio<=0.0) return;

  q_cool_tot_target_inn = psn_ti->q_cool_tot_target_inn;
  m_tot_target_inn = psn_ti->m_tot_target_inn;

  if(psn_ti->use_mass_increase_cool){
    // If we have aready calculated the net cooling rate from 
    //the equlibrium heating module, then we just use it. Otherwise we calculate it locally here.

    if(psn_ti->use_equ_heating && pm->ncycle % psn_ti->heat_cycle == 0){
      for ( int i_slab = 0; i_slab < n_slabs; i_slab++ ) {
        Real x3_slab = lxmin3 + (lxmax3-lxmin3) * (float(i_slab)+0.5)/float(n_slabs);
        if(fabs(x3_slab) <= z_lim){
          q_cool_tot_inn += c_arr.the_array[i_slab]*v_arr.the_array[i_slab];
        }  
      }
    }
    else{
      // If equlibrium heating is switched off, then we have to calculate the net cooling rate

      Real temp_unit = pmbp->punit->temperature_cgs();
      Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                    /pmbp->punit->atomic_mass_unit_cgs;
      Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                          /n_unit/n_unit;
      Real T_floor_cool_cgs = psn_ti->T_floor_cool*temp_unit;

      // find smallest (e/cooling_rate) in each cell
      Kokkos::parallel_reduce("totcoolrate calculation", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
      KOKKOS_LAMBDA(const int &idx, Real &totcoolrate_) {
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

        //use temperature in cgs unit
        Real lambda_cooling = ISMCoolFn(temp*temp_unit, T_floor_cool_cgs)/cooling_unit;
        // soft function
        lambda_cooling *= exp(-1.0e1*pow(tfloor/temp,4.0));
        if (thot_only) lambda_cooling *= exp(-1.0e1*pow(T_hot/temp,4.0));

        // Calculate net cooling only inside the central cube
        if(fabs(x3v) <= z_lim) totcoolrate_ += vol * dens * dens * lambda_cooling;

      }, Kokkos::Sum<Real>(q_cool_tot_inn));

      MPI_Allreduce(MPI_IN_PLACE, &q_cool_tot_inn, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    }
    // We add mass to the system only if the cooling rate in the inner zone falls below the target cooling rate
    if(q_cool_tot_inn < q_cool_tot_target_inn){
      scale_factor = fmin(sqrt(q_cool_tot_target_inn/q_cool_tot_inn), max_mass_scale_factor);
    }

  }
  else if(psn_ti->use_mass_increase_mdot){
    Kokkos::parallel_reduce("totmass_inn calculation", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &totmass_inn_) {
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
      Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

      // temperature in cgs unit
      Real dens=1.0, temp = 1.0, eint = 1.0;
      dens = w0(m,IDN,k,j,i);
      if (thot_only) dens *= exp(-1.0e1*pow(T_hot/temp,4.0));

      // Calculate net cooling only inside the central cube
      if(fabs(x3v) <= z_lim) totmass_inn_ += vol * dens;

    }, Kokkos::Sum<Real>(m_tot_inn));

    MPI_Allreduce(MPI_IN_PLACE, &m_tot_inn, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    // We add mass to the system only if the cooling rate in the inner zone falls below the target cooling rate
    if(m_tot_inn < m_tot_target_inn){
      scale_factor = fmin(m_tot_target_inn/m_tot_inn, max_mass_scale_factor);
    }
  }


  int mass_increase_cycle = psn_ti->mass_increase_cycle;
  array_sum::GlobalSum sum_this_mb; // This can take in a maximum of NREDUCTION_VARIABLES (=20) variables
  // store data into hdata array
  for (int n=0; n<NREDUCTION_VARIABLES; ++n) {
    sum_this_mb.the_array[n] = 0.0;
  }
  // We shall add mass to the system in the following loop to get a global heating and cooling balance
  // Add some mass in each cell so that net cooling balances the sn heating rate

  if(mass_increase_cycle>0 && pm->ncycle % mass_increase_cycle==0){
    Kokkos::parallel_reduce("Mass_eint_increase", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum) {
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

      Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

      Real dens=1.0, temp = 1.0, eint = 1.0, ekin=1.0; 
      
      dens = w0(m,IDN,k,j,i);
      ekin = w0(m,IDN,k,j,i) * (SQR(w0(m,IVX,k,j,i))+SQR(w0(m,IVY,k,j,i))+SQR(w0(m,IVZ,k,j,i)));
      if (use_e) {
        eint = w0(m,IEN,k,j,i);
        temp = eint*gm1/dens;
      }
      else {
        temp = w0(m,ITM,k,j,i);
        eint = temp*dens/gm1;
      }
      if(scale_factor > 1.0 && temp > tfloor) {
        Real ddens = dens * (scale_factor - 1.0);
        Real deint = eint * (scale_factor - 1.0); 
        if (thot_only){
          // apply a soft window such that we only add hot gas mass
          ddens *= exp(-1.0e1*pow(T_hot/temp,4.0));
          deint *= exp(-1.0e1*pow(T_hot/temp,4.0));
        } 
        Real dmomx = ddens * w0(m,IVX,k,j,i); 
        Real dmomy = ddens * w0(m,IVY,k,j,i); 
        Real dmomz = ddens * w0(m,IVZ,k,j,i); 
        Real dekin = ddens * (SQR(w0(m,IVX,k,j,i))+SQR(w0(m,IVY,k,j,i))+SQR(w0(m,IVZ,k,j,i))); 

        // Now update density, momenta and energy
        u0(m,IDN,k,j,i) += beta * ddens;
        u0(m,IM1,k,j,i) += beta * dmomx;
        u0(m,IM2,k,j,i) += beta * dmomy;
        u0(m,IM3,k,j,i) += beta * dmomz;
        u0(m,IEN,k,j,i) += beta * (deint + dekin);

        array_sum::GlobalSum hvars;
        hvars.the_array[0] += ddens*vol;
        hvars.the_array[2] += deint*vol;
        hvars.the_array[3] += dekin*vol;
        hvars.the_array[5] += dens*vol; 
        hvars.the_array[6] += eint*vol; 
        hvars.the_array[7] += ekin*vol;
        if(fabs(x3v)<=z_lim){
          hvars.the_array[1] += ddens*vol;
          hvars.the_array[4] += (deint+dekin)*vol;
        }
        // sum into parallel reduce
        mb_sum += hvars;
  
      }
    }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb));
    // Can print a statement here if temperature ceiling is applied
    #if MPI_PARALLEL_ENABLED
      MPI_Allreduce(MPI_IN_PLACE, &(sum_this_mb.the_array[0]), 8, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    #endif

    psn_ti->mdot_inn_massadd = sum_this_mb.the_array[1]/bdt;
    psn_ti->edot_inn_massadd = sum_this_mb.the_array[4]/bdt;

    if (global_variable::my_rank == 0 && pm->ncycle % psn_ti->ndiag == 0 && pm->ncycle % psn_ti->mass_increase_cycle == 0 && beta > 0.99) {
      std::cout << "qcool_tot =  " << q_cool_tot_inn << " qcool_target_inn = " <<  q_cool_tot_target_inn  << std::endl;
      if (sum_this_mb.the_array[0]>0.) {
        std::cout << "scale factor =  " << scale_factor    << std::endl;
        std::cout << "mass added =  " << sum_this_mb.the_array[0] << std::endl
        << " eint added =  " << sum_this_mb.the_array[2] << std::endl 
        << " ekin added =  " << sum_this_mb.the_array[3] << std::endl 
        << " mass fraction = " << sum_this_mb.the_array[0]/sum_this_mb.the_array[5]  << std::endl
        << " etot fraction = " << (sum_this_mb.the_array[2]+sum_this_mb.the_array[3])/
                                  (sum_this_mb.the_array[6]+sum_this_mb.the_array[7])  << std::endl;
      }
    }
  }
  return;
}

// ----------------------------------------------------------------------------------------
// ! \fn void UserWorkInLoop()
// ! \brief Function called in hydro or mhd tasks in "after_timeintegrator" stage
void UserWorkInLoop(Mesh *pm) {
  // Print Diagnostics
  if (psn_ti->ndiag>0 && pm->ncycle % psn_ti->ndiag == 0) {
    Diagnostic(pm);
  }
}

//----------------------------------------------------------------------------------------
// ! \fn void UserWorkInLoop::Diagnostic()
// ! \brief Compute volume and mass averages and print them to the screen
void Diagnostic(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pmbp->pmesh->mb_indcs;
  int is = indcs.is; int nx1 = indcs.nx1;
  int js = indcs.js; int nx2 = indcs.nx2;
  int ks = indcs.ks; int nx3 = indcs.nx3;
  auto &size = pmbp->pmb->mb_size;
  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;

  EOS_Data &eos_data = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->peos->eos_data : pmbp->phydro->peos->eos_data;

  const auto &u0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
  const auto &w0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;


  int &nscalars = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->nscalars : pmbp->phydro->nscalars;
  int &nfluid = (pmbp->pmhd != nullptr) ? pmbp->pmhd->nmhd : pmbp->phydro->nhydro;

  // For calculating cooling rate

  Real temp_unit = pmbp->punit->temperature_cgs();
  Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                /pmbp->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit/n_unit;
  Real T_floor_cool_cgs = psn_ti->T_floor_cool*temp_unit;

  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;

  Real H = psn_ti->H;
  Real z_lim = psn_ti->z_lim;
  Real z_width = psn_ti->z_width; // parameter for window function to be applied
  Real lxmin3 = pm->mesh_size.x3min;
  Real lxmax3 = pm->mesh_size.x3max;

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

  // find smallest (e/cooling_rate) in each cell
  Kokkos::parallel_reduce("diagnostic", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &min_dt, Real &min_d, Real &min_v, Real &min_t,
  Real &min_e, Real &max_d, Real &max_v, Real &max_t, Real &max_e, Real &tot_m, Real &tot_e, Real &totcoolrate_) {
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

    // Apply a window function on the heating and cooling when outside the central cube
    Real window_z = 1.0;
    if(fabs(x3v) > z_lim){
      Real abs_z = (fabs(x3v)/z_lim -1.0)/(z_width/(lxmax3-lxmin3));
      window_z = exp(-abs_z * abs_z);
    }

    //use temperature in cgs unit
    Real lambda_cooling = ISMCoolFn(temp*temp_unit, T_floor_cool_cgs)/cooling_unit;
    totcoolrate_ += vol * dens * dens * window_z * lambda_cooling;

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
     Kokkos::Sum<Real>(totcoolrate));
  Real dt_cfl  = (pmbp->pmhd != nullptr) ? pmbp->pmhd->dtnew : pmbp->phydro->dtnew;
  Real dt_cond = (pmbp->pmhd != nullptr) ? pmbp->pmhd->pcond->dtnew : pmbp->phydro->pcond->dtnew;
  Real dt_src  = (pmbp->pmhd != nullptr) ? pmbp->pmhd->psrc->dtnew : pmbp->phydro->psrc->dtnew;
  Real dt_user  = pmbp->pmesh->pgen->dtnew;
#if MPI_PARALLEL_ENABLED
  Real m_min[9] = {dtnew,min_dens,min_vtot,min_temp,min_eint,dt_cfl,dt_cond,dt_src,dt_user};
  Real m_max[4] = {max_dens,max_vtot,max_temp,max_eint};
  Real gm_min[8];
  Real gm_max[4];
  //MPI_Allreduce(MPI_IN_PLACE, &dtnew, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(m_min, gm_min, 9, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(m_max, gm_max, 4, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &tot_mass, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &tot_eint, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &totcoolrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  dtnew = gm_min[0];
  min_dens = gm_min[1];
  min_vtot = gm_min[2];
  min_temp = gm_min[3];
  min_eint = gm_min[4];
  dt_cfl   = gm_min[5];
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
              << " dt_temp=" << dtnew   << " dt_cfl=" << dt_cfl << std::endl
              << " dt_cond=" << dt_cond << " dt_src=" << dt_src << std::endl
              << " dt_user=" << dt_user 
              << " totcoolrate=" << totcoolrate << std::endl;
    std::cout << std::setprecision(16) << " inst_hc_ratio=" << psn_ti->hrate_sn/(totcoolrate+std::numeric_limits<Real>::min()) << std::endl;
  }
  return;
}

} //namespace