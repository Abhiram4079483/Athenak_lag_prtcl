//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file sn_radti.cpp
//! \brief Problem generator for supernovae injection and thermal instability in an isolated elliptical galaxy
// ! Written by Mingaho Guo for SMBH accretion, modified to use by Rajsekhar Mohapatra to include type 1a supernovae heating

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
#include "coordinates/cartesian_ks.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "eos/ideal_c2p_hyd.hpp"
#include "eos/ideal_c2p_mhd.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "pgen.hpp"
#include "diffusion/conduction.hpp"
#include "srcterms/srcterms.hpp"
#include "srcterms/ismcooling.hpp"
#include "srcterms/turb_driver.hpp"
#include "globals.hpp"
#include "units/units.hpp"
#include "utils/random.hpp"

#include "turb_init.hpp"
#include <Kokkos_Random.hpp>

using RK4FnPtr = Real (*)(Real x, Real y);

#define NLEN_DENS_ARRAY 2048
//#define NREDUCTION_RADIAL 64
#define NREDUCTION_RADIAL 16
namespace array_sn_ti {  // namespace helps with name resolution in reduction identity
typedef array_sum::array_type<Real,(NREDUCTION_RADIAL)> RadSum;  // simplifies code below
} // namespace array_sn_ti
namespace Kokkos { //reduction identity must be defined in Kokkos namespace
template<>
struct reduction_identity< array_sn_ti::RadSum > {
  KOKKOS_FORCEINLINE_FUNCTION static array_sn_ti::RadSum sum() {
    return array_sn_ti::RadSum();
  }
};
}

namespace {

static Real RK4(RK4FnPtr func, Real x, Real y, Real h);
static Real DrhoDr(Real rho, Real x);
void SolveDens(DualArray1D<Real> &d_arr);
Real DensFn(Real x, const DualArray1D<Real> &d_arr);
KOKKOS_INLINE_FUNCTION
Real DensFnDevice(Real x, const DualArray1D<Real> &d_arr);
KOKKOS_INLINE_FUNCTION
int GetRadialIndex(Real rad, Real logr0, Real logh, int rntot);
KOKKOS_INLINE_FUNCTION
Real GetRadialVar(DualArray1D<Real> vararr, Real rad, Real logr0, Real logh, int rntot);

struct pgen_sn_ti {
  // Parameters for setting Grav potential and setting the initial hydrostatic profile
  Real grav;            // gravitational constant in code unit
  Real gamma;           // Adiabatic index
  Real m_bh;            // Mass of central supermassive black hole in code units
  Real r_in, r_in_old, r_in_new;  // Inner (sink) radius of the simulation
  Real r_in_beg_t, r_in_sof_t; // time-scales for updating the sink radius 
  bool use_Hernquist_potential; // uses Hernquist potential for stars instead of NFW
  Real m_star, r_star;  // Parameters for stellar potential
  Real m_dm, r_dm;      // Parameters for DM potential
  Real sink_d, sink_t;  // Set sink density and temperature
  Real k0_entry, xi_entry; // Parameters for entropy core
  Real rad_entry, dens0_entry; // Parameters for entropy core
  Real T0_entry;        // Parameters for entropy core
  Real b_ini;           // initial magnetic field
  Real rb_in;           // Inner boundary radius
  Real rb_out;          // Outer boundary radius
  Real sink_dt_floor;   // floor on time-step in the sink region
  std::string user_bc_flag; // Boundary condition
  DualArray1D<Real> dens_arr;

  // Parameters for restarting from a file - such as during a zoom-in
  int  ndiag;           // Print diagnostics every ndiag cycles
  // Parameters for cooling
  Real T_cold;          // temperature cutoff for defining cold phase gas
  Real T_hot;           // temperature cutoff for defining hot phase gas
  bool cool_subc;       // toggle cooling subcycling on/off
  Real cool_subfac;     // ratio between cooling time and dt used for time stepping
                        // - used in user time step function 
  Real r_width_cool;    // parameter for window function to be applied on the cooling
  Real coolrate;        // to store net radiative cooling rate
  Real T_floor_cool;    // temperature cutoff for radiative cooling

  bool use_temp_ceiling;// toggle temperature ceiling on/off
  Real T_ceiling;       // maximum allowed temperature in the system
  bool use_dens_ceiling;// toggle density ceiling for cooling on/off
  Real dens_ceiling;    // switch off cooling for when density exceeds this value
  // Parameters for equilibrium heating
  bool use_equ_heating; // toggle equilibrium heating on/off
  bool equ_thot_only;   // option to balance cooling of gas only above T=T_hot
  int  heat_cycle;      // equilibrium heating rate updated every ncycles
  DualArray1D<Real> logcooling_arr; // Array to store cooling rate in zshells
  array_sn_ti::RadSum v_arr; // array to store weight
  array_sn_ti::RadSum c_arr; // array to store cooling rate as a function of radius
  int heat_weight;      // 1 for density-weighted heating, 0 for volume heating
  bool use_equ_heat_ceiling; // Ceiling on maximum heating rate due to equilibrium heating
  Real max_equ_heat_rate; // set a maximum heating rate for the equ heating
  bool use_hc_equheat;    // Equ heating compensates for a specific fraction of the cooling
  Real hc_equheat;
  Real rmin_heat, rmax_heat; // Minimum and maximum radii where we implement equilibium heating
  Real hrate_equ;       // To store equilibrium heating rate 
  Real logr_heat;       
  Real logh_heat;       // Size of bins for distributing heat

  // Parameters for BH feedback heating
  bool use_mdot_heating;
  Real rad_heat;
  Real radpow_heat;
  Real epsilon;
  Real mdot_dr;
  Real heat_beg_time;
  Real heat_sof_time; // soft time
  Real hrate_mdot;      // To store mdot heating rate 

  // Parameters for heating due to supernovae
  bool use_sn_heating;  // Switch on/off heating due to SN injection
  bool sn_rand_vel;     // Switch on/off adding a random velocity to the supernova remnant during injection
  Real hrate_sn;        // heating rate by supernovae
  Real e_sn;            // energy injected by a supernova
  Real m_sn;            // mass injected by a supernova
  Real r_sn_inner;      // radius of injection by a single supernova in the core region
  Real r_sn_outer;      // radius of injection by a single supernova outside the core region
  Real sn1a_per_m_star; // SN1a rate (per Myr) per stellar mass (normalisation 1e10 M*) (from Scannapieco and Bildsten 2005)
  int  max_n_sn;        // maximum number of supernovae allowed in a single time step
  int  bins_heat;       // slabs for distributing supernovae (and also equilibrium heating)
  bool mom_corr;        // parameter to correct for momentum injection while injecting supernovae
  int  tot_n_sn;        // total number of supernovae injected in a single time step
  Real rfade_entry;     // to store the fade radius at the entropy core radius
  // Parameters for heating by EUV
  Real hrate_euv;       // heating rate by extragalactic UV background
  Real r_sn_by_r_fade;  // ratio between r_sn and r_fade
  bool adjust_rsn_res;  // If True, we adjust the injection radius of supernovae such that r_sn is atleast 4*dxmax_slab
  Real rad_rsn_res;      // radius outside which we start adjusting sn injection shell radius

  // Parameters for heating by stellar mass loss
  bool use_stellar_mass_loss; // Switch on/off mass and energy input due to stellar mass loss
  Real mdot_stellar_norm; // Fractional mass loss from evolved stars per Myr
  Real sig_v_stellar; // Dispersion velocity of evolved stars
  Real mdot_stellar; // Mass addition rate due to loss from evolved stars
  Real edot_stellar; // Energy addition rate due to loss from evolved stars
  DualArray1D<Real> logrho_dot_slab; // Array to density in radial shells

};
  pgen_sn_ti* psn_ti = new pgen_sn_ti();

void AddUserSrcs(Mesh *pm, const Real bdt);
void InnerRefine(MeshBlockPack* pmbp);
void RadialBoundary(Mesh *pm);
void StratCoolTimeStep(Mesh *pm);
void UserWorkInLoop(Mesh *pm);
void Diagnostic(Mesh *pm);
void AddAccel(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                  const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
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
void AddMdotHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                  const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void UserHistOutput(HistoryData *pdata, Mesh *pm);

void SN_Ti_FinalWork(ParameterInput *pin, Mesh *pm);
void ReadFromBinary(Mesh *pm, ParameterInput *pin);
void ReadFromRestart(Mesh *pm, ParameterInput *pin);
int GIDConvert(int id, int rst_max_level, Mesh *pm, ParameterInput *pin);
//----------------------------------------------------------------------------------------

//! \f computes Hernquist density at radius r for given ms, rs
KOKKOS_INLINE_FUNCTION
static Real HernquistDens(const Real r, const Real ms, const Real rs) {
  return ms/(2.*M_PI)*(rs/r)/(pow((r+rs),3.0));
}

//! \f computes Hernquist mass within radius r for given ms, rs
KOKKOS_INLINE_FUNCTION
static Real HernquistMass(const Real r, const Real ms, const Real rs) {
  return ms*(SQR(r)/SQR(r+rs));
}

//! \f computes NFW density at radius r for given ms, rs
KOKKOS_INLINE_FUNCTION
static Real NFWDens(const Real r, const Real ms, const Real rs) {
  Real rhos = ms/(4.0*M_PI*pow(rs,3.0));
  return rhos/((r/rs)*(1.0+SQR(r/rs)));
}

//! \f computes NFW mass within radius r for given ms, rs
KOKKOS_INLINE_FUNCTION
static Real NFWMass(const Real r, const Real ms, const Real rs) {
  return ms*(log(1.0+(r/(rs)))-(r)/((rs+r)));
}

//! \f computes gravitational acceleration
KOKKOS_INLINE_FUNCTION
static Real AccelerationHernquist(const Real r, const Real m, const Real mc, const Real rc,
                         const Real ms, const Real rs, const Real g) {
  return -g*(m+HernquistMass(r,mc,rc)+NFWMass(r,ms,rs))/SQR(r);
}

KOKKOS_INLINE_FUNCTION
static Real AccelerationNFW(const Real r, const Real m, const Real mc, const Real rc,
                         const Real ms, const Real rs, const Real g) {
  return -g*(m+NFWMass(r,mc,rc)+NFWMass(r,ms,rs))/SQR(r);
}

} // namespace

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//! \brief Problem Generator for nonlinear thermal instability

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_srcs_func = AddUserSrcs;
  user_hist_func = UserHistOutput;
  // user_bcs_func = UserZBoundaryConditions;
  user_bcs_func = RadialBoundary;
  user_time_step_func = StratCoolTimeStep;
  user_work_in_loop_func = UserWorkInLoop;
  user_ref_func = InnerRefine;
  pgen_final_func = SN_Ti_FinalWork;

  // Allocate memory for generating density profile
  Kokkos::realloc(psn_ti->dens_arr,NLEN_DENS_ARRAY);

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

  int &ng = indcs.ng;
  int n1m1 = indcs.nx1 + 2*ng - 1;
  int n2m1 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng - 1) : 0;
  int n3m1 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng - 1) : 0;

  bool is_mhd = (pmbp->pmhd != nullptr);

  const EOS_Data &eos = (is_mhd) ? pmbp->pmhd->peos->eos_data : pmbp->phydro->peos->eos_data;

  // Get parameters from the input file
  psn_ti->grav = pmbp->punit->grav_constant();
  Real m_bh_sol = pin->GetReal("problem","m_bh");
  psn_ti->m_bh = m_bh_sol*pmbp->punit->msun();
  Real r_in_kpc = pin->GetReal("problem","r_in");
  psn_ti->r_in = r_in_kpc*pmbp->punit->kpc();
  psn_ti->r_in_old = pin->GetOrAddReal("problem", "r_in_old", psn_ti->r_in);
  psn_ti->r_in_new = pin->GetOrAddReal("problem", "r_in_new", psn_ti->r_in);
  psn_ti->r_in_beg_t = pin->GetOrAddReal("problem", "r_in_beg_t", 0.0);
  psn_ti->r_in_sof_t = pin->GetOrAddReal("problem", "r_in_sof_t", 0.0);

  Real b_ini = psn_ti->b_ini = pin->GetOrAddReal("problem","b_ini",0.0);

  psn_ti->user_bc_flag = pin->GetOrAddString("problem","bc_flag","fixed_outer");

  Real m_star_sol = pin->GetReal("problem","m_star");
  psn_ti->m_star =m_star_sol*pmbp->punit->msun();
  Real r_star_kpc = pin->GetReal("problem","r_star");
  psn_ti->r_star = r_star_kpc*pmbp->punit->kpc();
  psn_ti->use_Hernquist_potential = pin->GetOrAddBoolean("problem","use_hernquist", false);

  Real m_dm_sol = pin->GetReal("problem","m_dm");
  psn_ti->m_dm = m_dm_sol*pmbp->punit->msun();
  Real r_dm_kpc = pin->GetReal("problem","r_dm");
  psn_ti->r_dm = r_dm_kpc*pmbp->punit->kpc();

  psn_ti->sink_d = pin->GetReal("problem","sink_n0")*pmbp->punit->mu()*
               pmbp->punit->atomic_mass_unit_cgs/pmbp->punit->density_cgs();
  psn_ti->sink_t = pin->GetReal("problem","sink_temp")/pmbp->punit->temperature_cgs();

  psn_ti->rad_entry = pin->GetReal("problem","rad_entry")*pmbp->punit->kpc();

  Real n0_cgs = pin->GetOrAddReal("problem", "n0", 0.1);
  psn_ti->dens0_entry = n0_cgs*pmbp->punit->mu()*
               pmbp->punit->atomic_mass_unit_cgs/pmbp->punit->density_cgs();
  // Get temperature in Kelvin
  Real temp0_cgs = pin->GetOrAddReal("problem", "T0_entry", 1e7);
  psn_ti->T0_entry = temp0_cgs/pmbp->punit->temperature_cgs();

  // store the fade radius at the entropy core radius. rfade is 25 pc for n=0.1, T=1.5e7 K
  psn_ti->rfade_entry = (25.0*pmbp->punit->pc())/pow(((n0_cgs/0.1)*(temp0_cgs/1.5e7)),1./3.); 

  Real pres0_cgs = n0_cgs*pmbp->punit->k_boltzmann_cgs*temp0_cgs;
  Real pres0_entry = pres0_cgs/pmbp->punit->pressure_cgs();
  Real gamma = eos.gamma;
  psn_ti->gamma = gamma;
  psn_ti->k0_entry = pres0_entry/pow(psn_ti->dens0_entry, gamma);

  psn_ti->xi_entry = pin->GetReal("problem","xi_entry");
  Real rb_in_kpc = pin->GetOrAddReal("problem","rb_in",0.0);
  Real rb_out_kpc = pin->GetOrAddReal("problem","rb_out",100.0);
  Real rb_in = rb_in_kpc *pmbp->punit->kpc();
  Real rb_out = rb_out_kpc*pmbp->punit->kpc();
  psn_ti->rb_in  = rb_in;
  psn_ti->rb_out = rb_out;

  psn_ti->T_cold = pin->GetOrAddReal("problem","temp_cold",2e4)/pmbp->punit->temperature_cgs();
  psn_ti->T_hot = pin->GetOrAddReal("problem","temp_hot",1e6)/pmbp->punit->temperature_cgs();
  bool use_temp_floor_cool = pin->GetOrAddBoolean("problem","use_temp_floor_cool", false);
  if (use_temp_floor_cool) psn_ti->T_floor_cool = pin->GetOrAddReal("problem","temp_floor_cool", 2e4)/pmbp->punit->temperature_cgs();
  else {
    psn_ti->T_floor_cool = eos.tfloor; // If user has not set a floor on the cooling, pass the eos floor
  }
  Real T_floor_cool_cgs = psn_ti->T_floor_cool*pmbp->punit->temperature_cgs();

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
  psn_ti->r_width_cool = pin->GetOrAddReal("problem","r_width_cool", FLT_MAX); // To decrease cooling beyond a certain radius

  psn_ti->ndiag = pin->GetOrAddInteger("problem","ndiag",-1);
  psn_ti->use_sn_heating = pin->GetOrAddBoolean("problem","use_sn_heating", false);
  psn_ti->sn_rand_vel = pin->GetOrAddBoolean("problem","sn_rand_vel", false);
  Real e_sn_cgs = pin->GetOrAddReal("problem","e_sn", 1.0e51);
  Real m_sn_sol = pin->GetOrAddReal("problem","m_sn", 1.0);
  psn_ti->e_sn = e_sn_cgs*pmbp->punit->erg();
  psn_ti->m_sn = m_sn_sol*pmbp->punit->msun();
  psn_ti->r_sn_by_r_fade = pin->GetOrAddReal("problem","r_sn_by_r_fade", 0.8);
  psn_ti->max_n_sn = pin->GetOrAddInteger("problem","max_n_sn",800); // maximum allowed number of supernovae
  psn_ti->bins_heat = pin->GetOrAddInteger("problem","bins_heat", NREDUCTION_RADIAL); // number of slabs along the z-axis into which supernovae are distributed
  psn_ti->mom_corr = pin->GetOrAddBoolean("problem","mom_corr", false); // Parameter to toggle subtracting out any injected momentum while injecting supernovae
  Real sn1a_per_mstar = pin->GetOrAddReal("problem","sn1a_per_m_star", 4.4e2); // (per Myr) per stellar mass (in 1e10 M*)
  psn_ti->sn1a_per_m_star = sn1a_per_mstar/(1e10 * pmbp->punit->msun() * pmbp->punit->myr()); // normalise
  psn_ti->adjust_rsn_res = pin->GetOrAddBoolean("problem","adjust_rsn_res", false); // If True, we adjust the injection radius of supernovae such that r_sn is atleast 4*dxmax_slab
  if(psn_ti->adjust_rsn_res){
    if (global_variable::my_rank == 0) std::cout << "Warning: adjustable injection radius usage is switched on, r_inj could be larger than fade radius." << std::endl;
  }
  psn_ti->rad_rsn_res = pin->GetOrAddReal("problem","rad_rsn_res", 1000.0)*pmbp->punit->kpc(); // radius outside which we start adjusting sn injection shell radius

  psn_ti->use_stellar_mass_loss = pin->GetOrAddBoolean("problem","use_stellar_mass_loss", false); // Switch on/off mass and energy input due to stellar mass loss
  psn_ti->mdot_stellar_norm = pin->GetOrAddReal("problem", "mdot_stellar", 2.5e-6)/pmbp->punit->myr();   // fractional mass loss from evolved stars normalised per Myr
  psn_ti->sig_v_stellar = pin->GetOrAddReal("problem", "sig_v_stellar", 250.0)*pmbp->punit->km_s();   // Dispersion velocity of evolved stars

  psn_ti->use_equ_heating = pin->GetOrAddBoolean("problem","use_equ_heating", false);
  // Switch off equilibrium heating if hc ratio is greater than 1
  Real equ_ceiling_factor = 1.0;
  if(psn_ti->use_equ_heating ==true){
    if (global_variable::my_rank == 0){
      std::cout << "Equilibrium heating turned on." << std::endl;
    }
    psn_ti->heat_cycle = pin->GetOrAddInteger("problem","equ_heat_cycle", 10); // number of cycles in which we update the equilibrium heating rate
    psn_ti->equ_thot_only = pin->GetOrAddBoolean("problem","equ_thot_only", false); // Not implemented yet Equilibrium heating will only balance cooling of hot gas
    psn_ti->use_hc_equheat = pin->GetOrAddBoolean("problem","use_hc_equheat", false); // Equilibrium heating will be set to a fraction of net cooling of gas
    psn_ti->hc_equheat = pin->GetOrAddReal("problem","hc_equheat", 1.0); // Equilibrium heating will be set to a fraction of net cooling of gas
    psn_ti->heat_weight = pin->GetOrAddInteger("problem","heat_weight",1); // 1 for density-weighted heating, 0 for volume heating
    psn_ti->use_equ_heat_ceiling = pin->GetOrAddBoolean("problem","use_equ_heat_ceiling", false); // Ceiling on maximum heating rate due to equilibrium heating 
    if (psn_ti->use_equ_heat_ceiling) equ_ceiling_factor = pin->GetOrAddReal("problem","equ_ceiling_factor",10.0); // Ratio between maximum equlibrium heating rate and initial cooling rate
    // Allocate memory to cooling array
    Kokkos::realloc(psn_ti->logcooling_arr, psn_ti->bins_heat);
    for(int i = 0; i < psn_ti->bins_heat; i++){
      psn_ti->v_arr.the_array[i] = 0.0;
      psn_ti->c_arr.the_array[i] = 0.0;
      psn_ti->logcooling_arr.h_view(i) = 0.0;
    }
    psn_ti->logcooling_arr.template modify<HostMemSpace>();
    psn_ti->logcooling_arr.template sync<DevExeSpace>();
  }
  psn_ti->use_mdot_heating = pin->GetOrAddBoolean("problem","use_mdot_heating",false);
  if (psn_ti->use_mdot_heating) {
    psn_ti->epsilon = pin->GetOrAddReal("problem","epsilon",1e-6);
    psn_ti->mdot_dr = pin->GetOrAddReal("problem","mdot_dr",0.2*psn_ti->r_in);
    psn_ti->rad_heat = pin->GetOrAddReal("problem","rad_heat",0.0);
    psn_ti->radpow_heat = pin->GetOrAddReal("problem","radpow_heat",-2.0);
  }
  int64_t seed_perturb = pin->GetOrAddInteger("problem","seed_perturb",-1);
  Real sigma_perturb = pin->GetOrAddReal("problem","sigma_perturb",0.0);
  psn_ti->hrate_euv = pin->GetReal("problem","hrate");
  psn_ti->rmin_heat = pin->GetOrAddReal("problem","rmin_heat",1e-2)*pmbp->punit->kpc();
  psn_ti->rmax_heat = pin->GetOrAddReal("problem","rmax_heat",1e2)*pmbp->punit->kpc();
  if (global_variable::my_rank == 0) std::cout << "rmin_heat = " << psn_ti->rmin_heat << std::endl;
  if (global_variable::my_rank == 0) std::cout << "rmax_heat = " << psn_ti->rmax_heat << std::endl;
  psn_ti->logh_heat = std::log10(psn_ti->rmax_heat/psn_ti->rmin_heat)/psn_ti->bins_heat;
  psn_ti->logr_heat = std::log10(psn_ti->rmin_heat)+0.5*psn_ti->logh_heat;

  psn_ti->sink_dt_floor = pin->GetOrAddReal("problem","sink_dt",abs(FLT_MIN));

  // flag to read initial data from a restart file 
  bool binfile_flag = pin->GetOrAddBoolean("problem","bin",false);
  bool rstfile_flag = pin->GetOrAddBoolean("problem","rst",false);

  
  // End get parameters

  Real &mbh = psn_ti->m_bh;
  Real &mstar = psn_ti->m_star;
  Real &rstar = psn_ti->r_star;
  Real &mdm = psn_ti->m_dm;
  Real &rdm = psn_ti->r_dm;
  Real &radentry = psn_ti->rad_entry;
  Real &k0 = psn_ti->k0_entry;
  Real &xi = psn_ti->xi_entry;
  Real grav = psn_ti->grav;


  // Initialize Hydro variables -------------------------------
  if (pmbp->phydro != nullptr || pmbp->pmhd != nullptr) {
    auto &w0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;
    auto &u0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
    int &nscalars = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->nscalars : pmbp->phydro->nscalars;
    int &nfluid = (pmbp->pmhd != nullptr) ? pmbp->pmhd->nmhd : pmbp->phydro->nhydro;
    Real gamma = eos.gamma;
    Real gm1 = eos.gamma - 1.0;
    auto &d_arr = psn_ti->dens_arr;
    SolveDens(d_arr);


    // Print info
    if (global_variable::my_rank == 0) {
      std::cout << "============== Check Initialization ===============" << std::endl;
      std::cout << "  mu = " << pmbp->punit->mu() << std::endl;
      std::cout << "  temperature (c.g.s) at core radius = " << temp0_cgs << std::endl;
      std::cout << "  temperature (code) = " << psn_ti->T0_entry << std::endl;
      std::cout << "  Density (code) = " << psn_ti->dens0_entry << std::endl;
      std::cout << "  temperature floor (c.g.s) = " << eos.tfloor*pmbp->punit->temperature_cgs() << std::endl;
      std::cout << "  cooling function (c.g.s) = " << ISMCoolFn(temp0_cgs, T_floor_cool_cgs) << std::endl;
      std::cout << "  grav const (code) = " << grav << std::endl;
      std::cout << "  user_bcs = " << user_bcs << std::endl;
      std::cout << "  user_srcs = " << user_srcs << std::endl;
      std::cout << "  r_in = " << psn_ti->r_in << std::endl;
      std::cout << "  r_in_old = " << psn_ti->r_in_old << std::endl;
      std::cout << "  r_in_new = " << psn_ti->r_in_new << std::endl;
      std::cout << "  r_in_beg_t = " << psn_ti->r_in_beg_t << std::endl;
      std::cout << "  r_in_sof_t = " << psn_ti->r_in_sof_t << std::endl;
      std::cout << "  rb_in = " << psn_ti->rb_in << std::endl;
      std::cout << "  user_bc = " << psn_ti->user_bc_flag << std::endl;
      std::cout << "  m_bh (code) = " << psn_ti->m_bh << std::endl;
      std::cout << "  m_star (code) = " << psn_ti->m_star << std::endl;
      std::cout << "  m_dm (code) = " << psn_ti->m_dm << std::endl;
      std::cout << "  r_star (code) = " << psn_ti->r_star << std::endl;
      std::cout << "  r_dm (code) = " << psn_ti->r_dm << std::endl;
      std::cout << "  sink_d = " << psn_ti->sink_d << std::endl;
      std::cout << "  sink_t = " << psn_ti->sink_t << std::endl;
      std::cout << "  cooling = " << psn_ti->cool_subc << std::endl;
      std::cout << "  heating_equ = " << psn_ti->use_equ_heating << std::endl;
      // if (psn_ti->use_equ_heating){
      //   std::cout << "  Only heat hot gas = " << psn_ti->equ_thot_only; << std::endl;
      //   if(psn_ti->equ_thot_only) std::cout << "  Hot gas threshold (cgs) = " << psn_ti->T_hot*pmbp->punit->temperature_cgs() << std::endl; 
      //   std::cout << "  heat_weight = " << psn_ti->heat_weight << std::endl;
      // }
      std::cout << "  use_mdot_heating = " << psn_ti->use_mdot_heating << std::endl;


      std::cout << "===================================================" << std::endl;
      for (int i=0; i<7; i++) {
        Real r = pow(10.0,static_cast<Real>(i-3));
        Real accel = 0.0;
        if(psn_ti->use_Hernquist_potential){
          accel = AccelerationHernquist(r,mbh,mstar,rstar,mdm,rdm,grav);
        }
        else{
          accel = AccelerationNFW(r,mbh,mstar,rstar,mdm,rdm,grav);
        }
        std::cout << "  r: " << r << ", a: "
                  << accel << std::endl;
      }
      for (int i=0; i<41; i++) {
        Real r = pow(10,0.1*i-2.);
        Real accel = 0.0;
        if(psn_ti->use_Hernquist_potential){
          accel = AccelerationHernquist(r,mbh,mstar,rstar,mdm,rdm,grav);
        }
        else{
          accel = AccelerationNFW(r,mbh,mstar,rstar,mdm,rdm,grav);
        }

        Real x =  r / radentry;
        Real rho = DensFn(x,d_arr);
        // Real n_cgs = rho*pmbp->punit->density_cgs()/pmbp->punit->mu()/pmbp->punit->atomic_mass_unit_cgs;
        Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);
        Real T_cgs = pgas/rho*pmbp->punit->temperature_cgs();

        Real rfade = psn_ti->rfade_entry/pow((pgas/pres0_entry),1./3.);
        Real rfade_pc = rfade*pmbp->punit->length_cgs()/pmbp->punit->pc_cgs;

        Real r_l = r*0.9;
        Real x_l = r_l / radentry;
        Real rho_l = DensFn(x_l,d_arr);
        Real pgas_l = 0.5*k0*(1.0+pow(x_l,xi))*pow(rho_l,gamma);

        Real r_r = r*1.1;
        Real x_r = r_r / radentry;
        Real rho_r = DensFn(x_r,d_arr);
        Real pgas_r = 0.5*k0*(1.0+pow(x_r,xi))*pow(rho_r,gamma);

        Real dpdr = (pgas_r-pgas_l)/(r*0.2);
        Real rhog = rho*accel;

        Real mtot_enclosed = 0.0;
        if(psn_ti->use_Hernquist_potential){
          mtot_enclosed = mbh + HernquistMass(r,mstar,rstar) + NFWMass(r,mdm,rdm);
        }
        else{
          mtot_enclosed = mbh + NFWMass(r,mstar,rstar) + NFWMass(r,mdm,rdm);
        }
        Real v_circ = sqrt(grav*mtot_enclosed/r);

        std::cout << "  r: " << r << " rho: " << rho << " temp_cgs: " << T_cgs 
                  << " pres: " << pgas << " dpdr: " << dpdr << " rhog: " << rhog 
                  << " vcirc: " << v_circ << " vcirc_cgs: " <<  v_circ*pmbp->punit->velocity_cgs() 
                  << " rfade (pc): " << rfade_pc << std::endl;
      }
      std::cout << "===================================================" << std::endl;
    }
    // End print info

    // Now we calculate the total initial cooling rate and set the heating rate accordingly
    Real heating_rate = psn_ti->hrate_euv;
    Real temp_unit = pmbp->punit->temperature_cgs();
    Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                  /pmbp->punit->atomic_mass_unit_cgs;
    Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                        /n_unit/n_unit;
    Real heating_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()/n_unit;
    Real rmin_heat = psn_ti->rmin_heat;
    Real rmax_heat = psn_ti->rmax_heat;
    if (global_variable::my_rank == 0) std::cout << "rmin_heat = " << psn_ti->rmin_heat << std::endl;
    if (global_variable::my_rank == 0) std::cout << "rmax_heat = " << psn_ti->rmax_heat << std::endl;

    auto &size = pmbp->pmb->mb_size;

    Real totcoolrate = 0.0;
    Real totvol = 0.0;

    if (global_variable::my_rank == 0) std::cout << "Now calculating total initial cooling rate" << std::endl;
    seed_perturb += nmkji*global_variable::my_rank;
    // Now calculate total cooling rate using a global sum
    Kokkos::parallel_reduce("PgenTotCoolRate", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &totcoolrate_, Real &totvol_) {
      // compute n,k,j,i indices of thread
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;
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

      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));

      Real x = rad/radentry;
      Real rho = DensFnDevice(x,d_arr);
      Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);

      // Calculate net cooling in between rmin_heat and rmax_heat
      // We shall only compensate for cooling in between these radii
      if (rmin_heat <= rad && rad <= rmax_heat) {
        // Calculate temperature
        Real temp_cgs = temp_unit*pgas/rho;
        Real lambda_cooling = ISMCoolFn(temp_cgs,T_floor_cool_cgs)/cooling_unit;
        Real gamma_heating = heating_rate/heating_unit;
        Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
        totvol_ += dvol;
        totcoolrate_ += dvol * rho * (rho * lambda_cooling - gamma_heating);
      }

    }, Kokkos::Sum<Real>(totcoolrate), Kokkos::Sum<Real>(totvol));
 
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &totcoolrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &totvol, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif 
    psn_ti->max_equ_heat_rate = equ_ceiling_factor * totcoolrate / totvol;


    // Calculate expected heating rate due to supernovae
    // If we only consider stellar mass enclosed within rb_out
    Real mstar_enclosed = 0.0;
    if(psn_ti->use_Hernquist_potential){
      mstar_enclosed = HernquistMass(rb_out, mstar, rstar);
    }
    else{
      mstar_enclosed = NFWMass(rb_out, mstar, rstar);
    }
    Real mdot_stellar_enclosed = psn_ti->mdot_stellar_norm*mstar_enclosed;
    Real heat_rate_sn_enclosed = psn_ti->e_sn*mstar_enclosed*psn_ti->sn1a_per_m_star;
    Real heat_rate_mdot_enclosed = (3.0/2.0)*mdot_stellar_enclosed*SQR(psn_ti->sig_v_stellar);
    

    if (global_variable::my_rank == 0) std::cout << "cooling rate = " << totcoolrate << std::endl;
    if (global_variable::my_rank == 0) std::cout << "Mean SN heating rate of halo = " << heat_rate_sn_enclosed << std::endl;
    if (global_variable::my_rank == 0) std::cout << "Mass addition rate inside the halo = " << mdot_stellar_enclosed << std::endl;
    if (global_variable::my_rank == 0) std::cout << "Stellar heating rate of halo = " << heat_rate_mdot_enclosed << std::endl;

    if(psn_ti->use_stellar_mass_loss){
      Kokkos::realloc(psn_ti->logrho_dot_slab, psn_ti->bins_heat);
      Real r_min = fmax(psn_ti->r_in, psn_ti->rb_in);
      Real ratio_slab = pow((psn_ti->rb_out/r_min), 1./(psn_ti->bins_heat+1.));
      for(int i_slab = 0; i_slab < psn_ti->bins_heat; i_slab ++){
        // Real rad_slab = r_min * pow(ratio_slab, i_slab+0.5);
        Real rad_slab_low = r_min * pow(ratio_slab, i_slab);
        Real rad_slab_upp = r_min * pow(ratio_slab, i_slab+1);

        Real mstar_enclosed = 0.0;
        if(psn_ti->use_Hernquist_potential){
          Real mstar_low = HernquistMass(rad_slab_low, mstar, rstar);
          Real mstar_upp = HernquistMass(rad_slab_upp, mstar, rstar);
          mstar_enclosed = mstar_upp - mstar_low;
        }
        else{
          Real mstar_low = NFWMass(rad_slab_low, mstar, rstar);
          Real mstar_upp = NFWMass(rad_slab_upp, mstar, rstar);
          mstar_enclosed = mstar_upp - mstar_low;
        }
        Real mdot_stellar_slab = psn_ti->mdot_stellar_norm*mstar_enclosed;
        Real vol_slab = (4./3.)*M_PI*(pow(rad_slab_upp,3)-pow(rad_slab_low,3));
        psn_ti->logrho_dot_slab.h_view(i_slab) = log10(mdot_stellar_slab/vol_slab);
      }
      psn_ti->logrho_dot_slab.template modify<HostMemSpace>();
      psn_ti->logrho_dot_slab.template sync<DevMemSpace>();
    }

    if (restart) {
      // Convert conserved to primitives
      if (pmbp->phydro != nullptr) {
        pmbp->phydro->peos->ConsToPrim(u0, w0, false, 0, n1m1, 0, n2m1, 0, n3m1);
        pmbp->phydro->CopyCons(nullptr,1);
      } else if (pmbp->pmhd != nullptr) {
        auto &bcc0_ = pmbp->pmhd->bcc0;
        auto &b0_ = pmbp->pmhd->b0;
        pmbp->pmhd->peos->ConsToPrim(u0, b0_, w0, bcc0_, false, 0, n1m1, 0, n2m1, 0, n3m1);
        pmbp->pmhd->CopyCons(nullptr,1);
      }
      if (global_variable::my_rank == 0) {
        std::cout << "UserProblem complete" << std::endl;
      }
      return;
    }

    // Set initial conditions - when not a restart
    
    // If we are starting from scratch, then we set density and pressure according to 
    // the desired entropy profile and implement hydrostatic equilibrium
    if (!rstfile_flag){
      if(!binfile_flag){
        par_for("pgen_sn_ti", DevExeSpace(), 0, nmb1, 0, n3m1, 0, n2m1, 0, n1m1,
        KOKKOS_LAMBDA(int m, int k, int j, int i) {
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

          Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));

          Real x = rad/radentry;
          Real rho = DensFnDevice(x,d_arr);
          Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);

          w0(m,IDN,k,j,i) = rho;
          w0(m,IVX,k,j,i) = 0.0;
          w0(m,IVY,k,j,i) = 0.0;
          w0(m,IVZ,k,j,i) = 0.0;
          if (eos.is_ideal) {
            w0(m,IEN,k,j,i) = pgas/gm1;
          }
          // add passive scalars
          for (int n=nfluid; n<(nfluid+nscalars); ++n) {
            w0(m,n,k,j,i) = 0.0;
          }
        });
      }
      else  { //(binfile_flag)
        ReadFromBinary(pmy_mesh_,pin);
      }


      if (is_mhd && b_ini>0.0){
        auto &b0_ = pmbp->pmhd->b0;
        auto &bcc0_ = pmbp->pmhd->bcc0;
        par_for("pgen_bondi_bfield", DevExeSpace(), 0,nmb1,0,n3m1,0,n2m1,0,n1m1,
        KOKKOS_LAMBDA(int m, int k, int j, int i) {
          b0_.x1f(m,k,j,i) = 0.0;
          if (i==n1m1) b0_.x1f(m,k,j,i+1) = 0.0;
          b0_.x2f(m,k,j,i) = 0.0;
          if (j==n2m1) b0_.x2f(m,k,j+1,i) = 0.0;
          b0_.x3f(m,k,j,i) = b_ini;
          if (k==n3m1) b0_.x3f(m,k+1,j,i) = b_ini;
          bcc0_(m,IBX,k,j,i) = 0.0;
          bcc0_(m,IBY,k,j,i) = 0.0;
          bcc0_(m,IBZ,k,j,i) = b_ini;
        });
      }

      // Convert primitives to conserved
      if (pmbp->phydro != nullptr) {
        pmbp->phydro->peos->PrimToCons(w0, u0, 0, n1m1, 0, n2m1, 0, n3m1);
      } else if (pmbp->pmhd != nullptr) {
        auto &bcc0_ = pmbp->pmhd->bcc0;
        pmbp->pmhd->peos->PrimToCons(w0, bcc0_, u0, 0, n1m1, 0, n2m1, 0, n3m1);
      }
    }

    // if rstfile_flag==true - scan data from indicated restart file
    // We use this for zooming in
    else{ 

      ReadFromRestart(pmy_mesh_,pin);
      // Convert conserved to primitives
      if (pmbp->phydro != nullptr) {
        pmbp->phydro->peos->ConsToPrim(u0, w0, false, is, ie, js, je, ks, ke);
        pmbp->phydro->CopyCons(nullptr,1);
      } else if (pmbp->pmhd != nullptr) {
        auto &bcc0_ = pmbp->pmhd->bcc0;
        auto &b0_ = pmbp->pmhd->b0;
        pmbp->pmhd->peos->ConsToPrim(u0, b0_, w0, bcc0_, false, is, ie, js, je, ks, ke);
        pmbp->pmhd->CopyCons(nullptr,1);
      }
    } // end-if condition over rstfile_flag
  } // end-if condition over hydro/MHD



  return;
}
namespace {

//----------------------------------------------------------------------------------------
//! \fn ReadFromBinary
//! \brief Read data from binary file

void ReadFromBinary(Mesh *pm, ParameterInput *pin) {
  std::cout << "Read data from binary file ..." << std::endl;
  MeshBlockPack *pmbp = pm->pmb_pack;
  IOWrapper binfile;
  // read parameters from binary file
  std::string bin_file = pin->GetString("problem", "bin_file");
  binfile.Open(bin_file.c_str(), IOWrapper::FileMode::read);

  //--- STEP 1.  All ranks read data over all MeshBlocks (5D arrays) in parallel
  std::cout << "Read data" << std::endl;
  // capture variables for kernel
  auto &indcs = pm->mb_indcs;
  // get spatial dimensions of arrays, including ghost zones
  int nmb = pmbp->nmb_thispack;
  int ng = indcs.ng;
  int nbin1 = indcs.nx1;
  int nbin2 = indcs.nx2;
  int nbin3 = indcs.nx3;
  int cells = nbin1*nbin2*nbin3;
  // calculate total number of CC variables
  hydro::Hydro* phydro = pmbp->phydro;
  mhd::MHD* pmhd = pmbp->pmhd;
  int n_vars = (pmhd != nullptr) ? pmhd->nmhd : phydro->nhydro;
  std::size_t data_size = (cells*n_vars)*sizeof(Real);

  IOWrapperSizeT headeroffset;
  // master process gets file offset
  if (global_variable::my_rank == 0) {
    headeroffset = binfile.GetPosition();
  }
#if MPI_PARALLEL_ENABLED
  // then broadcasts it
  MPI_Bcast(&headeroffset, sizeof(IOWrapperSizeT), MPI_CHAR, 0, MPI_COMM_WORLD);
#endif

  // read CC data into host array
  int mygids = pm->gids_eachrank[global_variable::my_rank];
  IOWrapperSizeT offset_myrank = headeroffset + data_size*mygids;
  IOWrapperSizeT myoffset = offset_myrank;

  HostArray5D<Real> ccin("bin-cc-in", 1, 1, 1, 1, 1);

  // calculate max/min number of MeshBlocks across all ranks
  int nbinmbs_max = pm->nmb_eachrank[0];
  int nbinmbs_min = pm->nmb_eachrank[0];
  for (int i=0; i<(global_variable::nranks); ++i) {
    nbinmbs_max = std::max(nbinmbs_max,pm->nmb_eachrank[i]);
    nbinmbs_min = std::min(nbinmbs_min,pm->nmb_eachrank[i]);
  }

  // read data for all MeshBlocks
  Kokkos::realloc(ccin, nmb, n_vars, nbin3, nbin2, nbin1);
  for (int m=0;  m<nbinmbs_max; ++m) {
    myoffset = (mygids+m)*data_size;
    // every rank has a MB to read, so read collectively
    if (m < nbinmbs_min) {
      // get ptr to cell-centered MeshBlock data
      auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                    Kokkos::ALL);
      int mbcnt = mbptr.size();
      if (binfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset) != mbcnt) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "CC data not read correctly from binary file, "
                  << "binary file is broken." << std::endl;
        exit(EXIT_FAILURE);
      }
    // some ranks are finished writing, so use non-collective write
    } else if (m < pm->nmb_thisrank) {
      // get ptr to MeshBlock data
      auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                    Kokkos::ALL);
      int mbcnt = mbptr.size();
      if (binfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset) != mbcnt) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "CC data not read correctly from binary file, "
                  << "binary file is broken." << std::endl;
        exit(EXIT_FAILURE);
      }
    }
  }

  // Copy data to device
  // Use HostMirror because subview is not contiguous
  auto w0 = (pmhd != nullptr) ? pmhd->w0 : phydro->w0;
  DvceArray5D<Real>::HostMirror host_w0 = Kokkos::create_mirror(w0);
  auto w0_slice = Kokkos::subview(host_w0, std::make_pair(0,nmb),
                  std::make_pair(0,n_vars), Kokkos::make_pair(ng,ng+nbin3),
                  Kokkos::make_pair(ng,ng+nbin2), Kokkos::make_pair(ng,ng+nbin1));
  Kokkos::deep_copy(w0_slice, ccin);
  Kokkos::deep_copy(w0, host_w0);

  binfile.Close();
  return;
}




//----------------------------------------------------------------------------------------
//! \fn ReadFromRestart
//! \brief Read data from restart file

void ReadFromRestart(Mesh *pm, ParameterInput *pin) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  ParameterInput* pinrst = new ParameterInput;
  IOWrapper resfile;
  // read parameters from restart file
  std::string rst_file = pin->GetString("problem", "rst_file");

  //--- STEP 1.  Reads header data (input file, critical variables)
  // With MPI, the input is read by every rank in parallel using MPI-IO.

  resfile.Open(rst_file.c_str(), IOWrapper::FileMode::read);
  pinrst->LoadFromFile(resfile);

  //--- STEP 2.  Root process reads list of logical locations and cost of MeshBlocks
  // Similar to data read in Mesh::BuildTreeFromRestart()

  // At this point, the restartfile is already open and the ParameterInput (input file)
  // data has already been read. Thus the file pointer is set to after <par_end>

  // following must be identical to calculation of headeroffset (excluding size of
  // ParameterInput data) in restart.cpp
  IOWrapperSizeT headersize = 3*sizeof(int) + 2*sizeof(Real)
    + sizeof(RegionSize) + 2*sizeof(RegionIndcs);
  char *headerdata = new char[headersize];

  if (global_variable::my_rank == 0) { // the master process reads the header data
    if (resfile.Read_bytes(headerdata, 1, headersize) != headersize) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Header size read from restart file is incorrect, "
                << "restart file is broken." << std::endl;
      exit(EXIT_FAILURE);
    }
  }

#if MPI_PARALLEL_ENABLED
  // then broadcast the header data
  MPI_Bcast(headerdata, headersize, MPI_CHAR, 0, MPI_COMM_WORLD);
#endif

  // get old mesh data, time and cycle, max_level is useful for adaptive mesh
  // Now copy mesh data read from restart file into Mesh variables. Order of variables
  // set by Write()'s in restart.cpp
  // Note this overwrites size and indices initialized in Mesh constructor.
  IOWrapperSizeT hdos = 0;
  int nmb_total = 0;
  std::memcpy(&nmb_total, &(headerdata[hdos]), sizeof(int));
  delete [] headerdata;

  // allocate memory for lists read from restart
  LogicalLocation *lloc_eachmb = new LogicalLocation[nmb_total];

  // allocate idlist buffer and read list of logical locations and cost
  IOWrapperSizeT listsize = sizeof(LogicalLocation) + sizeof(float);
  char *idlist = new char[listsize*nmb_total];
  if (global_variable::my_rank == 0) { // only the master process reads the ID list
    if (resfile.Read_bytes(idlist,listsize,nmb_total) !=
        static_cast<unsigned int>(nmb_total)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Incorrect number of MeshBlocks in restart file; "
                << "restart file is broken." << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
#if MPI_PARALLEL_ENABLED
  // then broadcast the ID list
  MPI_Bcast(idlist, listsize*nmb_total, MPI_CHAR, 0, MPI_COMM_WORLD);
#endif

  int current_level = pm->root_level;
  // everyone sets the logical location and cost lists based on bradcasted data
  int os = 0;
  for (int i=0; i<nmb_total; i++) {
    std::memcpy(&(lloc_eachmb[i]), &(idlist[os]), sizeof(LogicalLocation));
    os += sizeof(LogicalLocation);
  }
  for (int i=0; i<nmb_total; i++) {
    if (lloc_eachmb[i].level > current_level) current_level = lloc_eachmb[i].level;
  }
  delete [] idlist;
  delete [] lloc_eachmb;
  Real rst_max_level = current_level;

  //--- STEP 3.  All ranks read data over all MeshBlocks (5D arrays) in parallel
  // Similar to data read in ProblemGenerator constructor for restarts
  // Only work for hydro and mhd now

  // capture variables for kernel
  auto &indcs = pm->mb_indcs;
  // get spatial dimensions of arrays, including ghost zones
  int nmb = pmbp->nmb_thispack;
  int nout1 = indcs.nx1 + 2*(indcs.ng);
  int nout2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int nout3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
  // calculate total number of CC variables
  hydro::Hydro* phydro = pmbp->phydro;
  mhd::MHD* pmhd = pmbp->pmhd;
  int nhydro = 0, nmhd = 0;
  if (phydro != nullptr) {
    nhydro = phydro->nhydro + pinrst->GetOrAddInteger("hydro","nscalars",0);
  }
  if (pmhd != nullptr) {
    nmhd = pmhd->nmhd + pinrst->GetOrAddInteger("mhd","nscalars",0);
  }

  // root process reads size of CC and FC data arrays from restart file
  IOWrapperSizeT variablesize = sizeof(IOWrapperSizeT);
  char *variabledata = new char[variablesize];
  if (global_variable::my_rank == 0) { // the master process reads the variables data
    if (resfile.Read_bytes(variabledata, 1, variablesize) != variablesize) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Variable data size read from restart file is incorrect, "
                << "restart file is broken." << std::endl;
      exit(EXIT_FAILURE);
    }
  }
#if MPI_PARALLEL_ENABLED
  // then broadcast the datasize information
  MPI_Bcast(variabledata, variablesize, MPI_CHAR, 0, MPI_COMM_WORLD);
#endif

  IOWrapperSizeT data_size;
  std::memcpy(&data_size, &(variabledata[0]), sizeof(IOWrapperSizeT));

  IOWrapperSizeT headeroffset;
  // master process gets file offset
  if (global_variable::my_rank == 0) {
    headeroffset = resfile.GetPosition();
  }
#if MPI_PARALLEL_ENABLED
  // then broadcasts it
  MPI_Bcast(&headeroffset, sizeof(IOWrapperSizeT), MPI_CHAR, 0, MPI_COMM_WORLD);
#endif

  // read CC data into host array
  int mygids = pm->gids_eachrank[global_variable::my_rank];
  IOWrapperSizeT offset_myrank = headeroffset + data_size*mygids;
  IOWrapperSizeT myoffset = offset_myrank;
  IOWrapperSizeT var_offset = 0;

  HostArray5D<Real> ccin("rst-cc-in", 1, 1, 1, 1, 1);
  HostFaceFld4D<Real> fcin("rst-fc-in", 1, 1, 1, 1);

  // calculate max/min number of MeshBlocks across all ranks
  int noutmbs_max = pm->nmb_eachrank[0];
  int noutmbs_min = pm->nmb_eachrank[0];
  for (int i=0; i<(global_variable::nranks); ++i) {
    noutmbs_max = std::max(noutmbs_max,pm->nmb_eachrank[i]);
    noutmbs_min = std::min(noutmbs_min,pm->nmb_eachrank[i]);
  }

  if (phydro != nullptr) {
    Kokkos::realloc(ccin, nmb, nhydro, nout3, nout2, nout1);
    for (int m=0;  m<noutmbs_max; ++m) {
      myoffset = headeroffset + var_offset +
                 GIDConvert(mygids+m,rst_max_level,pm,pin)*data_size;
      // every rank has a MB to read, so read collectively
      if (m < noutmbs_min) {
        // get ptr to cell-centered MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC hydro data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }

      // some ranks are finished writing, so use non-collective write
      } else if (m < pm->nmb_thisrank) {
        // get ptr to MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC hydro data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
      }
    }
    // Copy data to device
    // Use HostMirror because subview is not contiguous
    DvceArray5D<Real>::HostMirror host_u0 = Kokkos::create_mirror(phydro->u0);
    auto u0_slice = Kokkos::subview(host_u0, std::make_pair(0,nmb),
                    std::make_pair(0,nhydro), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
    Kokkos::deep_copy(u0_slice, ccin);
    Kokkos::deep_copy(phydro->u0, host_u0);
    var_offset += nout1*nout2*nout3*nhydro*sizeof(Real); // hydro u0
  }

  if (pmhd != nullptr) {
    Kokkos::realloc(ccin, nmb, nmhd, nout3, nout2, nout1);
    for (int m=0;  m<noutmbs_max; ++m) {
      myoffset = headeroffset + var_offset +
                 GIDConvert(mygids+m,rst_max_level,pm,pin)*data_size;
      // every rank has a MB to read, so read collectively
      if (m < noutmbs_min) {
        // get ptr to cell-centered MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                   Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC mhd data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
      // some ranks are finished writing, so use non-collective write
      } else if (m < pm->nmb_thisrank) {
        // get ptr to MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC mhd data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
      }
    }
    // Copy data to device
    // Use HostMirror because subview is not contiguous
    DvceArray5D<Real>::HostMirror host_u0 = Kokkos::create_mirror(pmhd->u0);
    auto u0_slice = Kokkos::subview(host_u0, std::make_pair(0,nmb),
                    std::make_pair(0,nmhd), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
    Kokkos::deep_copy(u0_slice, ccin);
    Kokkos::deep_copy(pmhd->u0, host_u0);

    var_offset += nout1*nout2*nout3*nmhd*sizeof(Real);   // mhd u0

    Kokkos::realloc(fcin.x1f, nmb, nout3, nout2, nout1+1);
    Kokkos::realloc(fcin.x2f, nmb, nout3, nout2+1, nout1);
    Kokkos::realloc(fcin.x3f, nmb, nout3+1, nout2, nout1);
    // read FC data into host array, again one MeshBlock at a time
    for (int m=0;  m<noutmbs_max; ++m) {
      myoffset = headeroffset + var_offset +
                 GIDConvert(mygids+m,rst_max_level,pm,pin)*data_size;
      // every rank has a MB to write, so write collectively
      if (m < noutmbs_min) {
        // get ptr to x1-face field
        auto x1fptr = Kokkos::subview(fcin.x1f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        int fldcnt = x1fptr.size();

        if (resfile.Read_Reals_at_all(x1fptr.data(), fldcnt, myoffset) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x1f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);

        // get ptr to x2-face field
        auto x2fptr = Kokkos::subview(fcin.x2f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        fldcnt = x2fptr.size();

        if (resfile.Read_Reals_at_all(x2fptr.data(), fldcnt, myoffset) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x2f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);

        // get ptr to x3-face field
        auto x3fptr = Kokkos::subview(fcin.x3f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        fldcnt = x3fptr.size();

        if (resfile.Read_Reals_at_all(x3fptr.data(), fldcnt, myoffset) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x3f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);
      } else if (m < pm->nmb_thisrank) {
        // get ptr to x1-face field
        auto x1fptr = Kokkos::subview(fcin.x1f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        int fldcnt = x1fptr.size();

        if (resfile.Read_Reals_at(x1fptr.data(), fldcnt, myoffset) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x1f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);

        // get ptr to x2-face field
        auto x2fptr = Kokkos::subview(fcin.x2f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        fldcnt = x2fptr.size();

        if (resfile.Read_Reals_at(x2fptr.data(), fldcnt, myoffset) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x2f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);

        // get ptr to x3-face field
        auto x3fptr = Kokkos::subview(fcin.x3f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        fldcnt = x3fptr.size();

        if (resfile.Read_Reals_at(x3fptr.data(), fldcnt, myoffset) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x3f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);
      }
    }
    Kokkos::deep_copy(Kokkos::subview(pmhd->b0.x1f, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL), fcin.x1f);
    Kokkos::deep_copy(Kokkos::subview(pmhd->b0.x2f, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL), fcin.x2f);
    Kokkos::deep_copy(Kokkos::subview(pmhd->b0.x3f, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL), fcin.x3f);
    offset_myrank += (nout1+1)*nout2*nout3*sizeof(Real);    // mhd b0.x1f
    offset_myrank += nout1*(nout2+1)*nout3*sizeof(Real);    // mhd b0.x2f
    offset_myrank += nout1*nout2*(nout3+1)*sizeof(Real);    // mhd b0.x3f
    myoffset = offset_myrank;
  }

  resfile.Close();
  delete pinrst;
  return;
}

//----------------------------------------------------------------------------------------
//! \fn GIDConvert
//! \brief Converts the global ID of a MeshBlock to a new id for reading restart file
int GIDConvert(int id, int rst_max_level, Mesh *pm, ParameterInput *pin) {
  int rst_level = pin->GetOrAddInteger("problem", "rst_level", 0);
  int num_level = rst_max_level - rst_level - pm->root_level;
  int octau = 7*num_level+8; // one eighth of the box
  int newid = id+((id/octau)*6+7)*rst_level;
  // TODO(@mhguo): tmp cout!
  //std::cout << "GIDConvert: " << id << " " << newid << std::endl;
  return newid;
}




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

  auto &w0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;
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

  Real cool_subfactor = psn_ti->cool_subfac; // ratio between cooling time and dt used for time stepping

  // For applying density ceiling
  bool use_dens_ceiling = psn_ti->use_dens_ceiling;
  Real dens_ceiling = psn_ti->dens_ceiling;

  Real &rbin = psn_ti->rb_in;
  Real &rin = psn_ti->r_in;
  Real &rbout = psn_ti->rb_out;
  Real r_width_cool = psn_ti->r_width_cool; // parameter for window function to be applied on the cooling

  Real T_floor_cool_cgs = psn_ti->T_floor_cool*pmbp->punit->temperature_cgs();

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

    Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));
    Real r_min = fmax(rin, rbin);
    Real window = 1.0;

    // We taper off cooling at boundary/sink zones using a smooth function
    if (rad > rbout){
      Real abs_r = (rad/rbout -1.0)/(r_width_cool/rbout);
      window = exp(-abs_r * abs_r);
    }
    else if (rad <= r_min){
      window = SQR(sin(0.5*M_PI*(rad/r_min)));
    }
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

    Real lambda_cooling = ISMCoolFn(temp,T_floor_cool_cgs)/cooling_unit;
    Real gamma_heating = heating_rate/heating_unit;

    // add a tiny number
    // Add the weighting function here - maybe have a boolean flag to switch it on
    Real cooling_heating = FLT_MIN + window * fabs(w0(m,IDN,k,j,i) *
                            (w0(m,IDN,k,j,i) * lambda_cooling - gamma_heating));

    if(use_dens_ceiling && (w0(m,IDN,k,j,i) > dens_ceiling)) cooling_heating = FLT_MIN;

    // We can subcycle the cooling for gas within r_min,
    // so set its cooling rate to FLT_MIN in this function
    if (rad < r_min){
      cooling_heating   = FLT_MIN;
    }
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

  // Add acceleration due to gravity
  AddAccel(pm,bdt,u0,w0,eos_data);

  if (psn_ti->cool_subc) {
    // if (global_variable::my_rank == 0) std::cout << "AddISMCooling" << std::endl;
    AddISMCooling(pm,bdt,u0,w0,eos_data);
  }
  if (psn_ti->use_sn_heating) AddSNHeating(pm,bdt,u0,w0,eos_data);

  if (psn_ti->use_stellar_mass_loss) AddStellarMdot(pm,bdt,u0,w0,eos_data);

  if (psn_ti->use_equ_heating) AddEquHeating(pm,bdt,u0,w0,eos_data);

  if (psn_ti->use_mdot_heating) AddMdotHeating(pm,bdt,u0,w0,eos_data);

  if (psn_ti->use_temp_ceiling) ApplyTempCeiling(pm,bdt,u0,w0,eos_data);

  return;
}

//----------------------------------------------------------------------------------------
//! \fn RadialBoundary
//! \brief Sets boundary condition on surfaces of computational domain and radial regions
// 3 options - initial, fixed and outflow
void RadialBoundary(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  int &ng = indcs.ng;
  int &is = indcs.is; int &ie = indcs.ie, nx1 = indcs.nx1;
  int &js = indcs.js; int &je = indcs.je, nx2 = indcs.nx2;
  int &ks = indcs.ks; int &ke = indcs.ke, nx3 = indcs.nx3;
  int n1 = nx1 + 2*ng;
  int n2 = (nx2 > 1)? (nx2 + 2*ng) : 1;
  int n3 = (nx3 > 1)? (nx3 + 2*ng) : 1;

  int nmb = pmbp->nmb_thispack;
  auto u0_ = (pmbp->pmhd != nullptr) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
  auto u1_ = (pmbp->pmhd != nullptr) ? pmbp->pmhd->u1 : pmbp->phydro->u1;
  auto w0_ = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;
  bool is_mhd = false;
  DvceArray5D<Real> bcc;
  if (pmbp->pmhd != nullptr) {
    is_mhd = true;
    // TODO(@mhguo) using bcc is not good here because b0 is already updated
    bcc = pmbp->pmhd->bcc0;
  }
  auto &mb_bcs = pmbp->pmb->mb_bcs;
  int nvar = u0_.extent_int(1);

  auto &d_arr = psn_ti->dens_arr;


  int bins_heat = psn_ti->bins_heat;
  Real logr0 = psn_ti->logr_heat;
  Real logh = psn_ti->logh_heat;

  std::string bc_flag = psn_ti->user_bc_flag;
  int bc_num = 0;
  if (bc_flag == "initial") {
    bc_num = 1;
  } 
  else if (bc_flag == "fixed_outer") {
    bc_num = 2;
  } 
  else if (bc_flag == "fixed_both") {
    bc_num = 3;
  } 
  else if (bc_flag == "outflow") {
    bc_num = 4;
  } 
  else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "Unknown boundary condition flag: " << bc_flag
              << std::endl;
    std::exit(EXIT_FAILURE);
  }

  if (psn_ti->r_in_new < psn_ti->r_in_old) {
    Real t_now = pm->time-psn_ti->r_in_beg_t;
    if (t_now<=0.0) {
      psn_ti->r_in = psn_ti->r_in_old;
    } else if (t_now < psn_ti->r_in_sof_t) {
      Real t_ratio = t_now/psn_ti->r_in_sof_t;
      Real &rinold = psn_ti->r_in_old;
      Real &rinnew = psn_ti->r_in_new;
      //psn_ti->r_in = std::pow(rinnew,t_ratio)*std::pow(rinold,(1.0-t_ratio));
      psn_ti->r_in = rinnew*t_ratio+rinold*(1.0-t_ratio);
    } else {
      psn_ti->r_in = psn_ti->r_in_new;
    }
  }

  Real &gamma=psn_ti->gamma;
  Real gm1=(psn_ti->gamma-1.0);
  Real &radentry = psn_ti->rad_entry;
  Real &k0 = psn_ti->k0_entry;
  Real &xi = psn_ti->xi_entry;
  Real &rbin = psn_ti->rb_in;
  Real &rbout = psn_ti->rb_out;
  Real &rin = psn_ti->r_in;
  Real &sinkd = psn_ti->sink_d;
  Real &sinkt = psn_ti->sink_t;
  Real sinke = sinkd*sinkt/(gamma-1.0);

  Real dtfloor = psn_ti->sink_dt_floor;

  if (bc_num == 1 || bc_num == 2) {
    par_for("initial_radial", DevExeSpace(),0,nmb-1,ks-ng,ke+ng,js-ng,je+ng,is-ng,ie+ng,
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

      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));

      Real x = rad/radentry;
      Real rho = DensFnDevice(x,d_arr);
      Real eint = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma)/gm1;
      
      // apply initial conditions to boundary cells
      if (rad < rbin || rad > rbout) {
        HydCons1D u;
        if (is_mhd) {
          MHDPrim1D w;
          w.d  = rho;
          w.vx = 0.0;
          w.vy = 0.0;
          w.vz = 0.0;
          w.e  = eint;
          // load cell-centered fields into primitive state
          w.bx = bcc(m,IBX,k,j,i);
          w.by = bcc(m,IBY,k,j,i);
          w.bz = bcc(m,IBZ,k,j,i);

          // call p2c function
          SingleP2C_IdealMHD(w, u);
        } else {
          HydPrim1D w;
          w.d  = rho;
          w.vx = 0.0;
          w.vy = 0.0;
          w.vz = 0.0;
          w.e  = eint;
          // call p2c function
          SingleP2C_IdealHyd(w, u);
        }
        // store conserved quantities in 3D array
        if ((bc_num == 1) || (bc_num == 2 && rad > rbout)){
          u0_(m,IDN,k,j,i) = u.d;
          u0_(m,IM1,k,j,i) = u.mx;
          u0_(m,IM2,k,j,i) = u.my;
          u0_(m,IM3,k,j,i) = u.mz;
          u0_(m,IEN,k,j,i) = u.e;
        }
      }
      // Apply sink BC
      if (rad < rin) {
        u0_(m,IDN,k,j,i) = sinkd;
        u0_(m,IEN,k,j,i) = sinke;
        u0_(m,IM1,k,j,i) = 0.0;
        u0_(m,IM2,k,j,i) = 0.0;
        u0_(m,IM3,k,j,i) = 0.0;
      }
    });
  }

  if (bc_num==3) {
    par_for("fixed_radial", DevExeSpace(),0,nmb-1,ks-ng,ke+ng,js-ng,je+ng,is-ng,ie+ng,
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

      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));

      // apply initial conditions to boundary cells
      // Only outer boundary is set to constant
      if (rad > rbout || rad < rbin) {
        // store conserved quantities in 3D array
        u0_(m,IDN,k,j,i) = u1_(m,IDN,k,j,i);
        u0_(m,IM1,k,j,i) = u1_(m,IM1,k,j,i);
        u0_(m,IM2,k,j,i) = u1_(m,IM2,k,j,i);
        u0_(m,IM3,k,j,i) = u1_(m,IM3,k,j,i);
        u0_(m,IEN,k,j,i) = u1_(m,IEN,k,j,i);
      }
      // Apply sink BC
      if (rad < rin) {
        u0_(m,IDN,k,j,i) = sinkd;
        u0_(m,IEN,k,j,i) = sinke;
        u0_(m,IM1,k,j,i) = 0.0;
        u0_(m,IM2,k,j,i) = 0.0;
        u0_(m,IM3,k,j,i) = 0.0;
      }
    });
  }

  if (pmbp->pmhd != nullptr) {
    auto b0 = pmbp->pmhd->b0;
    par_for("bfield_radial", DevExeSpace(),0,nmb-1,ks-ng,ke+ng,js-ng,je+ng,is-ng,ie+ng,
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

      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));

      if (rad < rin) {
        Real va1_ceil = size.d_view(m).dx1/dtfloor;
        Real va2_ceil = size.d_view(m).dx2/dtfloor;
        Real va3_ceil = size.d_view(m).dx3/dtfloor;
        Real bx = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
        Real by = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
        Real bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
        u0_(m,IDN,k,j,i) = fmax(u0_(m,IDN,k,j,i),SQR(bx/va1_ceil));
        u0_(m,IDN,k,j,i) = fmax(u0_(m,IDN,k,j,i),SQR(by/va2_ceil));
        u0_(m,IDN,k,j,i) = fmax(u0_(m,IDN,k,j,i),SQR(bz/va3_ceil));
        Real dens = u0_(m,IDN,k,j,i);
        Real etot = dens*sinkt/gm1 + 0.5*(SQR(bx) + SQR(by) + SQR(bz));
        u0_(m,IEN,k,j,i) = etot;
      }
    });

    // outflow condition
    par_for("outflow_bfield_x1", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n2-1),0,(ng-1),
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
        b0.x1f(m,k,j,is-i-1) = b0.x1f(m,k,j,is);
        b0.x2f(m,k,j,is-i-1) = b0.x2f(m,k,j,is);
        if (j == n2-1) {b0.x2f(m,k,j+1,is-i-1) = b0.x2f(m,k,j+1,is);}
        b0.x3f(m,k,j,is-i-1) = b0.x3f(m,k,j,is);
        if (k == n3-1) {b0.x3f(m,k+1,j,is-i-1) = b0.x3f(m,k+1,j,is);}
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
        b0.x1f(m,k,j,ie+i+2) = b0.x1f(m,k,j,ie+1);
        b0.x2f(m,k,j,ie+i+1) = b0.x2f(m,k,j,ie);
        if (j == n2-1) {b0.x2f(m,k,j+1,ie+i+1) = b0.x2f(m,k,j+1,ie);}
        b0.x3f(m,k,j,ie+i+1) = b0.x3f(m,k,j,ie);
        if (k == n3-1) {b0.x3f(m,k+1,j,ie+i+1) = b0.x3f(m,k+1,j,ie);}
      }
    });

    par_for("outflow_bfield_x2", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(ng-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
        b0.x1f(m,k,js-j-1,i) = b0.x1f(m,k,js,i);
        if (i == n1-1) {b0.x1f(m,k,js-j-1,i+1) = b0.x1f(m,k,js,i+1);}
        b0.x2f(m,k,js-j-1,i) = b0.x2f(m,k,js,i);
        b0.x3f(m,k,js-j-1,i) = b0.x3f(m,k,js,i);
        if (k == n3-1) {b0.x3f(m,k+1,js-j-1,i) = b0.x3f(m,k+1,js,i);}
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
        b0.x1f(m,k,je+j+1,i) = b0.x1f(m,k,je,i);
        if (i == n1-1) {b0.x1f(m,k,je+j+1,i+1) = b0.x1f(m,k,je,i+1);}
        b0.x2f(m,k,je+j+2,i) = b0.x2f(m,k,je+1,i);
        b0.x3f(m,k,je+j+1,i) = b0.x3f(m,k,je,i);
        if (k == n3-1) {b0.x3f(m,k+1,je+j+1,i) = b0.x3f(m,k+1,je,i);}
      }
    });

    par_for("outflow_bfield_x3", DevExeSpace(),0,(nmb-1),0,(ng-1),0,(n2-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
        b0.x1f(m,ks-k-1,j,i) = b0.x1f(m,ks,j,i);
        if (i == n1-1) {b0.x1f(m,ks-k-1,j,i+1) = b0.x1f(m,ks,j,i+1);}
        b0.x2f(m,ks-k-1,j,i) = b0.x2f(m,ks,j,i);
        if (j == n2-1) {b0.x2f(m,ks-k-1,j+1,i) = b0.x2f(m,ks,j+1,i);}
        b0.x3f(m,ks-k-1,j,i) = b0.x3f(m,ks,j,i);
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
        b0.x1f(m,ke+k+1,j,i) = b0.x1f(m,ke,j,i);
        if (i == n1-1) {b0.x1f(m,ke+k+1,j,i+1) = b0.x1f(m,ke,j,i+1);}
        b0.x2f(m,ke+k+1,j,i) = b0.x2f(m,ke,j,i);
        if (j == n2-1) {b0.x2f(m,ke+k+1,j+1,i) = b0.x2f(m,ke,j+1,i);}
        b0.x3f(m,ke+k+2,j,i) = b0.x3f(m,ke+1,j,i);
      }
    });
  }

  // fixed condition: do nothing
  // if (bc_flag == "fixed") {}
  // outflow condition
  if (bc_num == 4) {
    // ConsToPrim over all ghost zones *and* at the innermost/outermost X1-active zones
    // of Meshblocks, even if Meshblock face is not at the edge of computational domain
    if (pmbp->phydro != nullptr) {
      pmbp->phydro->peos->ConsToPrim(u0_,w0_,false,is-ng,is,0,(n2-1),0,(n3-1));
      pmbp->phydro->peos->ConsToPrim(u0_,w0_,false,ie,ie+ng,0,(n2-1),0,(n3-1));
      pmbp->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),js-ng,js,0,(n3-1));
      pmbp->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),je,je+ng,0,(n3-1));
      pmbp->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ks-ng,ks);
      pmbp->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ke,ke+ng);
    } else if (pmbp->pmhd != nullptr) {
      auto &b0 = pmbp->pmhd->b0;
      auto &bcc = pmbp->pmhd->bcc0;
      pmbp->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,is-ng,is,0,(n2-1),0,(n3-1));
      pmbp->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,ie,ie+ng,0,(n2-1),0,(n3-1));
      pmbp->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),js-ng,js,0,(n3-1));
      pmbp->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),je,je+ng,0,(n3-1));
      pmbp->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),0,(n2-1),ks-ng,ks);
      pmbp->pmhd->peos->ConsToPrim(u0_,b0,w0_,bcc,false,0,(n1-1),0,(n2-1),ke,ke+ng);
    }
    // Set X1-BCs on w0 if Meshblock face is at the edge of computational domain
    par_for("outflow_hydro_x1", DevExeSpace(),0,(nmb-1),0,(nvar-1),0,(n3-1),0,(n2-1),
    KOKKOS_LAMBDA(int m, int n, int k, int j) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
        for (int i=0; i<ng; ++i) {
          w0_(m,n,k,j,is-i-1) = w0_(m,n,k,j,is);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
        for (int i=0; i<ng; ++i) {
          w0_(m,n,k,j,ie+i+1) = w0_(m,n,k,j,ie);
        }
      }
    });
    // Set X2-BCs on w0 if Meshblock face is at the edge of computational domain
    par_for("outflow_hydro_x2", DevExeSpace(),0,(nmb-1),0,(nvar-1),0,(n3-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int n, int k, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
        for (int j=0; j<ng; ++j) {
          w0_(m,n,k,js-j-1,i) = w0_(m,n,k,js,i);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
        for (int j=0; j<ng; ++j) {
          w0_(m,n,k,je+j+1,i) = w0_(m,n,k,je,i);
        }
      }
    });
    // Set X3-BCs on w0 if Meshblock face is at the edge of computational domain
    par_for("outflow_hydro_x3", DevExeSpace(),0,(nmb-1),0,(nvar-1),0,(n2-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int n, int j, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          w0_(m,n,ks-k-1,j,i) = w0_(m,n,ks,j,i);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          w0_(m,n,ke+k+1,j,i) = w0_(m,n,ke,j,i);
        }
      }
    });
    // PrimToCons on X1, X2, X3 ghost zones
    if (pmbp->phydro != nullptr) {
      pmbp->phydro->peos->PrimToCons(w0_,u0_,is-ng,is-1,0,(n2-1),0,(n3-1));
      pmbp->phydro->peos->PrimToCons(w0_,u0_,ie+1,ie+ng,0,(n2-1),0,(n3-1));
      pmbp->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),js-ng,js-1,0,(n3-1));
      pmbp->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),je+1,je+ng,0,(n3-1));
      pmbp->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ks-ng,ks-1);
      pmbp->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ke+1,ke+ng);
    } else if (pmbp->pmhd != nullptr) {
      auto &bcc0_ = pmbp->pmhd->bcc0;
      pmbp->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,is-ng,is-1,0,(n2-1),0,(n3-1));
      pmbp->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,ie+1,ie+ng,0,(n2-1),0,(n3-1));
      pmbp->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),js-ng,js-1,0,(n3-1));
      pmbp->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),je+1,je+ng,0,(n3-1));
      pmbp->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),0,(n2-1),ks-ng,ks-1);
      pmbp->pmhd->peos->PrimToCons(w0_,bcc0_,u0_,0,(n1-1),0,(n2-1),ke+1,ke+ng);
    }
  }

  return;
}


void AddAccel(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
              const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
              // const DvceArray5D<Real> &bcc, const AthenaArray<Real> &rad_arr,
              // const AthenaArray<Real> &press_arr, const AthenaArray<Real> &mom_arr)
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pmbp->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmbp->nmb_thispack - 1;
  auto size = pmbp->pmb->mb_size;
  Real &mbh = psn_ti->m_bh;
  Real &mstar = psn_ti->m_star;
  Real &rstar = psn_ti->r_star;
  Real &mdm = psn_ti->m_dm;
  Real &rdm = psn_ti->r_dm;
  Real &rin = psn_ti->r_in;
  Real &rbin = psn_ti->rb_in;
  Real r_min = fmax(rbin,rin);
  Real grav = pmbp->punit->grav_constant();

  bool use_hernquist = psn_ti->use_Hernquist_potential;

  par_for("accel", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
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

    Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));

    Real accel = 0.0;
    if(use_hernquist){
      accel = AccelerationHernquist(rad,mbh,mstar,rstar,mdm,rdm,grav);
    }
    else{
      accel = AccelerationNFW(rad,mbh,mstar,rstar,mdm,rdm,grav);
    }
    if (rad < r_min) {
      // Potential = -GM/(r^2+r_a^2*exp(-r^2/r_a^2))^0.5
      Real r_a = 0.5*r_min;
      Real fac = exp(-rad*rad/r_a/r_a);
      accel *= rad*rad*rad*(1-fac)/pow(rad*rad+r_a*r_a*fac,1.5);
    }
    Real dmomr = bdt*w0(m,IDN,k,j,i)*accel;
    Real dmomx1 = dmomr*x1v/rad;
    Real dmomx2 = dmomr*x2v/rad;
    Real dmomx3 = dmomr*x3v/rad;
    Real denergy = bdt*w0(m,IDN,k,j,i)*accel/rad*
                  (w0(m,IVX,k,j,i)*x1v+w0(m,IVY,k,j,i)*x2v+w0(m,IVZ,k,j,i)*x3v);

    u0(m,IM1,k,j,i) += dmomx1;
    u0(m,IM2,k,j,i) += dmomx2;
    u0(m,IM3,k,j,i) += dmomx3;
    u0(m,IEN,k,j,i) += denergy;
  });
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

  Real r_width_cool = psn_ti->r_width_cool; // parameter for window function to be applied on the cooling
  Real &rbin = psn_ti->rb_in;
  Real &rin = psn_ti->r_in;
  Real &rbout = psn_ti->rb_out;

  // For applying density ceiling
  bool use_dens_ceiling = psn_ti->use_dens_ceiling;
  Real dens_ceiling = psn_ti->dens_ceiling;

  Real T_floor_cool_cgs = psn_ti->T_floor_cool*pmbp->punit->temperature_cgs();

  int nsubcycle=0, nsubcycle_count=0;
  Kokkos::parallel_reduce("cooling", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, int &sum0, int &sum1) {
    // compute m,k,j,i indices of thread and call function
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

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

    Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));

    Real r_min = fmax(rin, rbin);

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

    Real window = 1.0;

    // We taper off cooling at boundary/sink zones using a smooth function
    if (rad > rbout){
      Real abs_r = (rad/rbout -1.0)/(r_width_cool/rbout);
      window = exp(-abs_r * abs_r);
    }
    else if (rad <= r_min){
      window = SQR(sin(0.5*M_PI*(rad/r_min)));
    }
    while (sub_cycling) {
      Real lambda_cooling = ISMCoolFn(temp*temp_unit, T_floor_cool_cgs)/cooling_unit;
      Real cooling_heating =  window * dens * (dens * lambda_cooling - gamma_heating);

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
        SingleC2P_IdealHyd(u, eos_data, w, dfloor_used, efloor_used, tfloor_used);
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
  // Perform and MPI_allreduce only when we want to print this output
  if (psn_ti->ndiag>0 && pm->ncycle % psn_ti->ndiag == 0) {
  #if MPI_PARALLEL_ENABLED
    int* pnsubcycle = &(nsubcycle);
    int* pnsubcycle_count = &(nsubcycle_count);
    MPI_Allreduce(MPI_IN_PLACE, pnsubcycle, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, pnsubcycle_count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  #endif
    if (global_variable::my_rank == 0) {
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
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  // Real temp_unit = pmbp->punit->temperature_cgs();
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
  // Perform and MPI_allreduce only when we want to print this output
  if (psn_ti->ndiag>0 && pm->ncycle % psn_ti->ndiag == 0) {
  #if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &nceiling_count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  #endif
    if (global_variable::my_rank == 0) {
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
// Develop this later
void UserHistOutput(HistoryData *pdata, Mesh *pm) {
  const int nhist_user = 12;
  pdata->nhist = nhist_user;
    // std::cout << "nhist = " << pdata->nhist << std::endl;
  if (pdata->nhist > NHISTORY_VARIABLES) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "User history function specified pdata->nhist larger than"
              << " NHISTORY_VARIABLES" << std::endl;
    exit(EXIT_FAILURE);
  }
  const char *data_label[nhist_user] = {
    "Mtot", "Etot ", "Coolr ", "Mdot_in", "Edot_in ", "Mdot_out ", "Edot_out ", 
    "Mtot_scalar1 ", "Mtot_scalar2 ", "Mdot_sn ", "Heatr_sn ", "Edot_equ "
  };
  for (int n=0; n<nhist_user; ++n) {
    pdata->label[n] = data_label[n];
  }

  const EOS_Data &eos = (pm->pmb_pack->pmhd != nullptr) ?
                  pm->pmb_pack->pmhd->peos->eos_data : pm->pmb_pack->phydro->peos->eos_data;
  Real use_e = eos.use_e;
  Real gm1 = eos.gamma - 1.0;
  Real gamma = eos.gamma;
  // capture class variables for kernel
  auto pmbp = pm->pmb_pack;
  auto &w0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;
  auto &u0_ = (pmbp->pmhd != nullptr) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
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
  // // int bins_heat  = psn_ti->bins_heat; // number of slabs into which SN will be distributed
  Real &rbin = psn_ti->rb_in;
  Real &rin = psn_ti->r_in;
  Real &rbout = psn_ti->rb_out;
  Real r_width_cool = psn_ti->r_width_cool; // parameter for window function to be applied on the cooling

  // // For calculating the cooling rate
  Real temp_unit = pm->pmb_pack->punit->temperature_cgs();
  Real n_unit = pm->pmb_pack->punit->density_cgs()/pm->pmb_pack->punit->mu()
                /pm->pmb_pack->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pm->pmb_pack->punit->pressure_cgs()/pm->pmb_pack->punit->time_cgs()
                      /n_unit/n_unit;
  Real T_floor_cool_cgs = psn_ti->T_floor_cool*pm->pmb_pack->punit->temperature_cgs();
  Real T_cold = psn_ti->T_cold;
  Real T_hot  = psn_ti->T_hot;

  int &nscalars = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->nscalars : pmbp->phydro->nscalars;
  int &nfluid = (pmbp->pmhd != nullptr) ? pmbp->pmhd->nmhd : pmbp->phydro->nhydro;

  Kokkos::parallel_reduce("UserHistSums",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum) {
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

    Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));
    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

    Real dens=1.0, temp = 1.0, eint = 1.0, ekin=1.0, etot = 1.0; 

    dens = w0(m,IDN,k,j,i);
    Real velx = w0(m,IVX,k,j,i);
    Real vely = w0(m,IVY,k,j,i);
    Real velz = w0(m,IVZ,k,j,i);

    Real dx = size.d_view(m).dx1;
    Real dy = size.d_view(m).dx2;
    Real dz = size.d_view(m).dx3;

    dens = w0(m,IDN,k,j,i);
    Real Mtot = dens*vol;
    // add passive scalars
    Real Mtot_scalar1 = 0.0;
    Real Mtot_scalar2 = 0.0;
    if(nscalars>=1){
      Mtot_scalar1 = w0(m,nfluid,  k,j,i)*u0_(m,IDN,k,j,i)*vol;
    }
    if (nscalars>=2){
      Mtot_scalar2 = w0(m,nfluid+1,k,j,i)*u0_(m,IDN,k,j,i)*vol;
    } 
    Real velr = (velx*x1v+vely*x2v+velz*x3v)/rad;
    //Real momsqr = SQR(u0_(m,IM1,k,j,i))+SQR(u0_(m,IM2,k,j,i))+SQR(u0_(m,IM3,k,j,i));
    //Real temp = gm1 * (u0_(m,IEN,k,j,i) - momsqr/u0_(m,IDN,k,j,i)) / u0_(m,IDN,k,j,i);
    if (use_e) {
      temp = w0(m,IEN,k,j,i)/dens*gm1;
      eint = w0(m,IEN,k,j,i);
    } else {
      temp = w0(m,ITM,k,j,i);
      eint = w0(m,ITM,k,j,i)*dens/gm1;
    }

    ekin = dens * (SQR(velx)+SQR(vely)+SQR(velz));
    etot = eint+ekin;
    Real Etot = etot*vol;
    Real work = (gamma-1.0)*eint;

    // To calculate cooling rate
    Real lambda_cooling = ISMCoolFn(temp*temp_unit, T_floor_cool_cgs)/cooling_unit;
    Real cooling_rate =  dens * dens * lambda_cooling;
    Real Coolr = cooling_rate*vol;

    Real Mdot_in = 0.0;
    Real Edot_in = 0.0;
    if (rad>rbin && rad<rbin*1.1) {
      Mdot_in = dens*vol*velr/(rbin*0.1);
      Edot_in = (etot+(gamma-1.0)*eint)*vol*velr/(rbin*0.1);
    }

    Real Mdot_out = 0.0;
    Real Edot_out = 0.0;
    if (rad>0.9*rbout && rad<rbout) {
      Mdot_out = dens*vol*velr/(rbout*0.1);
      Edot_out = (etot+(gamma-1.0)*eint)*vol*velr/(rbout*0.1);
    }

    // Hydro conserved variables:
    array_sum::GlobalSum hvars;

    hvars.the_array[0] = Mtot;
    hvars.the_array[1] = Etot;
    hvars.the_array[2] = Coolr;
    hvars.the_array[3] = Mdot_in;
    hvars.the_array[4] = Edot_in;
    hvars.the_array[5] = Mdot_out;
    hvars.the_array[6] = Edot_out;
    hvars.the_array[7] = Mtot_scalar1;
    hvars.the_array[8] = Mtot_scalar2;

    // fill rest of the_array with zeros, if nhist < NHISTORY_VARIABLES
    for (int n=nhist_user; n<NREDUCTION_VARIABLES; ++n) {
      hvars.the_array[n] = 0.0;
    }

    // sum into parallel reduce
    mb_sum += hvars;
  }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb));

  // store data into hdata array
  for (int n=0; n<9; ++n) {
    pdata->hdata[n] = sum_this_mb.the_array[n];
  }
  if (global_variable::my_rank == 0){
    Real mdot_sn = 0.0;
    mdot_sn = psn_ti->tot_n_sn*psn_ti->m_sn/pm->dt;
    Real heat_rate_sn = psn_ti->tot_n_sn*psn_ti->e_sn/pm->dt;
    pdata->hdata[9] = mdot_sn;
    pdata->hdata[10] = heat_rate_sn;

    if(psn_ti->use_equ_heating) pdata->hdata[11] = psn_ti->hrate_equ;
    else pdata->hdata[11] = 0.0;
  }
  else{
    for (int index=9; index<nhist_user; index++) pdata->hdata[index] = 0.0;
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::AddSNHeating()
//! \brief Add SN heating source terms using randomly generated injection points.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddSNHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data){
  auto pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  int &nmb = pmbp->nmb_thispack;
  int is = indcs.is, ie = indcs.ie, nx1 = indcs.nx1;
  int js = indcs.js, je = indcs.je, nx2 = indcs.nx2;
  int ks = indcs.ks, ke = indcs.ke, nx3 = indcs.nx3;

  Real gamma = eos_data.gamma;

  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;

  int &nscalars = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->nscalars : pmbp->phydro->nscalars;
  int &nfluid = (pmbp->pmhd != nullptr) ? pmbp->pmhd->nmhd : pmbp->phydro->nhydro;

  // If we are using RK3 or similar methods, then we only  inject a 
  // beta fraction of the mass or energy in the sub-time steps.
  Real beta = bdt/pm->dt;

  Real r_width_cool = psn_ti->r_width_cool; // parameter for window function to be applied on the cooling
  Real &rbin = psn_ti->rb_in;
  Real &rin = psn_ti->r_in;
  Real &rbout = psn_ti->rb_out;
  Real r_min = fmax(rbin, rin);
  Real mstar = psn_ti->m_star;
  Real rstar = psn_ti->r_star;

  bool use_hernquist = psn_ti->use_Hernquist_potential;
  Real radentry = psn_ti->rad_entry;
  Real rfade_entry = psn_ti->rfade_entry;
  Real k0_entry = psn_ti->k0_entry;
  Real xi = psn_ti->xi_entry;
  Real dens0_entry = psn_ti->dens0_entry;
  auto &d_arr = psn_ti->dens_arr;
  Real r_sn_slab;
  bool adjust_rsn_res = psn_ti->adjust_rsn_res;
  Real rad_rsn_res = psn_ti->rad_rsn_res;
  bool sn_rand_vel = psn_ti->sn_rand_vel;
  Real sig_v_stellar = psn_ti->sig_v_stellar;

  int bins_heat = psn_ti->bins_heat;
  Real logr0 = psn_ti->logr_heat;
  Real logh = psn_ti->logh_heat;

  Real mstar_enclosed = 0.0;

  if(psn_ti->use_Hernquist_potential){
    HernquistMass(psn_ti->rb_out, mstar, rstar);
  }
  else{
    NFWMass(psn_ti->rb_out, mstar, rstar);
  }
  Real heat_rate_sn_enclosed = psn_ti->e_sn*mstar_enclosed*psn_ti->sn1a_per_m_star;

  Real mstar_low, mstar_upp;
  // Variables for storing the locations of supernovae
  DualArray1D<Real> xcenter_sn;
  Kokkos::realloc(xcenter_sn, 3);
  // Variables for storing the random initial velocity of supernovae
  DualArray1D<Real> vel_sn;
  Kokkos::realloc(vel_sn, 3);

  // auto &mstar_enclosed = psn_ti->mstar_enclosed;

  // First we loop over slabs along the radial direction
  int tot_sn = 0; // to store total number of supernovae injected in this time step
  Real ratio_slab = pow((rbout/r_min), 1./(bins_heat+1.)); 
  for(int i_slab = 0; i_slab < bins_heat; i_slab ++){

    Real rad_slab = r_min * pow(ratio_slab, i_slab+0.5);
    Real rad_slab_low = r_min * pow(ratio_slab, i_slab);
    Real rad_slab_upp = r_min * pow(ratio_slab, i_slab+1);

    Real x_slab = rad_slab/radentry;
    Real rho_slab = DensFn(x_slab,d_arr);
    Real k_slab = 0.5*k0_entry*(1.0+pow(x_slab,xi));
    Real pgas_slab = k_slab*pow(rho_slab, gamma);
    Real pres0_entry = k0_entry*pow(dens0_entry, gamma);
    Real rfade_slab = rfade_entry/pow((pgas_slab/pres0_entry),1./3.);
    Real r_sn_slab = rfade_slab*0.8;

    if(use_hernquist){
      mstar_low = HernquistMass(rad_slab_low, mstar, rstar);
      mstar_upp = HernquistMass(rad_slab_upp, mstar, rstar);
    }
    else{
      mstar_low = NFWMass(rad_slab_low, mstar, rstar);
      mstar_upp = NFWMass(rad_slab_upp, mstar, rstar);
    }
    Real mstar_enclosed = mstar_upp - mstar_low;

    Real expmean_n_sn = mstar_enclosed*psn_ti->sn1a_per_m_star*pm->dt;
    int64_t seed_sn_ = (-pm->ncycle*bins_heat)-1-i_slab; // seed for generating SN
    // Generate number of SN for a particular time step using a Poisson distribution
    std::default_random_engine generator;
    generator.seed(seed_sn_);
    std::poisson_distribution<int> distribution(expmean_n_sn); 
    int n_sn = fmin(distribution(generator), psn_ti->max_n_sn);
    tot_sn += n_sn;
    if(n_sn>0 && pm->ncycle>0){

      if(global_variable::my_rank == 0 && beta > 0.99 && pm->ncycle % psn_ti->ndiag == 0) std::cout << "i_slab " << i_slab << " n_sn " << n_sn << std::endl;
      // first generate co-ordinates for each supernova to be injected
      // Initialise the location of SN injection points
      // We shall generate the x1, x2 and x3 center of the supernovae using 
      // the uniform random number generator 
      
      auto xcenter_sn_ = xcenter_sn;
      auto vel_sn_ = vel_sn;
      for(int i_sn = 0; i_sn < n_sn; i_sn ++)
      {
        Real xrand_array[3];
        // Assign the a random initial velocity to the remnants
        Real vel_rand_array[3];
        if (global_variable::my_rank == 0){
          for (int dirn = 0; dirn < 3; dirn++){
            xrand_array[dirn] = Ran2((int64_t*)&seed_sn_);
            vel_rand_array[dirn] = RanGaussian((int64_t*)&seed_sn_);
          }
        }
  #if MPI_PARALLEL_ENABLED
        MPI_Bcast(xrand_array, 3, MPI_ATHENA_REAL, 0, MPI_COMM_WORLD);
        MPI_Bcast(vel_rand_array, 3, MPI_ATHENA_REAL, 0, MPI_COMM_WORLD);
  #endif
        Real rad_sn   = xrand_array[0]*(rad_slab_upp - rad_slab_low) + rad_slab_low;
        Real theta_sn = acos(1-2.0*xrand_array[1]);
        Real phi_sn   = xrand_array[2]*2.0*M_PI;
        xcenter_sn_.h_view(0) = rad_sn*sin(theta_sn)*cos(phi_sn); 
        xcenter_sn_.h_view(1) = rad_sn*sin(theta_sn)*sin(phi_sn);
        xcenter_sn_.h_view(2) = rad_sn*cos(theta_sn);

        vel_sn_.h_view(0) = sig_v_stellar*vel_rand_array[0]; 
        vel_sn_.h_view(1) = sig_v_stellar*vel_rand_array[1];
        vel_sn_.h_view(2) = sig_v_stellar*vel_rand_array[2];
      // Write SN locations into this data file
        if (global_variable::my_rank == 0 && pm->ncycle % psn_ti->ndiag == 0 && beta>0.99) {
          std :: cout << std::scientific << "rad_sn, " << rad_sn << std :: endl;
          std :: cout << std::scientific << "xcenter_sn, " << pm->time << ", " << xcenter_sn_.h_view(0) << 
          ", " << xcenter_sn_.h_view(1) << ", " << xcenter_sn_.h_view(2) << "\n";
          if(sn_rand_vel){
            std :: cout << std::scientific << "vel_sn, " << vel_sn_.h_view(0) << 
            ", " << vel_sn_.h_view(1) << ", " << vel_sn_.h_view(2) << "\n";
          }
        }
        xcenter_sn_.template modify<HostMemSpace>();
        xcenter_sn_.template sync<DevExeSpace>();
        vel_sn_.template modify<HostMemSpace>();
        vel_sn_.template sync<DevExeSpace>();
        // std::cout << "random locations of supernovae generated" << std::endl;

        auto m_sn = psn_ti->m_sn*beta;
        auto e_sn = psn_ti->e_sn*beta;

        auto &mesh_bcs_ = pm->mesh_bcs;
        auto &mesh_size_ = pm->mesh_size;

        Real totvol = 0.0; // to store total volume of cells within r_sn_slab
        // Now calculate total volume of cells inside the injection region

        Real dxmax_rsn = std::numeric_limits<Real>::min();
        Real this_r_sn = r_sn_slab; // Set energy injection radius to r_sn_slab by default

        Kokkos::parallel_reduce("SNHeat_totvol",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
        KOKKOS_LAMBDA(const int &idx, Real &totvol_, Real &max_dx_) {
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

          // check if cell is within r_sn_slab of the SN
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

          if(rad<this_r_sn){
            totvol_ = totvol_+dvol;
            Real dx1 = size.d_view(m).dx1;
            Real dx2 = size.d_view(m).dx2;
            Real dx3 = size.d_view(m).dx3;
            Real dx_dirmax = fmax(dx1,fmax(dx2,dx3));
            max_dx_ = fmax(max_dx_,dx_dirmax);
          } 

        }, Kokkos::Sum<Real>(totvol),
        Kokkos::Max<Real>(dxmax_rsn));

      #if MPI_PARALLEL_ENABLED
        MPI_Allreduce(MPI_IN_PLACE, &totvol, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &dxmax_rsn, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
      #endif

        if(adjust_rsn_res && (rad_sn > rad_rsn_res && this_r_sn < 4.*dxmax_rsn)){
          this_r_sn = fmax(4.*dxmax_rsn,0.95*rfade_slab);
          if (global_variable::my_rank == 0 && pm->ncycle % psn_ti->ndiag == 0 && beta>0.99) {
          std :: cout << std::scientific << "r_sn changed, " << this_r_sn << 
          ", rfade_slab = " << rfade_slab << std::endl;
        }
          totvol = 0.0;
          // Now recalculate the volume within the injection region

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

            // check if cell is within r_sn_slab of the SN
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

            if(rad<this_r_sn) totvol_ = totvol_+dvol;

          }, Kokkos::Sum<Real>(totvol));

        #if MPI_PARALLEL_ENABLED
          MPI_Allreduce(MPI_IN_PLACE, &totvol, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
        #endif
        }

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


          if(rad<this_r_sn) {
            Real dmass_inj_per_cell = m_sn /totvol;
            Real deint_inj_per_cell = e_sn /totvol;
            u0(m,IDN,k,j,i) += dmass_inj_per_cell;
            u0(m,IEN,k,j,i) += deint_inj_per_cell;
            if(sn_rand_vel){
              u0(m,IM1,k,j,i) += dmass_inj_per_cell*vel_sn_.d_view(0);
              u0(m,IM2,k,j,i) += dmass_inj_per_cell*vel_sn_.d_view(1);
              u0(m,IM3,k,j,i) += dmass_inj_per_cell*vel_sn_.d_view(2);
            }
            // u0(m,IEN,k,j,i) += deint_inj_per_cell + dmass_inj_per_cell*(SQR(w0(m,IVX,k,j,i))+SQR(w0(m,IVY,k,j,i))+SQR(w0(m,IVZ,k,j,i)));
            // Add passive scalar into regions where SN are injected
            if(nscalars>1){
              u0(m,nfluid,k,j,i) += dmass_inj_per_cell;
            }
          }
        });
      } // end loop over n_sn

      // For Momentum correction
      if (psn_ti->mom_corr){
        Real momx = 0.;
        Real momy = 0.;
        Real momz = 0.0;
        Real tot_mass = 0.0;

        // find smallest (e/cooling_rate) in each cell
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

        }, Kokkos::Sum<Real>(momx), 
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

        par_for("Momentum correction",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
        KOKKOS_LAMBDA(int m,int k,int j,int i) {

          Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
          
          u0(m,IM1,k,j,i) -= velx_corr*u0(m,IDN,k,j,i)*vol;
          u0(m,IM2,k,j,i) -= vely_corr*u0(m,IDN,k,j,i)*vol;
          u0(m,IM3,k,j,i) -= velz_corr*u0(m,IDN,k,j,i)*vol;

        });
      }
    } // end if over n_sn>0 
  } // end loop over slabs - also needs to be deleted - we shall not use slabs
  if (global_variable::my_rank == 0 && pm->ncycle % psn_ti->ndiag == 0 && beta > 0.99) {
    std::cout << "Total number of supernovae injected in this time step = " << tot_sn << std::endl;
    std::cout << "SN energy injection rate in this time step = " << tot_sn*psn_ti->e_sn/pm->dt << std::endl;
  }
  psn_ti->tot_n_sn = tot_sn;

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::AddStellarMdot()
//! \brief Add SN heating source terms using randomly generated injection points.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddStellarMdot(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data){
  auto pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  int &nmb = pmbp->nmb_thispack;
  Real use_e = eos_data.use_e;
  auto gm1 = eos_data.gamma - 1.0;
  int is = indcs.is, ie = indcs.ie, nx1 = indcs.nx1;
  int js = indcs.js, je = indcs.je, nx2 = indcs.nx2;
  int ks = indcs.ks, ke = indcs.ke, nx3 = indcs.nx3;

  const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;

  // If we are using RK3 or similar methods, then we only  inject a 
  // beta fraction of the mass or energy in the sub-time steps.
  Real beta = bdt/pm->dt;
  int &nscalars = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->nscalars : pmbp->phydro->nscalars;
  int &nfluid = (pmbp->pmhd != nullptr) ? pmbp->pmhd->nmhd : pmbp->phydro->nhydro;

  Real r_width_cool = psn_ti->r_width_cool; // parameter for window function to be applied on the cooling
  Real &rbin = psn_ti->rb_in;
  Real &rin = psn_ti->r_in;
  Real &rbout = psn_ti->rb_out;
  Real r_min = fmax(rbin, rin);
  Real mstar = psn_ti->m_star;
  Real rstar = psn_ti->r_star;

  Real mbh = psn_ti->m_bh;
  Real mdm = psn_ti->m_dm;
  Real rdm = psn_ti->r_dm;

  int bins_heat = psn_ti->bins_heat;
  Real logr0 = psn_ti->logr_heat;
  Real logh = psn_ti->logh_heat;

  Real sig_v_stellar = psn_ti->sig_v_stellar;
  Real mdot_stellar_norm = psn_ti->mdot_stellar_norm;
  Real grav = psn_ti->grav;

  Real rmin_heat = psn_ti->rmin_heat;
  Real rmax_heat = psn_ti->rmax_heat;

  auto &logrho_dot_slab = psn_ti->logrho_dot_slab;

  Real m_stellar_tot = 0.0;
  Real e_stellar_tot = 0.0;

  bool use_hernquist = psn_ti->use_Hernquist_potential;
  Real m_star = psn_ti->m_star;

  Kokkos::parallel_reduce("add_and_sum_mdotstellar", Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &m_stellar_tot_, Real &e_stellar_tot_) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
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

    Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));

    Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

    // if (rad <= rmax_heat) {
    if (rmin_heat <= rad && rad <= rmax_heat) {
      // Real rho_dot = GetRadialVar(logrho_dot_slab,rad,logr0,logh,bins_heat);
      Real rho_stellar   = 0.0;
      Real mtot_enclosed = 0.0;
      if(use_hernquist){
        rho_stellar = HernquistDens(rad,m_star,rstar);
        mtot_enclosed = mbh + HernquistMass(rad,mstar,rstar) + NFWMass(rad,mdm,rdm);
      }
      else{
        rho_stellar = NFWDens(rad,m_star,rstar);
        mtot_enclosed = mbh + NFWMass(rad,mstar,rstar) + NFWMass(rad,mdm,rdm);
      }
      Real rho_dot = mdot_stellar_norm*rho_stellar;
      Real v_circ_sq = grav*mtot_enclosed/rad;
      Real edens_dot = (3.0/2.0)*rho_dot*SQR(sig_v_stellar);
      // soft function
      Real w_dens = w0(m,IDN,k,j,i);
      Real w_temp = 1.0;
      if (use_e) {
        w_temp = w0(m,IEN,k,j,i)/w_dens*gm1;
      } else {
        w_temp = w0(m,ITM,k,j,i);
      }
      // add soft radius
      if (rad < 3.0*rmin_heat){
        rho_dot   *= SQR(sin(0.25*M_PI*(rad/rmin_heat-1.0)));
        edens_dot *= SQR(sin(0.25*M_PI*(rad/rmin_heat-1.0)));
      }
      u0(m,IDN,k,j,i) += bdt * rho_dot;
      u0(m,IEN,k,j,i) += bdt * edens_dot;
      Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
      m_stellar_tot_ += bdt * rho_dot * dvol;
      e_stellar_tot_ += bdt * edens_dot * dvol;
      if (nscalars>=2){
        u0(m,nfluid+1,k,j,i) += bdt * rho_dot;
      }
    }
  }, Kokkos::Sum<Real>(m_stellar_tot), Kokkos::Sum<Real>(e_stellar_tot));

  // Perform the MPI_Allreduce only when we need to print, since these variables are otherwise unused
  if (pm->ncycle % psn_ti->ndiag == 0 && beta > 0.99){

  #if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &m_stellar_tot, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &e_stellar_tot, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  #endif
    if(global_variable::my_rank == 0 ) {
      std::cout << "mdot_stellar = " << m_stellar_tot/bdt << std::endl;
      std::cout << "edot_stellar = " << e_stellar_tot/bdt << std::endl;
    }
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
  Real beta = bdt/pm->dt;

  Real rmin_heat = psn_ti->rmin_heat;
  Real rmax_heat = psn_ti->rmax_heat;
  int weight = psn_ti->heat_weight;
  int bins_heat = psn_ti->bins_heat;
  Real logr0 = psn_ti->logr_heat;
  Real logh = psn_ti->logh_heat;
  auto &v_arr = psn_ti->v_arr;
  auto &c_arr = psn_ti->c_arr;
  Real q_cool_tot = 0.0; // to calculate total cooling rate
  Real q_equ_tot = 0.0; // to calculate total equilibrium heating rate
  Real q_sn_tot = 0.0; // to calculate total SN1a heating rate
  auto &logcoolarr = psn_ti->logcooling_arr;
  int tot_n_sn = 0; 

  bool use_hc_equheat = psn_ti->use_hc_equheat;
  Real hc_equheat = psn_ti->hc_equheat;
  Real T_floor_cool_cgs = psn_ti->T_floor_cool*pmbp->punit->temperature_cgs();

  // For calculating SN injection rate (so that we can implement heating balancing cooling)
  // Variables for storing the locations of supernovae
  DualArray1D<int> n_sn_arr;
  Kokkos::realloc(n_sn_arr, bins_heat);
  Real &rbin = psn_ti->rb_in;
  Real &rin = psn_ti->r_in;
  Real &rbout = psn_ti->rb_out;
  Real r_min = fmax(rbin, rin);
  Real mstar = psn_ti->m_star;
  Real rstar = psn_ti->r_star;
  Real e_sn  = psn_ti->e_sn;


  if (pm->ncycle % psn_ti->heat_cycle == 0) {

    for ( int i = 0; i < psn_ti->bins_heat; i++ ) {
      v_arr.the_array[i] = 0.0;
      c_arr.the_array[i] = 0.0;
      logcoolarr.h_view(i) = 0.0;
    }

    Kokkos::parallel_reduce("sum_radial",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, array_sn_ti::RadSum &varr, array_sn_ti::RadSum &carr) {
      // compute n,k,j,i indices of thread
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;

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

      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));
      if (rmin_heat <= rad && rad <= rmax_heat) {
        int ipps = GetRadialIndex(rad,logr0,logh,bins_heat);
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
        Real q_cooling = w_dens*w_dens*lambda_cooling;
        Real bde = -q_cooling*bdt;
        
        // make sure cooling is not too fast
        if (w_temp<=tfloor*10.0) {
          bde = 0.0;
        }
        else if (gm1*(u_eint+bde)/u_d<tfloor*1.001) {
          bde = (u_d*tfloor/gm1-u_eint);
        }
        q_cooling = -bde/bdt;
        q_cooling = fmax(q_cooling,0.0);
        Real dvar = (weight == 0)? vol : vol*w_dens;
        varr.the_array[ipps] += dvar;
        carr.the_array[ipps] += vol*q_cooling;
      }
    }, Kokkos::Sum<array_sn_ti::RadSum>(v_arr), Kokkos::Sum<array_sn_ti::RadSum>(c_arr));

    // Real tmpfac = psn_ti->fac_heat;
    // if (pm->time-psn_ti->heat_beg_time < psn_ti->heat_sof_time) {
    //   tmpfac *= SQR(sin(0.5*M_PI*(pm->time-psn_ti->heat_beg_time)/psn_ti->heat_sof_time));
    // } 
    #if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &(v_arr.the_array[0]), bins_heat, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &(c_arr.the_array[0]), bins_heat, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    #endif
    q_cool_tot = 0.0;
    for ( int i = 0; i < bins_heat; i++ ) {
      if (v_arr.the_array[i]>0.0) {
        q_cool_tot += c_arr.the_array[i];
        // c_arr.the_array[i] *= tmpfac/v_arr.the_array[i]; // a factor
        c_arr.the_array[i] *= 1.0/v_arr.the_array[i]; // a factor
        if (c_arr.the_array[i]>0.0) {
          logcoolarr.h_view(i) = std::log10(c_arr.the_array[i]);
        } else {
          logcoolarr.h_view(i) = -100.0; //1e-100
        }
      }
    }

    logcoolarr.template modify<HostMemSpace>();
    logcoolarr.template sync<DevExeSpace>();

    Real ratio_slab = pow((rbout/r_min), 1./(bins_heat+1.));
    for(int i_slab = 0; i_slab < bins_heat; i_slab ++){

      // Real rad_slab = r_min * pow(ratio_slab, i_slab+0.5);
      Real rad_slab_low = r_min * pow(ratio_slab, i_slab);
      Real rad_slab_upp = r_min * pow(ratio_slab, i_slab+1);

      Real mstar_enclosed = 0.0;
      if(psn_ti->use_Hernquist_potential){
        Real mstar_low = HernquistMass(rad_slab_low, mstar, rstar);
        Real mstar_upp = HernquistMass(rad_slab_upp, mstar, rstar);
        mstar_enclosed = mstar_upp - mstar_low;
      }
      else{
        Real mstar_low = NFWMass(rad_slab_low, mstar, rstar);
        Real mstar_upp = NFWMass(rad_slab_upp, mstar, rstar);
        mstar_enclosed = mstar_upp - mstar_low;
      }

      Real expmean_n_sn = mstar_enclosed*psn_ti->sn1a_per_m_star*pm->dt;
      int64_t seed_sn_ = -pm->ncycle-1; // seed for generating SN
      // Generate number of SN for a particular time step using a Poisson distribution
      std::default_random_engine generator;
      generator.seed(seed_sn_);
      std::poisson_distribution<int> distribution(expmean_n_sn); 
      n_sn_arr.h_view(i_slab) = fmin(distribution(generator), psn_ti->max_n_sn);
      tot_n_sn += n_sn_arr.h_view(i_slab);
    }
    n_sn_arr.template modify<HostMemSpace>();
    n_sn_arr.template sync<DevMemSpace>();
  }



  if(use_hc_equheat || tot_n_sn*e_sn/pm->dt < q_cool_tot){
    Kokkos::parallel_reduce("add_and_sum_qheat", Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &q_equ_tot_, Real &q_sn_tot_) {
      // compute n,k,j,i indices of thread
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;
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

      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));

      Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

      if (rmin_heat <= rad && rad <= rmax_heat) {
        Real var = GetRadialVar(logcoolarr,rad,logr0,logh,bins_heat);
        Real q_heating = (weight == 0)? var : var*w0(m,IDN,k,j,i);
        // soft function
        Real w_dens = w0(m,IDN,k,j,i);
        Real w_temp = 1.0;
        if (use_e) {
          w_temp = w0(m,IEN,k,j,i)/w_dens*gm1;
        } else {
          w_temp = w0(m,ITM,k,j,i);
        }
        // add soft radius
        if (rad < 3.0*rmin_heat){
          q_heating *= SQR(sin(0.25*M_PI*(rad/rmin_heat-1.0)));
        }
        // add soft ceiling
        q_heating *= exp(-1.0e1*pow(w_temp/2.0e1,4.0));

        // Subtract out heat that is laready injected by supernovae

        int ipps = GetRadialIndex(rad,logr0,logh,bins_heat);
        Real q_heating_sn = n_sn_arr.d_view(ipps) * e_sn * beta;
        q_sn_tot_ += q_heating_sn;

        if(use_hc_equheat) q_heating = fmax(hc_equheat*q_heating, 0.0); 
        else q_heating = fmax(q_heating - q_heating_sn/bdt, 0.0); 
        u0(m,IEN,k,j,i) += bdt * q_heating;
        Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
        q_equ_tot_ += bdt * q_heating * dvol;
      }
    }, Kokkos::Sum<Real>(q_equ_tot), Kokkos::Sum<Real>(q_sn_tot));
  }
  if (pm->ncycle % psn_ti->ndiag == 0){
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &q_equ_tot, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &q_sn_tot, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif

    psn_ti->hrate_equ = q_equ_tot/bdt;
    psn_ti->hrate_sn = q_sn_tot/bdt;

    if (global_variable::my_rank == 0 && beta > 0.99){
      std::cout << "tot_cool_rate = " << q_cool_tot << std::endl;
      std::cout << "equ_heat_rate = " << q_equ_tot/bdt << std::endl;
      std::cout << "SN1a_heat_rate = " << q_sn_tot/bdt  << std::endl;
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::AddMdotHeating()
//! \brief Add heating source terms in the energy equations.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars

void AddMdotHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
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
  
  Real &rin = psn_ti->r_in;
  Real dr = psn_ti->mdot_dr;
  Real use_e = eos_data.use_e;
  // Real heat_tceiling = psn_ti->heat_tceiling;
  Real radh = psn_ti->rad_heat;
  Real radpow = psn_ti->radpow_heat;
  Real gm1 = eos_data.gamma - 1.0;
  Real q_mdot_tot = 0.0;

  Real s0 = 0.0, s1 = 0.0;
  Kokkos::parallel_reduce("sum_mdot", Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &sum_s0, Real &sum_s1) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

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

    Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));

    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

    if (rad > rin && rad < rin+dr) {
      Real dens = w0(m,IDN,k,j,i);
      Real velr = -(w0(m,IVX,k,j,i)*x1v+w0(m,IVY,k,j,i)*x2v+w0(m,IVZ,k,j,i)*x3v)/rad;
      sum_s0 += vol;
      sum_s1 += vol*dens*velr;
    }
  }, Kokkos::Sum<Real>(s0), Kokkos::Sum<Real>(s1));

#if MPI_PARALLEL_ENABLED
  Real s_arr[2] = {s0,s1};
  Real gs_arr[2] = {0.0,0.0};
  MPI_Allreduce(s_arr, gs_arr, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  s0 = gs_arr[0];
  s1 = gs_arr[1];
#endif

  s1 = std::max(s1, 0.0);
  Real mdot = s1/dr;
  Real epsilon = psn_ti->epsilon;
  Real hnorm = epsilon * mdot * SQR(pmbp->punit->speed_of_light());

  if (global_variable::my_rank == 0 && pm->ncycle % psn_ti->ndiag == 0) {
    std::cout << " mdot=" << mdot << " hnorm=" << hnorm << std::endl;
  }
  Kokkos::parallel_reduce("add_and_sum_qheat", Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &q_mdot_tot_) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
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

    Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));
    Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

    Real gamma_heating = hnorm * pow(rad+radh, radpow);

    // Apply temperature ceiling
    Real dens = w0(m,IDN,k,j,i);
    Real eint = 1.0;
    if (use_e) {
      eint = w0(m,IEN,k,j,i);
    } else {
      eint = w0(m,ITM,k,j,i)*w0(m,IDN,k,j,i)/gm1;
    }

    // if (gm1*(eint/dens+gamma_heating*bdt)>heat_tceiling) {
    //   gamma_heating = fmax((heat_tceiling/gm1-eint/dens)/bdt,0.0);
    // }

    u0(m,IEN,k,j,i) += bdt * w0(m,IDN,k,j,i) * gamma_heating;
    q_mdot_tot_ += bdt * w0(m,IDN,k,j,i) * gamma_heating * dvol; 
  }, Kokkos::Sum<Real>(q_mdot_tot));

#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &q_mdot_tot, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif

  psn_ti->hrate_mdot = q_mdot_tot/bdt;

  return;
}


void SN_Ti_FinalWork(ParameterInput *pin, Mesh *pm) {
  delete psn_ti;
}

//---------------------------------------------------------------------------------------
//! \fn RK4
//! \brief 4th order runge kutta with method for calculating density

static Real RK4(RK4FnPtr func, Real x, Real y, Real h) {
  Real k1,k2,k3,k4;

  k1=func(x,y);
  x=x+0.5*h;
  k2=func(x,(y+0.5*k1*h));
  k3=func(x,(y+0.5*k2*h));
  x=x+0.5*h;
  k4=func(x,y+k3*h);
  y=y+(1./6.)*(k1+2.*k2+2.*k3+k4)*h;

  return y;
}

//-----------------------------------------------------------------------------------------
//! \fn DrhoDr()
//! \brief calculates the gradient of the density to be used in the RK4

static Real DrhoDr(Real x, Real rho) {
  Real &gamma = psn_ti->gamma;
  Real &grav = psn_ti->grav;
  Real &mbh = psn_ti->m_bh;
  Real &mstar = psn_ti->m_star;
  Real &rstar = psn_ti->r_star;
  Real &mdm = psn_ti->m_dm;
  Real &rdm = psn_ti->r_dm;
  Real &k0 = psn_ti->k0_entry;
  Real &xi = psn_ti->xi_entry;
  Real &radentry = psn_ti->rad_entry;
  Real r = x*radentry;

  bool use_hernquist = psn_ti->use_Hernquist_potential;
  Real accel = 1.0;
  if(use_hernquist){
    accel = radentry*AccelerationHernquist(r,mbh,mstar,rstar,mdm,rdm,grav);
  }
  else{
    accel = radentry*AccelerationNFW(r,mbh,mstar,rstar,mdm,rdm,grav);
  }
  Real grad = (2.0*pow(rho,2.0-gamma)*accel/k0-rho*xi*pow(x,xi-1.0))
              /((1+pow(x,xi))*gamma);
  // if (global_variable::my_rank == 0){
  //   std::cout << "rho:" << rho << " gamma:" << gamma << " xi:" << xi << std::endl;
  //   std::cout << "x:" << x << " accel:" << accel << " grad:" << grad << std::endl;
  // }

  return grad;
}

//-----------------------------------------------------------------------------------------
//! \fn SolveDens()
//! \brief calculates the profile of the density
void SolveDensOuterBoundary(DualArray1D<Real> &d_arr) {
  int lntot = NLEN_DENS_ARRAY;
  int linner = lntot/2, louter = lntot/2-1;
  Real logh = 0.005;
  // Real logh = 0.001;
  Real x,h,dentry;
  Real &densentry = psn_ti->dens0_entry;
  // d_arr.h_view(static_cast<int>(linner))=densentry;

  // if (global_variable::my_rank == 0){
  //  std::cout << "densentry = " << densentry << std::endl;
  // }

  //solve inward from boundary
  Real dentry_boundary = densentry*1.e-10;
  dentry = dentry_boundary;
  for (int ent=-louter+1; ent<linner; ent++) {
    x = pow(10.0,-ent*logh);
    h = pow(10.0,-(ent+1)*logh)-x;
    dentry = RK4(DrhoDr,x,dentry,h);
    // if (global_variable::my_rank == 0)  std::cout << "dentry = " << dentry << " ent = " << ent << std::endl;
    d_arr.h_view(static_cast<int>(linner)-ent-1)=dentry;
  }

  // //solve outward from boundary
  // dentry = densentry;
  // for (int ent=0; ent<louter; ent++) {
  //   x = pow(10.0,ent*logh);
  //   h = pow(10.0,(ent+1)*logh)-x;
  //   dentry = RK4(DrhoDr,x,dentry,h);
  //   if (global_variable::my_rank == 0)  std::cout << "dentry = " << dentry << " ent = " << ent << std::endl;
  //   d_arr.h_view(static_cast<int>(linner)+ent+1)=dentry;
  // }
  d_arr.template modify<HostMemSpace>();
  d_arr.template sync<DevExeSpace>();
}

//-----------------------------------------------------------------------------------------
//! \fn SolveDens()
//! \brief calculates the profile of the density
void SolveDens(DualArray1D<Real> &d_arr) {
  int lntot = NLEN_DENS_ARRAY;
  int linner = lntot/2, louter = lntot/2-1;
  Real logh = 0.005;
  Real x,h,dentry;
  Real &densentry = psn_ti->dens0_entry;
  d_arr.h_view(static_cast<int>(linner))=densentry;

  //solve inward from boundary
  dentry = densentry;
  for (int ent=0; ent<linner; ent++) {
    x = pow(10.0,-ent*logh);
    h = pow(10.0,-(ent+1)*logh)-x;
    dentry = RK4(DrhoDr,x,dentry,h);
    d_arr.h_view(static_cast<int>(linner)-ent-1)=dentry;
  }

  //solve outward from bounday
  dentry = densentry;
  for (int ent=0; ent<louter; ent++) {
    x = pow(10.0,ent*logh);
    h = pow(10.0,(ent+1)*logh)-x;
    dentry = RK4(DrhoDr,x,dentry,h);
    d_arr.h_view(static_cast<int>(linner)+ent+1)=dentry;
  }
  d_arr.template modify<HostMemSpace>();
  d_arr.template sync<DevExeSpace>();
}

Real DensFn(Real x, const DualArray1D<Real> &d_arr) {
  int lntot = NLEN_DENS_ARRAY;
  Real logx = log10(x);
  Real logh = 0.005;
  int ipps  = static_cast<int>(logx/logh) + lntot/2;
  ipps = (ipps < lntot-2)? ipps : lntot-2;
  ipps = (ipps > 0 )? ipps : 0;
  Real logx0 = logh*static_cast<Real>(ipps-lntot/2);
  Real dx = logx - logx0;
  Real dens = (d_arr.h_view(ipps+1)*dx - d_arr.h_view(ipps)*(dx - logh))/logh;
  //std::cout << "ipps:" << ipps << " logx0:" << logx0 << " logx:" << logx << std::endl;
  return dens;
}

KOKKOS_INLINE_FUNCTION
Real DensFnDevice(Real x, const DualArray1D<Real> &d_arr) {
  int lntot = NLEN_DENS_ARRAY;
  Real logx = log10(x);
  Real logh = 0.005;
  int ipps  = static_cast<int>(logx/logh) + lntot/2;
  ipps = (ipps < lntot-2)? ipps : lntot-2;
  ipps = (ipps > 0 )? ipps : 0;
  Real logx0 = logh*static_cast<Real>(ipps-lntot/2);
  Real dx = logx - logx0;
  Real dens = (d_arr.d_view(ipps+1)*dx - d_arr.d_view(ipps)*(dx - logh))/logh;
  return dens;
}

KOKKOS_INLINE_FUNCTION
int GetRadialIndex(Real rad, Real logr0, Real logh, int rntot) {
  Real logr = log10(rad)-logr0;
  int ipps  = static_cast<int>(logr/logh+0.5);
  ipps = (ipps > 0 )? ipps : 0;
  ipps = (ipps < rntot-1)? ipps : rntot-1;
  return ipps;
}

KOKKOS_INLINE_FUNCTION
Real GetRadialVar(DualArray1D<Real> vararr, Real rad, Real logr0, Real logh, int rntot) {
  Real logr = log10(rad)-logr0;
  int ipps  = static_cast<int>(logr/logh);
  ipps = (ipps > 0 )? ipps : 0;
  ipps = (ipps < rntot-2)? ipps : rntot-2;
  Real x0 = logr0 + logh*static_cast<Real>(ipps);
  Real dx = log10(rad) - x0;
  Real var = (vararr.d_view(ipps+1)*dx - vararr.d_view(ipps)*(dx-logh))/logh;
  return pow(10.0,var);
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

  auto &u0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
  auto &w0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;


  int &nscalars = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->nscalars : pmbp->phydro->nscalars;
  int &nfluid = (pmbp->pmhd != nullptr) ? pmbp->pmhd->nmhd : pmbp->phydro->nhydro;
  Real r_width_cool = psn_ti->r_width_cool; // parameter for window function to be applied on the cooling
  Real &rbin = psn_ti->rb_in;
  Real &rin = psn_ti->r_in;
  Real &rbout = psn_ti->rb_out;

  // For calculating cooling rate

  Real temp_unit = pmbp->punit->temperature_cgs();
  Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                /pmbp->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit/n_unit;

  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;

  Real T_floor_cool_cgs = psn_ti->T_floor_cool*pmbp->punit->temperature_cgs();

  Real dtnew = std::numeric_limits<Real>::max();
  Real dxmin = std::numeric_limits<Real>::max();
  Real dxmax = std::numeric_limits<Real>::min();

  Real min_dens = std::numeric_limits<Real>::max();
  Real min_vtot = std::numeric_limits<Real>::max();
  Real min_temp = std::numeric_limits<Real>::max();
  Real min_eint = std::numeric_limits<Real>::max();
  Real max_dens = std::numeric_limits<Real>::min();
  Real max_vtot = std::numeric_limits<Real>::min();
  Real max_temp = std::numeric_limits<Real>::min();
  Real max_eint = std::numeric_limits<Real>::min();
  Real tot_mass = 0.;
  Real tot_tracer_mass1 = 0.;
  Real tot_tracer_mass2 = 0.;
  Real tot_eint = 0.;
  Real totcoolrate = 0.0;
  Real tot_vsq = 0.0;
  Real tot_vol = 0.0;

  // find smallest (e/cooling_rate) in each cell
  Kokkos::parallel_reduce("diagnostic", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &min_dt, Real &min_d, Real &min_v, Real &min_t,
  Real &min_e, Real &max_d, Real &max_v, Real &max_t, Real &max_e, Real &tot_m, 
  Real &tot_trc_m1, Real &tot_trc_m2, Real &tot_e, Real &totcoolrate_, Real &min_dx,
  Real &max_dx, Real &totvol_, Real &totvsq_) {
    // compute m,k,j,i indices of thread and call function
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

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

    

    Real dx = fmin(fmin(size.d_view(m).dx1,size.d_view(m).dx2),size.d_view(m).dx3);
    min_dx = fmin(dx, min_dx);
    
    Real mdx = fmax(fmax(size.d_view(m).dx1,size.d_view(m).dx2),size.d_view(m).dx3);
    max_dx = fmax(mdx, max_dx);

    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

    totvol_ += vol;
    totvsq_ += SQR(w0(m,IVX,k,j,i))+SQR(w0(m,IVY,k,j,i))+SQR(w0(m,IVZ,k,j,i));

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
    // add passive scalars
    if(nscalars>=1){
      tot_trc_m1 += w0(m,nfluid,k,j,i)*u0(m,IDN,k,j,i)*vol;
      if(nscalars>=2) tot_trc_m2 += w0(m,nfluid+1,k,j,i)*u0(m,IDN,k,j,i)*vol;
    }
    tot_e += w0(m,IEN,k,j,i)*vol;

    Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));
    Real r_min = fmax(rin, rbin);
    Real window = 1.0;
    // We taper off cooling at boundary/sink zones using a window function
    if (r_min <= rad && rad <= rbout) window = 1.0;
    else if (rad > rbout){
      Real abs_r = (rad/rbout -1.0)/(r_width_cool/rbout);
      window = exp(-abs_r * abs_r);
    }
    else if (rad < r_min){
      Real abs_r = (1.0 - rad/r_min)/(r_width_cool/r_min);
      window = exp(-abs_r * abs_r);
    }

    //use temperature in cgs unit
    Real lambda_cooling = ISMCoolFn(temp*temp_unit, T_floor_cool_cgs)/cooling_unit;
    totcoolrate_ += vol * dens * dens * window * lambda_cooling;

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
     Kokkos::Sum<Real>(tot_tracer_mass1), 
     Kokkos::Sum<Real>(tot_tracer_mass2), 
     Kokkos::Sum<Real>(tot_eint),
     Kokkos::Sum<Real>(totcoolrate),
     Kokkos::Min<Real>(dxmin),
     Kokkos::Max<Real>(dxmax),
     Kokkos::Sum<Real>(tot_vol),
     Kokkos::Sum<Real>(tot_vsq));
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
  MPI_Allreduce(MPI_IN_PLACE, &tot_tracer_mass1, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &tot_tracer_mass2, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &tot_eint, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &totcoolrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &tot_vol, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &tot_vsq, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &dxmin, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &dxmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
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
  Real vrms = sqrt(tot_vsq/tot_vol);
  if (global_variable::my_rank == 0) {
    std::cout << std::setprecision(16)  
              << " min_d=" << min_dens*pmbp->punit->density_cgs()     << " max_d=" << max_dens*pmbp->punit->density_cgs()     << std::endl
              << " min_v=" << min_vtot*pmbp->punit->velocity_cgs()    << " max_v=" << max_vtot*pmbp->punit->velocity_cgs()    << std::endl
              << " min_T=" << min_temp*pmbp->punit->temperature_cgs() << " max_T=" << max_temp*pmbp->punit->temperature_cgs() << std::endl
              << " min_e=" << min_eint << " max_e=" << max_eint << std::endl
              << " tot_m=" << tot_mass << " tot_trc_m1=" << tot_tracer_mass1 << std::endl
              << " tot_trc_m2=" << tot_tracer_mass2 << " tot_e=" << tot_eint << std::endl
              << " dt_temp=" << dtnew   << " dt_cfl=" << dt_cfl << std::endl
              << " dt_cond=" << dt_cond << " dt_src=" << dt_src << std::endl
              << " dt_user=" << dt_user << " totcoolrate=" << totcoolrate << std::endl 
              << " v_rms=" << vrms << std::endl;
              // << " inst_hc_ratio=" << psn_ti->hrate_sn/(totcoolrate+std::numeric_limits<Real>::min()) << std::endl;

    std::cout << "dxmin = " << dxmin << std::endl;
    std::cout << "dxmax = " << dxmax << std::endl;
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn InnerRefine
//! \brief User-defined refinement condition(s)

void InnerRefine(MeshBlockPack* pmbp) {
  // capture variables for kernels
  Mesh *pm = pmbp->pmesh;
  auto &size = pmbp->pmb->mb_size;
  auto &indcs = pm->mb_indcs;
  int &is = indcs.is, nx1 = indcs.nx1;
  int &js = indcs.js, nx2 = indcs.nx2;
  int &ks = indcs.ks, nx3 = indcs.nx3;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;

  // check (on device) Hydro/MHD refinement conditions over all MeshBlocks
  auto refine_flag_ = pm->pmr->refine_flag;
  Real &rin = psn_ti->r_in_new;
  int nmb = pmbp->nmb_thispack;
  int mbs = pm->gids_eachrank[global_variable::my_rank];
  if (global_variable::my_rank == 0) {printf("InnerRefine\n");}
  auto &w0 = (pmbp->phydro != nullptr)? pmbp->phydro->w0 : pmbp->pmhd->w0;
  par_for_outer("InnerRefineCond",DevExeSpace(), 0, 0, 0, (nmb-1),
  KOKKOS_LAMBDA(TeamMember_t tmember, const int m) {
    Real dx1 = size.d_view(m).dx1;
    Real dx2 = size.d_view(m).dx2;
    Real dx3 = size.d_view(m).dx3;
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real ax1min = x1min*x1max>0.0? fmin(fabs(x1min), fabs(x1max)) : 0.0;
    Real ax2min = x2min*x2max>0.0? fmin(fabs(x2min), fabs(x2max)) : 0.0;
    Real ax3min = x3min*x3max>0.0? fmin(fabs(x3min), fabs(x3max)) : 0.0;
    Real rad_min = sqrt(SQR(ax1min)+SQR(ax2min)+SQR(ax3min));
    if (rad_min < rin) {refine_flag_.d_view(m+mbs) = 1;}
  });
}


} //namespace