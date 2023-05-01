//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file sn_radti.cpp
//! \brief Problem generator for supernovae injection and thermal instability in an isolated elliptical galaxy
// ! Written by Mingaho Guo for SMBH accretion, modified to use by Rajsekhar Mohapatra

// Athena++ headers
#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "pgen.hpp"
#include "srcterms/ismcooling.hpp"
#include "globals.hpp"
#include "units/units.hpp"

#include <Kokkos_Random.hpp>

using RK4FnPtr = Real (*)(Real x, Real y);

#define NLEN_DENS_ARRAY 2048
//#define NREDUCTION_RADIAL 64
#define NREDUCTION_RADIAL 16
namespace array_sn_radti {  // namespace helps with name resolution in reduction identity
typedef array_sum::array_type<Real,(NREDUCTION_RADIAL)> RadSum;  // simplifies code below
} // namespace array_sn_radti
namespace Kokkos { //reduction identity must be defined in Kokkos namespace
template<>
struct reduction_identity< array_sn_radti::RadSum > {
  KOKKOS_FORCEINLINE_FUNCTION static array_sn_radti::RadSum sum() {
    return array_sn_radti::RadSum();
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

struct pgensn_radti {
  Real grav;  // gravitational constant in code unit
  Real tfloor;
  Real heat_tceiling;
  Real gamma;    // EOS parameters
  bool potential;
  Real m_bh;
  Real r_in;
  Real r_in_old; // Inner boundary radius for restarting
  Real r_in_new; // Inner boundary radius for restarting
  Real r_in_beg_t; // start changing inner radius
  Real r_in_sof_t; // time for changing inner radius
  Real m_star, r_star;
  Real m_dm, r_dm;
  Real sink_d, sink_t;
  Real rho_0, temp_0;
  Real k0_entry, xi_entry; // Parameters for entropy
  Real rad_entry, dens_entry; // Parameters for entropy
  Real rb_in; // Inner boundary radius
  Real rb_out; // Outer boundary radius
  bool turb; // turbulence
  Real turb_amp; // amplitude of the perturbations
  bool cooling;
  bool heating_ini;
  bool heating_ana;
  bool heating_pow;
  Real rad_heat;
  Real radpow_heat;
  Real heatnorm;
  Real fac_heat;
  bool heating_equ;
  int heat_weight;
  int bins_heat;
  Real rmin_heat;
  Real rmax_heat;
  Real logr_heat;
  Real logh_heat;
  bool heating_mdot;
  Real epsilon;
  Real mdot_dr;
  Real heat_beg_time;
  Real heat_sof_time; // soft time
  int heat_cycle; // heating rate updating cycle
  bool turb_init;
  int ndiag;
  Real t_cold;  // criterion of cold gas
  Real tf_hot;  // criterion of hot gas
  DualArray1D<Real> dens_arr;
  DualArray1D<Real> logcooling_arr;
  array_sn_radti::RadSum v_arr;
  array_sn_radti::RadSum c_arr;
  //TurbulenceInit *pturb;
};

pgensn_radti psn_radti;

//DualArray1D<Real> dens_arr("dens_arr", 512);

// prototypes for user-defined BCs and source terms
void RadialBoundary(Mesh *pm);
void FixedBoundary(Mesh *pm);
void AddUserSrcs(Mesh *pm, const Real bdt);
void sn_radtiHistOutput(HistoryData *pdata, Mesh *pm);
void StratCoolTimeStep(Mesh *pm);

void Diagnostic(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddAccel(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
              const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddISMCooling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddAnaHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddEquHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddPowHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddMdotHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                    const DvceArray5D<Real> &w0, const EOS_Data &eos_data);

//----------------------------------------------------------------------------------------
//! \f computes gravitational acceleration

KOKKOS_INLINE_FUNCTION
static Real NFWMass(const Real r, const Real ms, const Real rs) {
  return ms*(log(1.0+(r/(rs)))-(r)/((rs+r)));
}

KOKKOS_INLINE_FUNCTION
static Real Acceleration(const Real r, const Real m, const Real mc, const Real rc,
                         const Real ms, const Real rs, const Real g) {
  return -g*(m+NFWMass(r,mc,rc)+NFWMass(r,ms,rs))/SQR(r);
}

} // namespace pgen_sn_radti

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//! \brief Problem Generator for supernovae injection and thermal instability in an isolated elliptical galaxy

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_bcs_func = RadialBoundary;
  user_srcs_func = AddUserSrcs;
  user_hist_func = sn_radtiHistOutput;
  user_time_step_func = StratCoolTimeStep;
  Kokkos::realloc(psn_radti.dens_arr,NLEN_DENS_ARRAY);
  Kokkos::realloc(psn_radti.logcooling_arr,NREDUCTION_RADIAL);
  //dens_arr("dens_arr", pp->nmb_thispack, 512),

  // capture variables for kernel
  auto &indcs = pmy_mesh_->mb_indcs;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto &size = pmbp->pmb->mb_size;
  int nmb1 = (pmbp->nmb_thispack-1);

  // Check if turn on the problem
  psn_radti.potential = pin->GetOrAddBoolean("problem","potential",false);
  bool profile = pin->GetOrAddBoolean("problem","profile",false);
  if (!profile && !psn_radti.potential) {
    if (pmbp->phydro != nullptr) {
      auto &u0 = pmbp->phydro->u0;
      par_for("pgen_sn_radti", DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        u0(m,IDN,k,j,i) = 1.0;
        u0(m,IM1,k,j,i) = 0.0;
        u0(m,IM2,k,j,i) = 0.0;
        u0(m,IM3,k,j,i) = 0.0;
        u0(m,IEN,k,j,i) = 1.0;
      });
    }
    if (pmbp->pmhd != nullptr) {
      auto &u0 = pmbp->pmhd->u0;
      par_for("pgen_sn_radti", DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        u0(m,IDN,k,j,i) = 1.0;
        u0(m,IM1,k,j,i) = 0.0;
        u0(m,IM2,k,j,i) = 0.0;
        u0(m,IM3,k,j,i) = 0.0;
        u0(m,IEN,k,j,i) = 1.0;
      });
    }
    return;
  }

  // Get parameters
  psn_radti.grav = pmbp->punit->grav_constant();
  psn_radti.ndiag = pin->GetOrAddInteger("problem","ndiag",-1);
  psn_radti.rho_0 = pin->GetOrAddReal("problem","dens",1.0);
  Real temp_kelvin = pin->GetOrAddReal("problem","temp",1.0);
  bool rst_flag = pin->GetOrAddBoolean("problem","rst",false);
  std::string rst_file = pin->GetOrAddString("problem", "rst_file", "none");
  int old_level = pin->GetOrAddInteger("problem", "old_level", 0);

  if (psn_radti.potential) {
    psn_radti.m_bh = pin->GetReal("problem","m_bh");
    psn_radti.r_in = pin->GetReal("problem","r_in");
    psn_radti.r_in_old = pin->GetOrAddReal("problem","r_in_old",psn_radti.r_in);
    psn_radti.r_in_new = pin->GetOrAddReal("problem","r_in_new",psn_radti.r_in);
    psn_radti.r_in_beg_t = pin->GetOrAddReal("problem","r_in_beg_t",0.0);
    psn_radti.r_in_sof_t = pin->GetOrAddReal("problem","r_in_sof_t",0.0);
    if (psn_radti.r_in_new<psn_radti.r_in_old) {
      Real t_now = pmbp->pmesh->time-psn_radti.r_in_beg_t;
      if (t_now<=0.0) {
        psn_radti.r_in = psn_radti.r_in_old;
      }
      else if (t_now<psn_radti.r_in_sof_t) {
        Real t_ratio = t_now/psn_radti.r_in_sof_t;
        //psn_radti.r_in = std::pow(rinn,t_ratio)*std::pow(rino,(1.0-t_ratio));
        psn_radti.r_in = psn_radti.r_in_new*t_ratio+psn_radti.r_in_old*(1.0-t_ratio);
      } else {
        psn_radti.r_in = psn_radti.r_in_new;
      }
    }
    psn_radti.m_star = pin->GetReal("problem","m_star");
    psn_radti.r_star = pin->GetReal("problem","r_star");
    psn_radti.m_dm = pin->GetReal("problem","m_dm");
    psn_radti.r_dm = pin->GetReal("problem","r_dm");
    psn_radti.sink_d = pin->GetReal("problem","sink_d");
    psn_radti.sink_t = pin->GetReal("problem","sink_t");
    psn_radti.rad_entry = pin->GetReal("problem","rad_entry");
    psn_radti.dens_entry = pin->GetReal("problem","dens_entry");
    psn_radti.k0_entry = pin->GetReal("problem","k0_entry");
    psn_radti.xi_entry = pin->GetReal("problem","xi_entry");
    psn_radti.rb_in = pin->GetOrAddReal("problem","rb_in",0.0);
    psn_radti.rb_out = pin->GetOrAddReal("problem","rb_out",100.0);
  } else {
    return;
  }
  psn_radti.turb = pin->GetOrAddBoolean("problem","turb",false);
  if (psn_radti.turb) {
    psn_radti.turb_amp = pin->GetOrAddReal("problem","turb_amp",0.0);
  }
  psn_radti.cooling = pin->GetOrAddBoolean("problem","cooling",false);
  psn_radti.heating_ini = pin->GetOrAddBoolean("problem","heating_ini",false);
  psn_radti.heating_ana = pin->GetOrAddBoolean("problem","heating_ana",false);
  psn_radti.heating_equ = pin->GetOrAddBoolean("problem","heating_equ",false);
  psn_radti.heating_pow = pin->GetOrAddBoolean("problem","heating_pow",false);
  psn_radti.heat_beg_time = pin->GetOrAddReal("problem","heat_beg_time",0.0);
  psn_radti.heat_sof_time = pin->GetOrAddReal("problem","heat_sof_time",0.0);
  psn_radti.heat_cycle = pin->GetOrAddInteger("problem","heat_cycle",10);
  psn_radti.fac_heat = pin->GetOrAddReal("problem","fac_heat",1.0);
  if (psn_radti.heating_ana) {
    psn_radti.radpow_heat = pin->GetOrAddReal("problem","radpow_heat",-1.0);
  }
  if (psn_radti.heating_equ) {
    psn_radti.bins_heat = pin->GetOrAddInteger("problem","bins_heat",NREDUCTION_RADIAL);
    psn_radti.heat_weight = pin->GetOrAddInteger("problem","heat_weight",0);
    psn_radti.rmin_heat = pin->GetOrAddReal("problem","rmin_heat",1e-2);
    psn_radti.rmax_heat = pin->GetOrAddReal("problem","rmax_heat",1e2);
    psn_radti.logh_heat = std::log10(psn_radti.rmax_heat/psn_radti.rmin_heat)/psn_radti.bins_heat;
    psn_radti.logr_heat = std::log10(psn_radti.rmin_heat)+0.5*psn_radti.logh_heat;
    for ( int i = 0; i < psn_radti.bins_heat; i++ ) {
      psn_radti.v_arr.the_array[i] = 0.0;
      psn_radti.c_arr.the_array[i] = 0.0;
      psn_radti.logcooling_arr.h_view(i) = 0.0;
      psn_radti.logcooling_arr.template modify<HostMemSpace>();
      psn_radti.logcooling_arr.template sync<DevExeSpace>();
    }
  }
  psn_radti.heating_mdot = pin->GetOrAddBoolean("problem","heating_mdot",false);
  if (psn_radti.heating_mdot) {
    psn_radti.epsilon = pin->GetOrAddReal("problem","epsilon",1e-6);
    psn_radti.mdot_dr = pin->GetOrAddReal("problem","mdot_dr",0.2*psn_radti.r_in);
    psn_radti.rad_heat = pin->GetOrAddReal("problem","rad_heat",0.0);
    psn_radti.radpow_heat = pin->GetOrAddReal("problem","radpow_heat",-2.0);
  }
  if (psn_radti.heating_pow) {
    psn_radti.rad_heat = pin->GetOrAddReal("problem","rad_heat",2.0);
    psn_radti.radpow_heat = pin->GetOrAddReal("problem","radpow_heat",-1.5);
  }
  psn_radti.heat_tceiling = pin->GetOrAddReal("problem","heat_tceiling",
                        std::numeric_limits<float>::max());
  psn_radti.t_cold = pin->GetOrAddReal("problem","t_cold",0.03);
  psn_radti.tf_hot = pin->GetOrAddReal("problem","tf_hot",0.3);
  // End get parameters

  Real &mbh = psn_radti.m_bh;
  Real &mstar = psn_radti.m_star;
  Real &rstar = psn_radti.r_star;
  Real &mdm = psn_radti.m_dm;
  Real &rdm = psn_radti.r_dm;
  Real &radentry = psn_radti.rad_entry;
  Real &k0 = psn_radti.k0_entry;
  Real &xi = psn_radti.xi_entry;
  Real grav = psn_radti.grav;
  //Real r_in_old = psn_radti.r_in_old;

  bool &turb = psn_radti.turb;
  Real &turb_amp = psn_radti.turb_amp;

  // Find the equilibrium point of the cooling curve by n*Lambda-Gamma=0
  // Real number_density=hrate/ISMCoolFn(temp);
  // Real rho_0 = number_density*pmbp->punit->mu()*
  //             pmbp->punit->atomic_mass_unit_cgs/pmbp->punit->density_cgs();
  Real cs_iso = std::sqrt(temp_kelvin/pmbp->punit->temperature_cgs());

  // Initialize Hydro/MHD variables -------------------------------
  auto &u0 = (pmbp->pmhd != nullptr) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
  EOS_Data &eos = (pmbp->pmhd != nullptr) ?
                  pmbp->pmhd->peos->eos_data : pmbp->phydro->peos->eos_data;

  psn_radti.tfloor = eos.tfloor;
  psn_radti.gamma = eos.gamma;
  psn_radti.temp_0 = cs_iso*cs_iso;
  Real gm1 = eos.gamma - 1.0;
  Real &gamma=psn_radti.gamma;
  Real &rho0=psn_radti.rho_0;
  Real &temp0=psn_radti.temp_0;
  Real pgas_0 = psn_radti.rho_0*cs_iso*cs_iso;
  Real cs = std::sqrt(eos.gamma*pgas_0/psn_radti.rho_0);

  auto &d_arr = psn_radti.dens_arr;
  //auto &d_arr = pm->pgen->dens_arr;
  SolveDens(d_arr);

  if (psn_radti.heating_pow) {
    Real temp_unit = pmbp->punit->temperature_cgs();
    Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                  /pmbp->punit->atomic_mass_unit_cgs;
    Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                        /n_unit/n_unit;
    Real &rbout = psn_radti.rb_out;
    Real radh = psn_radti.rad_heat;
    Real radpow = psn_radti.radpow_heat;
    Real coolrate = 0.0;
    Real heatrate = 0.0;
    int n_sum = 32000;
    for (int i=100; i<=n_sum; i++) {
      //std::cout << "  i = " << i << std::endl;
      Real rad = static_cast<Real>(i)/static_cast<Real>(n_sum)*rbout;
      Real x = rad/radentry;
      Real rho = DensFn(x,d_arr);
      Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);
      // temperature in cgs unit
      Real temp = temp_unit*pgas/rho;

      coolrate += SQR(rad)*SQR(rho)*ISMCoolFn(temp)/cooling_unit;
      heatrate += SQR(rad)*rho*pow(rad+radh,radpow);
    }
    psn_radti.heatnorm = psn_radti.fac_heat*coolrate/heatrate;
  }
  
  // Print info
  if (global_variable::my_rank == 0) {
    std::cout << "============== Check Initialization ===============" << std::endl;
    std::cout << "  rho_0 (code) = " << rho0 << std::endl;
    std::cout << "  sound speed (code) = " << cs << std::endl;
    std::cout << "  mu = " << pmbp->punit->mu() << std::endl;
    std::cout << "  temperature (code) = " << temp0 << std::endl;
    std::cout << "  temperature (c.g.s) = " << temp_kelvin << std::endl;
    std::cout << "  cooling function (c.g.s) = " << ISMCoolFn(temp_kelvin) << std::endl;
    std::cout << "  grav const (code) = " << grav << std::endl;
    std::cout << "  user_bcs = " << user_bcs << std::endl;
    std::cout << "  r_in = " << psn_radti.r_in << std::endl;
    std::cout << "  r_in_old = " << psn_radti.r_in_old << std::endl;
    std::cout << "  r_in_new = " << psn_radti.r_in_new << std::endl;
    std::cout << "  r_in_beg_t = " << psn_radti.r_in_beg_t << std::endl;
    std::cout << "  r_in_sof_t = " << psn_radti.r_in_sof_t << std::endl;
    std::cout << "  rb_in = " << psn_radti.rb_in << std::endl;
    std::cout << "  sink_d = " << psn_radti.sink_d << std::endl;
    std::cout << "  sink_t = " << psn_radti.sink_t << std::endl;
    std::cout << "  user_srcs = " << user_srcs << std::endl;
    std::cout << "  potential = " << psn_radti.potential << std::endl;
    std::cout << "  cooling = " << psn_radti.cooling << std::endl;
    std::cout << "  heating_ini = " << psn_radti.heating_ini << std::endl;
    std::cout << "  heating_ana = " << psn_radti.heating_ana << std::endl;
    std::cout << "  heating_equ = " << psn_radti.heating_equ << std::endl;
    std::cout << "  heating_pow = " << psn_radti.heating_pow << std::endl;
    std::cout << "  heating_mdot = " << psn_radti.heating_mdot << std::endl;
    std::cout << "  radpow_heat = " << psn_radti.radpow_heat << std::endl;
    std::cout << "  heat_beg_time = " << psn_radti.heat_beg_time << std::endl;
    std::cout << "  heat_sof_time = " << psn_radti.heat_sof_time << std::endl;
    std::cout << "  fac_heat = " << psn_radti.fac_heat << std::endl;
    if (psn_radti.heating_pow) {
      std::cout << "  rad_heat = " << psn_radti.rad_heat << std::endl;
      std::cout << "  heatnorm = " << psn_radti.heatnorm << std::endl;
    }
    if (psn_radti.heating_equ) {
      std::cout << "  heat_weight = " << psn_radti.heat_weight << std::endl;
    }
    std::cout << "===================================================" << std::endl;
    for (int i=0; i<7; i++) {
      Real r = pow(10.0,static_cast<Real>(i-3));
      std::cout << "  r: " << r << ", a: "
                << Acceleration(r,mbh,mstar,rstar,mdm,rdm,grav) << std::endl;
    }
    for (int i=0; i<41; i++) {
      Real r = pow(10,0.1*i-2.);
      Real x =  r / radentry;
      Real rho = DensFn(x,d_arr);
      Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);
      Real r_l = r*0.9;
      Real x_l = r_l / radentry;
      Real rho_l = DensFn(x_l,d_arr);
      Real pgas_l = 0.5*k0*(1.0+pow(x_l,xi))*pow(rho_l,gamma);
      Real r_r = r*1.1;
      Real x_r = r_r / radentry;
      Real rho_r = DensFn(x_r,d_arr);
      Real pgas_r = 0.5*k0*(1.0+pow(x_r,xi))*pow(rho_r,gamma);
      Real dpdr = (pgas_r-pgas_l)/(r*0.2);
      Real rhog = rho*Acceleration(r,mbh,mstar,rstar,mdm,rdm,grav);
      std::cout << "  r: " << r << " rho: " << rho << " pres: " << pgas
                << " dpdr: " << dpdr << " rhog: " << rhog << std::endl;
    }
  }
  // End print info

  if (restart) return;

  // Set initial conditions
  Kokkos::Random_XorShift64_Pool<> rand_pool64(pmbp->gids);
  par_for("pgen_sn_radti", DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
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

    //Real rho = rho0/(1.0+rad/2.0);
    //Real temp = temp0*(1.0+rad/2.0);
    //Real pgas = rho*temp;

    Real x = rad/radentry;
    Real rho = DensFnDevice(x,d_arr);
    Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);

    u0(m,IDN,k,j,i) = rho;
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    if (eos.is_ideal) {
      u0(m,IEN,k,j,i) = pgas/gm1;
    }
    // TODO(@mhguo): write a reasonable initial perturbation
    if (turb) {
      auto rand_gen = rand_pool64.get_state();  // get random number state this thread
      Real dens = u0(m,IDN,k,j,i);
      u0(m,IM1,k,j,i) += dens*turb_amp*(rand_gen.frand() - 0.5);
      u0(m,IM2,k,j,i) += dens*turb_amp*(rand_gen.frand() - 0.5);
      u0(m,IM3,k,j,i) += dens*turb_amp*(rand_gen.frand() - 0.5);
      rand_pool64.free_state(rand_gen);  // free state for use by other threads
    }
  });

  // TODO(@mhguo): read and interpolate data
  // TODO(@mhguo): now only work for hydro!!!
  if (rst_flag) {
    ParameterInput* pinput = new ParameterInput;
    IOWrapper resfile;
    // read parameters from restart file
    resfile.Open(rst_file.c_str(), IOWrapper::FileMode::read);
    pinput->LoadFromFile(resfile);

    int nmb = pmbp->nmb_thispack;
    int nout1 = indcs.nx1 + 2*(indcs.ng);
    int nout2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int nout3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;

    // calculate total number of CC variables
    hydro::Hydro* phydro = pmbp->phydro;
    mhd::MHD* pmhd = pmbp->pmhd;
    int nhydro_tot = 0, nmhd_tot = 0;
    if (phydro != nullptr) {
      nhydro_tot = phydro->nhydro + phydro->nscalars;
    }
    if (pmhd != nullptr) {
      nmhd_tot = pmhd->nmhd + pmhd->nscalars;
    }

    // TODO(@mhguo): get old rank
    int maxlevel = pmy_mesh_->max_level-2;
    int oldlevel = old_level;
    int myrank = global_variable::my_rank;
    int newpart = 7*maxlevel+8;
    int oldpart = 7*oldlevel+8;
    int difpart = newpart-oldpart;
    int m_old = -1;
    for (int m=0; m<nmb; ++m) { // TODO(@mhguo): only work for nmb=1 now!
      int mid = myrank+m;
      m_old = mid;
      for (int i=0; i<8; i++) {
        if (mid>=i*newpart+(1-i)*(oldlevel+1) && mid<i*newpart+(7-i)*(oldlevel+1)) {
          m_old = mid-i*difpart;
        }
        if (mid>=i*newpart+(7-i)*(oldlevel+1) && mid<(i+1)*newpart+(-i)*(oldlevel+1)) {
          m_old = -1;
        }
      }
      if (mid>=8*newpart-7*(oldlevel+1)) {
        m_old = mid-8*difpart;
      }
      //m_old = 0;
    }
    if (global_variable::my_rank == 0) { // the master process reads the header data
      for (int m=0; m<nmb; ++m) {
        for (int i=0; i<8; i++) {
          std::cout << " i=" << i
                    << " 0=" << i*newpart+(1-i)*(oldlevel+1)
                    << " 1=" << i*newpart+(7-i)*(oldlevel+1)
                    << " 2=" << (i+1)*newpart+(-i)*(oldlevel+1)
                    << std::endl;
        }
      }
    }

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
    // get old time and cycle
    IOWrapperSizeT hdos = 0;
    hdos += sizeof(int);
    hdos += sizeof(int);
    hdos += sizeof(RegionSize);
    hdos += sizeof(RegionIndcs);
    hdos += sizeof(RegionIndcs);
    //std::memcpy(&(pmbp->pmesh->time), &(headerdata[hdos]), sizeof(Real));
    hdos += sizeof(Real);
    //std::memcpy(&(pmbp->pmesh->dt), &(headerdata[hdos]), sizeof(Real));
    hdos += sizeof(Real);
    //std::memcpy(&(pmbp->pmesh->ncycle), &(headerdata[hdos]), sizeof(int));
    delete [] headerdata;

    // allocate idlist buffer and read list of logical locations and cost
    IOWrapperSizeT listsize = sizeof(LogicalLocation) + sizeof(float);
    int nmb_old = 8*oldpart;
    char *idlist = new char[listsize*nmb_old];
    if (global_variable::my_rank == 0) { // only the master process reads the ID list
      if (resfile.Read_bytes(idlist,listsize,nmb_old) != static_cast<unsigned int>(nmb_old)) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Incorrect number of MeshBlocks in restart file; "
                  << "restart file is broken." << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }

    // root process reads size of CC and FC data arrays from restart file
    IOWrapperSizeT variablesize = 2*sizeof(IOWrapperSizeT);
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

    // TODO(@mhguo): tmpcout!
    //if (global_variable::my_rank == 0) {
    //  std::cout << " gets file offset" << std::endl;
    //}
    IOWrapperSizeT headeroffset;
    // master process gets file offset
    if (global_variable::my_rank == 0) {
      headeroffset = resfile.GetPosition();
    }
#if MPI_PARALLEL_ENABLED
    // then broadcasts it
    MPI_Bcast(&headeroffset, sizeof(IOWrapperSizeT), MPI_CHAR, 0, MPI_COMM_WORLD);
#endif

    IOWrapperSizeT ccdata_size, fcdata_size = 0;
    hdos = 0;
    std::memcpy(&ccdata_size, &(variabledata[hdos]), sizeof(IOWrapperSizeT));
    hdos += sizeof(IOWrapperSizeT);
    std::memcpy(&fcdata_size, &(variabledata[hdos]), sizeof(IOWrapperSizeT));

    // allocate arrays for CC data
    HostArray5D<Real> ccin("pgen-ccin", nmb, (nhydro_tot + nmhd_tot), nout3, nout2, nout1);
    if (ccin.size()*sizeof(Real) != ccdata_size) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << " ccin.size=" << ccin.size()*sizeof(Real) 
                << " ccdata_size=" << ccdata_size << " nmb=" << nmb
                << " myrank=" << myrank << " m_old=" << m_old
                << std::endl << "CC data size read from restart file not equal to size "
                << "of Hydro and MHD arrays, restart file is broken." << std::endl;
      exit(EXIT_FAILURE);
    }

    // TODO(@mhguo): tmpcout!
    //if (global_variable::my_rank == 0) {
    //  std::cout << " read" << std::endl;
    //}
    // read CC data into host array
    if (m_old>=0) {
      int mygids = m_old;
      IOWrapperSizeT myoffset = headeroffset + (ccdata_size+fcdata_size)*mygids;
      if (resfile.Read_bytes_at_all(ccin.data(), ccdata_size, 1, myoffset) != 1) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Input hydro data not read correctly from restart "
                  << "file, restart file is broken." << std::endl;
        exit(EXIT_FAILURE);
      }
      myoffset += ccdata_size;

      // copy CC Hydro data to device
      if (phydro != nullptr) {
        DvceArray5D<Real>::HostMirror host_u0 = Kokkos::create_mirror(phydro->u0);
        auto hst_slice = Kokkos::subview(ccin, Kokkos::ALL, std::make_pair(0,nhydro_tot),
                                        Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
        Kokkos::deep_copy(host_u0, hst_slice);
        Kokkos::deep_copy(phydro->u0, host_u0);
      }
    } else {
      int mygids = 0;
      IOWrapperSizeT myoffset = headeroffset + (ccdata_size+fcdata_size)*mygids;
      if (resfile.Read_bytes_at_all(ccin.data(), ccdata_size, 1, myoffset) != 1) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Input hydro data not read correctly from restart "
                  << "file, restart file is broken." << std::endl;
        exit(EXIT_FAILURE);
      }
      myoffset += ccdata_size;
    }
    // TODO(@mhguo): tmpcout!
    //std::cout << " Close:" << myrank << std::endl;
    resfile.Close();
    delete pinput;
  }
  // TODO(@mhguo): tmpcout!
  if (global_variable::my_rank == 0) {
    std::cout << " return" << std::endl;
  }

  return;
}

namespace {
//----------------------------------------------------------------------------------------
//! \fn StratCoolTimeStep
//! \brief Sets the time step for cooling

// Needs to be modified for the radial case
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
  Real temp_unit = pmy_pack->punit->temperature_cgs();
  Real n_unit = pmy_pack->punit->density_cgs()/pmy_pack->punit->mu()
                /pmy_pack->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                      /n_unit/n_unit;
  Real lxmin3 = pm->mesh_size.x3min;
  Real lxmax3 = pm->mesh_size.x3max;
  Real z_width = psn_radti.z_width; // parameter for window function to be applied
  Real z_lim = psn_radti.z_lim; // parameter for window function to be applied
  Real cool_subfactor = psn_radti.cool_subfac; // ratio between cooling time and dt used for time stepping

  // For applying density ceiling
  bool use_dens_ceiling = psn_radti.use_dens_ceiling;
  Real dens_ceiling = psn_radti.dens_ceiling;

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

    // Apply a window function on the heating and cooling when outside the central cube
    Real window_z = 1.0;
    if(fabs(x3v) > z_lim){
      Real abs_z = (fabs(x3v)/z_lim -1.0)/(z_width/(lxmax3-lxmin3));
      window_z = exp(-abs_z * abs_z);
    }

    // add a tiny number
    // Add the weighting function here - maybe have a boolean flag to switch it on
    Real cooling = FLT_MIN + window_z * fabs(w0(m,IDN,k,j,i) *
                            w0(m,IDN,k,j,i) * lambda_cooling );

    if(use_dens_ceiling && (w0(m,IDN,k,j,i) > dens_ceiling)) cooling = FLT_MIN;

    min_dt = fmin((eint/cooling), min_dt);
  }, Kokkos::Min<Real>(dtnew_loc));
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &dtnew_loc, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
#endif 
  // if (global_variable::my_rank == 0) std::cout << "dtnew user " << dtnew_loc << std::endl;
  pm->pgen->dtnew = cool_subfactor * dtnew_loc;


  return;
}

//----------------------------------------------------------------------------------------
//! \fn RadialBoundary
//! \brief Sets boundary condition on surfaces of computational domain and radial regions
// Quantities are held fixed to sink cell for r<r_in
// Quantities at boundaryies are held fixed to initial condition values
// for r<rb_in and r>rb_out

void RadialBoundary(Mesh *pm) {
  auto &indcs = pm->mb_indcs;
  auto &size = pm->pmb_pack->pmb->mb_size;
  auto &eos = (pm->pmb_pack->pmhd != nullptr) ?
              pm->pmb_pack->pmhd->peos->eos_data : pm->pmb_pack->phydro->peos->eos_data;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;  int &ie  = indcs.ie;
  int &js = indcs.js;  int &je  = indcs.je;
  int &ks = indcs.ks;  int &ke  = indcs.ke;

  int nmb = pm->pmb_pack->nmb_thispack;
  auto u0_ = (pm->pmb_pack->pmhd != nullptr) ?
             pm->pmb_pack->pmhd->u0 : pm->pmb_pack->phydro->u0;
  auto &mb_bcs = pm->pmb_pack->pmb->mb_bcs;

  auto &d_arr = psn_radti.dens_arr;

  Real &gamma=psn_radti.gamma;
  Real gm1=(psn_radti.gamma-1.0);
  Real &radentry = psn_radti.rad_entry;
  Real &k0 = psn_radti.k0_entry;
  Real &xi = psn_radti.xi_entry;
  Real &rbin = psn_radti.rb_in;
  Real &rbout = psn_radti.rb_out;
  Real &rin = psn_radti.r_in;
  Real &sinkd = psn_radti.sink_d;
  Real &sinkt = psn_radti.sink_t;
  Real sinke = sinkd*sinkt/(gamma-1.0);
  //Real tfloor = psn_radti.tfloor;

  //bool tmp = mb_bcs.h_view(0,BoundaryFace::inner_x1)==BoundaryFlag::user;
  //std::cout << tmp << std::endl;

  par_for("fixed_radial", DevExeSpace(),0,nmb-1,ks-ng,ke+ng,js-ng,je+ng,is-ng,ie+ng,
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

    if (rad < rin) {
      u0_(m,IDN,k,j,i) = sinkd;
      u0_(m,IEN,k,j,i) = sinke;
      u0_(m,IM1,k,j,i) = 0.0;
      u0_(m,IM2,k,j,i) = 0.0;
      u0_(m,IM3,k,j,i) = 0.0;
    }

    if (rad < rbin) {
      Real x = rad/radentry;
      Real rho = DensFnDevice(x,d_arr);
      Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);

      u0_(m,IDN,k,j,i) = rho;
      u0_(m,IM1,k,j,i) = 0.0;
      u0_(m,IM2,k,j,i) = 0.0;
      u0_(m,IM3,k,j,i) = 0.0;
      if (eos.is_ideal) {
        u0_(m,IEN,k,j,i) = pgas/gm1;
      }
    }

    if (rad > rbout) {
      Real x = rad/radentry;
      Real rho = DensFnDevice(x,d_arr);
      Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);

      u0_(m,IDN,k,j,i) = rho;
      u0_(m,IM1,k,j,i) = 0.0;
      u0_(m,IM2,k,j,i) = 0.0;
      u0_(m,IM3,k,j,i) = 0.0;
      if (eos.is_ideal) {
        u0_(m,IEN,k,j,i) = pgas/gm1;
      }
    }

    // apply temperature floor
    //Real dens = u0_(m,IDN,k,j,i);
    //Real e_k = 0.5*(SQR(u0_(m,IM1,k,j,i))+SQR(u0_(m,IM2,k,j,i))+SQR(u0_(m,IM3,k,j,i)))
    //           /dens;
    //Real tmp = gm1*(u0_(m,IEN,k,j,i) - e_k)/dens;
    //if (tmp<tfloor) {
    //  u0_(m,IEN,k,j,i) = dens*tfloor/gm1 + e_k;
    //  printf("m=%d k=%d j=%d i=%d dens=%.4e tmp=%.4e \
    //          ek=%.4e etot_new=%.4e\n",
    //          m,k,j,k,dens,tmp,e_k,u0_(m,IEN,k,j,i));
    //}
  });

  par_for("fixed_x1", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n2-1),0,(ng-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // inner x1 boundary
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    if (mb_bcs.d_view(m,BoundaryFace::inner_x1)==BoundaryFlag::user) {
      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));
      Real x = rad/radentry;
      Real rho = DensFnDevice(x,d_arr);
      Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);
      u0_(m,IDN,k,j,i) = rho;
      if (eos.is_ideal) {
          u0_(m,IEN,k,j,i) = pgas/gm1;
      }
      u0_(m,IM1,k,j,i) = 0.0;
      u0_(m,IM2,k,j,i) = 0.0;
      u0_(m,IM3,k,j,i) = 0.0;
    }

    // outer x1 boundary
    x1v = CellCenterX((ie+i+1)-is, indcs.nx1, x1min, x1max);

    if (mb_bcs.d_view(m,BoundaryFace::outer_x1)==BoundaryFlag::user) {
      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));
      Real x = rad/radentry;
      Real rho = DensFnDevice(x,d_arr);
      Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);
      u0_(m,IDN,k,j,(ie+i+1)) = rho;
      if (eos.is_ideal) {
          u0_(m,IEN,k,j,(ie+i+1)) = pgas/gm1;
      }
      u0_(m,IM1,k,j,(ie+i+1)) = 0.0;
      u0_(m,IM2,k,j,(ie+i+1)) = 0.0;
      u0_(m,IM3,k,j,(ie+i+1)) = 0.0;
    }
  });

  par_for("fixed_x2", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(ng-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // inner x2 boundary
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    if (mb_bcs.d_view(m,BoundaryFace::inner_x2)==BoundaryFlag::user) {
      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));
      Real x = rad/radentry;
      Real rho = DensFnDevice(x,d_arr);
      Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);
      u0_(m,IDN,k,j,i) = rho;
      if (eos.is_ideal) {
          u0_(m,IEN,k,j,i) = pgas/gm1;
      }
      u0_(m,IM1,k,j,i) = 0.0;
      u0_(m,IM2,k,j,i) = 0.0;
      u0_(m,IM3,k,j,i) = 0.0;
    }

    // outer x2 boundary
    x2v = CellCenterX((je+j+1)-js, indcs.nx2, x2min, x2max);

    if (mb_bcs.d_view(m,BoundaryFace::outer_x2)==BoundaryFlag::user) {
      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));
      Real x = rad/radentry;
      Real rho = DensFnDevice(x,d_arr);
      Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);
      u0_(m,IDN,k,(je+j+1),i) = rho;
      if (eos.is_ideal) {
          u0_(m,IEN,k,(je+j+1),i) = pgas/gm1;
      }
      u0_(m,IM1,k,(je+j+1),i) = 0.0;
      u0_(m,IM2,k,(je+j+1),i) = 0.0;
      u0_(m,IM3,k,(je+j+1),i) = 0.0;
    }
  });

  par_for("fixed_ix3", DevExeSpace(),0,(nmb-1),0,(ng-1),0,(n2-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // inner x3 boundary
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    if (mb_bcs.d_view(m,BoundaryFace::inner_x3)==BoundaryFlag::user) {
      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));
      Real x = rad/radentry;
      Real rho = DensFnDevice(x,d_arr);
      Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);
      u0_(m,IDN,k,j,i) = rho;
      if (eos.is_ideal) {
          u0_(m,IEN,k,j,i) = pgas/gm1;
      }
      u0_(m,IM1,k,j,i) = 0.0;
      u0_(m,IM2,k,j,i) = 0.0;
      u0_(m,IM3,k,j,i) = 0.0;
    }

    // outer x3 boundary
    x3v = CellCenterX((ke+k+1)-ks, indcs.nx3, x3min, x3max);

    if (mb_bcs.d_view(m,BoundaryFace::outer_x3)==BoundaryFlag::user) {
      Real rad = sqrt(SQR(x1v)+SQR(x2v)+SQR(x3v));
      Real x = rad/radentry;
      Real rho = DensFnDevice(x,d_arr);
      Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);
      u0_(m,IDN,(ke+k+1),j,i) = rho;
      if (eos.is_ideal) {
          u0_(m,IEN,(ke+k+1),j,i) = pgas/gm1;
      }
      u0_(m,IM1,(ke+k+1),j,i) = 0.0;
      u0_(m,IM2,(ke+k+1),j,i) = 0.0;
      u0_(m,IM3,(ke+k+1),j,i) = 0.0;
    }
  });

  return;
}

//----------------------------------------------------------------------------------------
//! \fn RadialBoundary
//! \brief Sets boundary condition on surfaces of computational domain and radial regions

// TODO(@mhguo): write a correct output value such as accretion rate
void sn_radtiHistOutput(HistoryData *pdata, Mesh *pm) {
  //int n0 = pdata->nhist;
  int n0 = 0;
  const int nuser = 58;
  pdata->nhist = n0 + nuser;
  const char *data_label[nuser] = {
    "Mdot",  "Mglb",  "M_in",  "Lx_in", "Ly_in", "Lz_in", "L_in",  
    "Vcold", "Mcold", "Lx_c",  "Ly_c",  "Lz_c",  "L_c",   
    "Vwarm", "Mwarm", "Lx_w",  "Ly_w",  "Lz_w",  "L_w",   
    "Mdotc", "Vinc",  "Minc",  "Lx_ic", "Ly_ic", "Lz_ic", "L_ic",
    "Mdotw", "Vinw",  "Minw",  "Lx_iw", "Ly_iw", "Lz_iw", "L_iw",
    "Mdoth", "Vinh",  "Minh",  "Lx_ih", "Ly_ih", "Lz_ih", "L_ih",
    "V0c",   "M0c",   "V0w",   "M0w",   "V0h",   "M0h",
    "V1c",   "M1c",   "V1w",   "M1w",   "V1h",   "M1h",
    "V2c",   "M2c",   "V2w",   "M2w",   "V2h",   "M2h",
    //"pr_in", "pr_ic", "pr_iw", "pr_ih", 
    //"Lx0c",  "Ly0c",  "Lz0c",  "L0c",   
  };
  for (int n=0; n<nuser; ++n) {
    pdata->label[n0+n] = data_label[n];
  }

  Real &rin = psn_radti.r_in;
  Real &rbout = psn_radti.rb_out;
  Real &radentry = psn_radti.rad_entry;
  Real &k0 = psn_radti.k0_entry;
  Real &xi = psn_radti.xi_entry;
  auto &d_arr = psn_radti.dens_arr;
  Real gamma = psn_radti.gamma;
  Real gm1 = gamma - 1.0;
  Real t_cold = psn_radti.t_cold;
  Real tf_hot = psn_radti.tf_hot;
  // capture class variabels for kernel
  auto &u0_ = (pm->pmb_pack->pmhd != nullptr) ?
              pm->pmb_pack->pmhd->u0 : pm->pmb_pack->phydro->u0;
  auto &w0_ = (pm->pmb_pack->pmhd != nullptr) ?
              pm->pmb_pack->pmhd->w0 : pm->pmb_pack->phydro->w0;
  auto &size = pm->pmb_pack->pmb->mb_size;

  // loop over all MeshBlocks in this pack
  auto &indcs = pm->pmb_pack->pmesh->mb_indcs;
  int is = indcs.is; int nx1 = indcs.nx1;
  int js = indcs.js; int nx2 = indcs.nx2;
  int ks = indcs.ks; int nx3 = indcs.nx3;
  const int nmkji = (pm->pmb_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  array_sum::GlobalSum sum_this_mb0;
  array_sum::GlobalSum sum_this_mb1;
  array_sum::GlobalSum sum_this_mb2;
  // store data into hdata array
  for (int n=0; n<NREDUCTION_VARIABLES; ++n) {
    sum_this_mb0.the_array[n] = 0.0;
    sum_this_mb1.the_array[n] = 0.0;
    sum_this_mb2.the_array[n] = 0.0;
  }
  Kokkos::parallel_reduce("UserHistSums",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum0,
  array_sum::GlobalSum &mb_sum1, array_sum::GlobalSum &mb_sum2) {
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

    Real &dens = u0_(m,IDN,k,j,i);
    Real &mom1 = u0_(m,IM1,k,j,i);
    Real &mom2 = u0_(m,IM2,k,j,i);
    Real &mom3 = u0_(m,IM3,k,j,i);

    //Real temp = gm1 * (u0_(m,IEN,k,j,i) - 0.5*(SQR(mom1)+SQR(mom2)+SQR(mom3))/dens) / dens;
    Real temp = gm1 * w0_(m,IEN,k,j,i)/w0_(m,IDN,k,j,i);

    Real x = rad/radentry;
    Real rho_ini = DensFnDevice(x,d_arr);
    Real pgas_ini = 0.5*k0*(1.0+pow(x,xi))*pow(rho_ini,gamma);
    Real temp_ini = pgas_ini/rho_ini;
    Real t_hot = tf_hot*temp_ini;
    
    //Real coldgas = (temp<1e-2)? vol*dens : 0.0;

    Real mdot = 0.0;
    Real mdot_c = 0.0;
    Real mdot_w = 0.0;
    Real mdot_h = 0.0;
    if (rad>rin && rad<rin*1.2) {
      mdot = (mom1*x1v+mom2*x2v+mom3*x3v)/rad*vol/(rin*0.2);
      if (temp<t_cold) {
        mdot_c = mdot;
      } else if (temp<t_hot) {
        mdot_w = mdot;
      } else {
        mdot_h = mdot;
      }
    }

    Real dv_glb = (rad>rin && rad<rbout)? vol : 0.0;
    Real dm_glb = dv_glb*dens;

    Real dv_cold = (temp<t_cold)? vol : 0.0;
    Real dv_warm = (temp>=t_cold && temp<t_hot)? vol : 0.0;
    Real dv_hot = (temp>=t_hot)? vol : 0.0;
    Real dv_in = (rad>rin && rad<rin*1.2)? vol : 0.0;
    Real dv_r0 = (rad>rin && rad<1.0e-3)? vol : 0.0;
    Real dv_r1 = (rad>rin && rad<1.0e-2)? vol : 0.0;
    Real dv_r2 = (rad>rin && rad<1.0e-1)? vol : 0.0;

    Real dv_inc = fmin(dv_in,dv_cold);
    Real dv_inw = fmin(dv_in,dv_warm);
    Real dv_inh = fmin(dv_in,dv_hot);

    Real dv_r0c = fmin(dv_r0,dv_cold);
    Real dv_r0w = fmin(dv_r0,dv_warm);
    Real dv_r0h = fmin(dv_r0,dv_hot);

    Real dv_r1c = fmin(dv_r1,dv_cold);
    Real dv_r1w = fmin(dv_r1,dv_warm);
    Real dv_r1h = fmin(dv_r1,dv_hot);

    Real dv_r2c = fmin(dv_r2,dv_cold);
    Real dv_r2w = fmin(dv_r2,dv_warm);
    Real dv_r2h = fmin(dv_r2,dv_hot);
    
    Real dm_cold = dv_cold*dens;
    Real lx_c = dv_cold*(x2v*mom3 - x3v*mom2);
    Real ly_c = dv_cold*(x3v*mom1 - x1v*mom3);
    Real lz_c = dv_cold*(x1v*mom2 - x2v*mom1);
    Real l_c = sqrt(SQR(lx_c)+SQR(ly_c)+SQR(lz_c));

    Real dm_warm = dv_warm*dens;
    Real lx_w = dv_warm*(x2v*mom3 - x3v*mom2);
    Real ly_w = dv_warm*(x3v*mom1 - x1v*mom3);
    Real lz_w = dv_warm*(x1v*mom2 - x2v*mom1);
    Real l_w = sqrt(SQR(lx_w)+SQR(ly_w)+SQR(lz_w));

    Real dm_in = dv_in*dens;
    Real lx_in = dv_in*(x2v*mom3 - x3v*mom2);
    Real ly_in = dv_in*(x3v*mom1 - x1v*mom3);
    Real lz_in = dv_in*(x1v*mom2 - x2v*mom1);
    Real l_in = sqrt(SQR(lx_in)+SQR(ly_in)+SQR(lz_in));

    Real dm_inc = dv_inc*dens;
    Real lx_inc = dv_inc*(x2v*mom3 - x3v*mom2);
    Real ly_inc = dv_inc*(x3v*mom1 - x1v*mom3);
    Real lz_inc = dv_inc*(x1v*mom2 - x2v*mom1);
    Real l_inc = sqrt(SQR(lx_inc)+SQR(ly_inc)+SQR(lz_inc));

    Real dm_inw = dv_inw*dens;
    Real lx_inw = dv_inw*(x2v*mom3 - x3v*mom2);
    Real ly_inw = dv_inw*(x3v*mom1 - x1v*mom3);
    Real lz_inw = dv_inw*(x1v*mom2 - x2v*mom1);
    Real l_inw = sqrt(SQR(lx_inw)+SQR(ly_inw)+SQR(lz_inw));

    Real dm_inh = dv_inh*dens;
    Real lx_inh = dv_inh*(x2v*mom3 - x3v*mom2);
    Real ly_inh = dv_inh*(x3v*mom1 - x1v*mom3);
    Real lz_inh = dv_inh*(x1v*mom2 - x2v*mom1);
    Real l_inh = sqrt(SQR(lx_inh)+SQR(ly_inh)+SQR(lz_inh));

    Real dm_r0c = dv_r0c*dens;
    Real dm_r0w = dv_r0w*dens;
    Real dm_r0h = dv_r0h*dens;

    Real dm_r1c = dv_r1c*dens;
    Real dm_r1w = dv_r1w*dens;
    Real dm_r1h = dv_r1h*dens;

    Real dm_r2c = dv_r2c*dens;
    Real dm_r2w = dv_r2w*dens;
    Real dm_r2h = dv_r2h*dens;

    Real vars[nuser] = {
      mdot,    dm_glb,  dm_in,   lx_in,   ly_in,   lz_in,   l_in,  
      dv_cold, dm_cold, lx_c,    ly_c,    lz_c,    l_c,   
      dv_warm, dm_warm, lx_w,    ly_w,    lz_w,    l_w,   
      mdot_c,  dv_inc,  dm_inc,  lx_inc,  ly_inc,  lz_inc,  l_inc,
      mdot_w,  dv_inw,  dm_inw,  lx_inw,  ly_inw,  lz_inw,  l_inw,
      mdot_h,  dv_inh,  dm_inh,  lx_inh,  ly_inh,  lz_inh,  l_inh,
      dv_r0c,  dm_r0c,  dv_r0w,  dm_r0w,  dv_r0h,  dm_r0h,
      dv_r1c,  dm_r1c,  dv_r1w,  dm_r1w,  dv_r1h,  dm_r1h,
      dv_r2c,  dm_r2c,  dv_r2w,  dm_r2w,  dv_r2h,  dm_r2h,
    };

    // Hydro conserved variables:
    array_sum::GlobalSum hvars0;
    array_sum::GlobalSum hvars1;
    array_sum::GlobalSum hvars2;
    for (int n=0; n<NREDUCTION_VARIABLES; ++n) {
      hvars0.the_array[n] = vars[n];
      hvars1.the_array[n] = vars[n+NREDUCTION_VARIABLES];
    }
    for (int n=0; n<nuser-2*NREDUCTION_VARIABLES; ++n) {
      hvars2.the_array[n] = vars[n+2*NREDUCTION_VARIABLES];
    }

    // fill rest of the_array with zeros, if nhist < NHISTORY_VARIABLES
    for (int n=nuser-2*NREDUCTION_VARIABLES; n<NREDUCTION_VARIABLES; ++n) {
      hvars2.the_array[n] = 0.0;
    }

    // sum into parallel reduce
    mb_sum0 += hvars0;
    mb_sum1 += hvars1;
    mb_sum2 += hvars2;
  }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb0),
     Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb1),
     Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb2));

  // store data into hdata array
  for (int n=0; n<NREDUCTION_VARIABLES; ++n) {
    pdata->hdata[n0+n] = sum_this_mb0.the_array[n];
    pdata->hdata[NREDUCTION_VARIABLES+n0+n] = sum_this_mb1.the_array[n];
  }
  for (int n=0; n<nuser-2*NREDUCTION_VARIABLES; ++n) {
    pdata->hdata[2*NREDUCTION_VARIABLES+n0+n] = sum_this_mb2.the_array[n];
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void AddUserSrcs()
//! \brief Add User Source Terms
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddUserSrcs(Mesh *pm, const Real bdt) {
  DvceArray5D<Real> &u0 = (pm->pmb_pack->pmhd != nullptr) ?
                          pm->pmb_pack->pmhd->u0 : pm->pmb_pack->phydro->u0;
  const DvceArray5D<Real> &w0 = (pm->pmb_pack->pmhd != nullptr) ?
                                pm->pmb_pack->pmhd->w0 : pm->pmb_pack->phydro->w0;
  const EOS_Data &eos_data = (pm->pmb_pack->pmhd != nullptr) ?
                             pm->pmb_pack->pmhd->peos->eos_data :
                             pm->pmb_pack->phydro->peos->eos_data;
  if (psn_radti.ndiag>0 && pm->ncycle % psn_radti.ndiag == 0) {
    Diagnostic(pm,bdt,u0,w0,eos_data);
  }
  if (psn_radti.potential) {
    //std::cout << "AddAccel" << std::endl;
    AddAccel(pm,bdt,u0,w0,eos_data);
  }
  if (psn_radti.cooling) {
    //std::cout << "AddISMCooling" << std::endl;
    AddISMCooling(pm,bdt,u0,w0,eos_data);
  }
  if (pm->time >= psn_radti.heat_beg_time) {
    if (psn_radti.heating_ini) {
      //std::cout << "AddHeating" << std::endl;
      AddHeating(pm,bdt,u0,w0,eos_data);
    }
    if (psn_radti.heating_ana) {
      //std::cout << "AddAnaHeating" << std::endl;
      AddAnaHeating(pm,bdt,u0,w0,eos_data);
    }
    if (psn_radti.heating_SN) {
      //std::cout << "AddSNHeating" << std::endl;
      AddSNHeating(pm,bdt,u0);
    }
    if (psn_radti.heating_equ) {
      //std::cout << "AddEquHeating" << std::endl;
      AddEquHeating(pm,bdt,u0,w0,eos_data);
    }
    if (psn_radti.heating_mdot) {
      //std::cout << "AddMdotHeating" << std::endl;
      AddMdotHeating(pm,bdt,u0,w0,eos_data);
    }
    if (psn_radti.heating_pow) {
      //std::cout << "AddPowHeating" << std::endl;
      AddPowHeating(pm,bdt,u0,w0,eos_data);
    }
  }
  // TODO(@mhguo): write a reasonable initial perturbation
  //if (psn_radti.turb_init) {
  //  psn_radti.pturb->InitializeModes(1);
  //  psn_radti.pturb->AddForcing(1);
  //  delete psn_radti.pturb;
  //  psn_radti.turb_init = false;
  //}
  // (@mhguo) change inner radius, if necessary
  if (psn_radti.r_in_new<psn_radti.r_in_old) {
    Real t_now = pm->time-psn_radti.r_in_beg_t;
    if (t_now<=0.0) {
      psn_radti.r_in = psn_radti.r_in_old;
    }
    else if (t_now<psn_radti.r_in_sof_t) {
      Real t_ratio = (pm->time-psn_radti.r_in_beg_t)/psn_radti.r_in_sof_t;
      Real &rino = psn_radti.r_in_old;
      Real &rinn = psn_radti.r_in_new;
      //psn_radti.r_in = std::pow(rinn,t_ratio)*std::pow(rino,(1.0-t_ratio));
      psn_radti.r_in = rinn*t_ratio+rino*(1.0-t_ratio);
    } else {
      psn_radti.r_in = psn_radti.r_in_new;
    }
    if (global_variable::my_rank == 0 && pm->ncycle%psn_radti.ndiag==0) {
      std::cout << " r_in=" << psn_radti.r_in << std::endl;
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void AddAccel()
//! \brief Add Acceleration
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddAccel(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
              const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
              // const DvceArray5D<Real> &bcc, const AthenaArray<Real> &rad_arr,
              // const AthenaArray<Real> &press_arr, const AthenaArray<Real> &mom_arr)
  MeshBlockPack *pmy_pack = pm->pmb_pack;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  auto size = pmy_pack->pmb->mb_size;
  Real &mbh = psn_radti.m_bh;
  Real &mstar = psn_radti.m_star;
  Real &rstar = psn_radti.r_star;
  Real &mdm = psn_radti.m_dm;
  Real &rdm = psn_radti.r_dm;
  Real &rin = psn_radti.r_in;
  Real grav = pmy_pack->punit->grav_constant();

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

    Real accel = Acceleration(rad,mbh,mstar,rstar,mdm,rdm,grav);
    if (rad < rin) {
      // Potential = -GM/(r^2+r_a^2*exp(-r^2/r_a^2))^0.5
      Real r_a = 0.5*rin;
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
//! \fn void SourceTerms::AddHeating()
//! \brief Add heating source terms in the energy equations.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars

void AddHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pmbp->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  auto &size = pmbp->pmb->mb_size;
  int nmb1 = pmbp->nmb_thispack - 1;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real temp_unit = pmbp->punit->temperature_cgs();
  Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                /pmbp->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit/n_unit;

  Real &radentry = psn_radti.rad_entry;
  Real &k0 = psn_radti.k0_entry;
  Real &xi = psn_radti.xi_entry;
  auto &d_arr = psn_radti.dens_arr;
  Real fac_heat = psn_radti.fac_heat;
  if (pm->time-psn_radti.heat_beg_time < psn_radti.heat_sof_time) {
    fac_heat *= SQR(sin(0.5*M_PI*(pm->time-psn_radti.heat_beg_time)/psn_radti.heat_sof_time));
  }

  par_for("add_heating", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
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

    Real x = rad/radentry;
    Real rho = DensFnDevice(x,d_arr);
    Real pgas = 0.5*k0*(1.0+pow(x,xi))*pow(rho,gamma);
    // temperature in cgs unit
    Real temp = temp_unit*pgas/rho;

    Real lambda_cooling = ISMCoolFn(temp)/cooling_unit;
    Real gamma_heating = fac_heat * rho * lambda_cooling;

    u0(m,IEN,k,j,i) += bdt * w0(m,IDN,k,j,i) * gamma_heating;
  });
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void AddISMCooling()
//! \brief Add explict ISM cooling and heating source terms in the energy equations.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars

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
  Real temp_unit = pmy_pack->punit->temperature_cgs();
  Real n_unit = pmy_pack->punit->density_cgs()/pmy_pack->punit->mu()
                /pmy_pack->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                      /n_unit/n_unit;
  Real heating_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()/n_unit;


  Real lxmin3 = pm->mesh_size.x3min;
  Real lxmax3 = pm->mesh_size.x3max;
  Real z_width = psn_radti.z_width; // parameter for window function to be applied
  Real z_lim = psn_radti.z_lim; // parameter for window function to be applied

  // For applying density ceiling
  bool use_dens_ceiling = psn_radti.use_dens_ceiling;
  Real dens_ceiling = psn_radti.dens_ceiling;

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
      Real cooling =  window_z * dens * dens * lambda_cooling;

      // Do not cool if density is above the density ceiling value
      if(use_dens_ceiling && (w0(m,IDN,k,j,i) > dens_ceiling)) cooling = FLT_MIN;
      
      Real dt_cool = (eint/(FLT_MIN + fabs(cooling)));
      Real bdt_cool = beta*cfl_no*dt_cool;
      if (bdt_now+bdt_cool<bdt) {
        // printf("Cooling time step = %.16f\n",bdt_cool);
        u0(m,IEN,k,j,i) -= bdt_cool * cooling;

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
        u0(m,IEN,k,j,i) -= (bdt-bdt_now) * cooling;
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
    if (psn_radti.ndiag>0 && pm->ncycle % psn_radti.ndiag == 0) {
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
//! \fn void SourceTerms::AddAnaHeating()
//! \brief Add an analytical heating source terms in the energy equations.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars

void AddAnaHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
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
  Real tfloor = eos_data.tfloor;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real radpow = psn_radti.radpow_heat;
  Real temp_unit = pmbp->punit->temperature_cgs();
  Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                /pmbp->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                      /n_unit/n_unit;

  Real s0 = 0.0, s1 = 0.0;
  Kokkos::parallel_reduce("sum_cooling", Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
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

    Real hnorm = w0(m,IDN,k,j,i)*pow(rad,radpow);
    Real lambda_cooling = ISMCoolFn(temp)/cooling_unit;
    Real q_cooling = w0(m,IDN,k,j,i)*w0(m,IDN,k,j,i)*lambda_cooling;
    Real dens = w0(m,IDN,k,j,i);
    if (gm1*(eint-q_cooling*bdt)/dens<tfloor) {
      q_cooling = (eint-dens*tfloor/gm1)/bdt;
    }
    if (temp/temp_unit<=tfloor) {
      q_cooling = 0.0;
    }

    sum_s0 += vol*hnorm;
    sum_s1 += vol*q_cooling;
  }, Kokkos::Sum<Real>(s0), Kokkos::Sum<Real>(s1));

#if MPI_PARALLEL_ENABLED
  Real s_arr[2] = {s0,s1};
  Real gs_arr[2] = {0.0,0.0};
  MPI_Allreduce(s_arr, gs_arr, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  s0 = gs_arr[0];
  s1 = gs_arr[1];
#endif

  Real hnorm = s1/s0;

  if (global_variable::my_rank == 0 && pmbp->pmesh->ncycle % 10 == 0) {
    std::cout << " s0=" << s0 << " s1=" << s1 << " hnorm=" << hnorm << std::endl;
  }

  par_for("add_ana_heating", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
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

    Real gamma_heating = hnorm*pow(rad,radpow);

    u0(m,IEN,k,j,i) += bdt * w0(m,IDN,k,j,i) * gamma_heating;
  });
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

  Real rmin_heat = psn_radti.rmin_heat;
  Real rmax_heat = psn_radti.rmax_heat;
  int weight = psn_radti.heat_weight;
  int bins = psn_radti.bins_heat;
  Real logr0 = psn_radti.logr_heat;
  Real logh = psn_radti.logh_heat;
  auto &v_arr = psn_radti.v_arr;
  auto &c_arr = psn_radti.c_arr;
  auto &logcoolarr = psn_radti.logcooling_arr;
  if (pm->ncycle % psn_radti.heat_cycle == 0) {

    for ( int i = 0; i < psn_radti.bins_heat; i++ ) {
      v_arr.the_array[i] = 0.0;
      c_arr.the_array[i] = 0.0;
      logcoolarr.h_view(i) = 0.0;
    }

    Kokkos::parallel_reduce("sum_radial",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, array_sn_radti::RadSum &varr, array_sn_radti::RadSum &carr) {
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
        int ipps = GetRadialIndex(rad,logr0,logh,bins);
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

        Real lambda_cooling = ISMCoolFn(temp_unit*w_temp)/cooling_unit;
        // soft function
        lambda_cooling *= exp(-1.0e1*pow(tfloor/w_temp,4.0));
        Real q_cooling = w_dens*w_dens*lambda_cooling;
        Real bde = -q_cooling*bdt;
        
        // make sure cooling is not too fast
        //if (bde < -0.5*u_eint) {
        //  bde = -0.5*u_eint;
        //}
        //if (u_temp<=tfloor*2.0) {
        if (w_temp<=tfloor*10.0) {
          bde = 0.0;
        }
        else if (gm1*(u_eint+bde)/u_d<tfloor*1.001) {
          //printf("q_cooling: m=%d %d %d %d dens=%0.4e temp=%0.4e etot=%0.4e q_cool=%0.4e q_new=%0.4e\n",
          //       m,k,j,i,dens,temp,u0(m,IEN,k,j,i),q_cooling,(eint-dens*tfloor/gm1)/bdt);
          bde = (u_d*tfloor/gm1-u_eint);
        }
        q_cooling = -bde/bdt;
        q_cooling = fmax(q_cooling,0.0);
        //if (m==19 && k==4 && j==4 && i==4) {
        //  printf("sum_radial: i=%d rad=%0.6e vol=%0.6e dens=%0.6e temp=%0.6e \
        //        q_cooling=%0.6e\n", ipps,rad,vol,w0(m,IDN,k,j,i),temp,q_cooling);
        //}
        // TODO(@mhguo): tmpcout!
        //if (q_cooling<0.0) {
        //  printf("q_cooling: m=%d %d %d %d dens=%0.4e temp=%0.4e etot=%0.4e q_cool=%0.4e q_new=%0.4e\n",
        //         m,k,j,i,w_dens,w_temp,u0(m,IEN,k,j,i),q_cooling,(u_eint-w_dens*tfloor/gm1)/bdt);
        //}
        Real dvar = (weight == 0)? vol : vol*w_dens;
        varr.the_array[ipps] += dvar;
        carr.the_array[ipps] += vol*q_cooling;
      }
    }, Kokkos::Sum<array_sn_radti::RadSum>(v_arr), Kokkos::Sum<array_sn_radti::RadSum>(c_arr));

    Real tmpfac = psn_radti.fac_heat;
    if (pm->time-psn_radti.heat_beg_time < psn_radti.heat_sof_time) {
      tmpfac *= SQR(sin(0.5*M_PI*(pm->time-psn_radti.heat_beg_time)/psn_radti.heat_sof_time));
    } 
    #if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &(v_arr.the_array[0]), bins, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &(c_arr.the_array[0]), bins, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    #endif
    for ( int i = 0; i < bins; i++ ) {
      if (v_arr.the_array[i]>0.0) {
        c_arr.the_array[i] *= tmpfac/v_arr.the_array[i]; // a factor
        if (c_arr.the_array[i]>0.0) {
          logcoolarr.h_view(i) = std::log10(c_arr.the_array[i]);
        } else {
          logcoolarr.h_view(i) = -100.0; //1e-100
        }
        // TODO(@mhguo): tmpcout!
        //if (global_variable::my_rank == 0){
        //  printf("equheat i=%d c=%.4e logc=%.4e\n",
        //  i,c_arr.the_array[i],logcoolarr.h_view(i));
        //}
      }
    }

    logcoolarr.template modify<HostMemSpace>();
    logcoolarr.template sync<DevExeSpace>();

  }

  //if (global_variable::my_rank == 0){
  //  for ( int i = 0; i < bins; i++ ) {
  //    std::cout << "i=" << i << "  r="
  //    << std::pow(10.0,i*psn_radti.logh_heat+psn_radti.logr_heat)
  //    << "  cool=" << c_arr.the_array[i] << std::endl;
  //  }
  //}

  par_for("add_equ_heating", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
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

    if (rmin_heat <= rad && rad <= rmax_heat) {
      Real var = GetRadialVar(logcoolarr,rad,logr0,logh,bins);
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
      //if (m==19 && k==4 && j==4 && i==4) {
      //  printf("q_heating: rad=%0.6e q_heating=%0.6e\n",rad,q_heating);
      //}
      u0(m,IEN,k,j,i) += bdt * q_heating;
    }
  });
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::AddPowHeating()
//! \brief Add an analytical heating source terms in the energy equations.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars

void AddPowHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pmbp->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  auto &size = pmbp->pmb->mb_size;
  int nmb1 = pmbp->nmb_thispack - 1;
  Real radh = psn_radti.rad_heat;
  Real radpow = psn_radti.radpow_heat;
  Real hnorm = psn_radti.heatnorm;

  par_for("add_pow_heating", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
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

    //Real gamma_heating = 2e-4*pow(rad,-1.5) + hnorm*pow(rad+radh,radpow);
    Real gamma_heating = hnorm*pow(rad+radh, radpow);

    u0(m,IEN,k,j,i) += bdt * w0(m,IDN,k,j,i) * gamma_heating;
  });
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::AddSNHeating()
//! \brief Add SN heating source terms using randomly generated injection points.
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddSNHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0) {
  auto pmy_pack = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  auto &size = pmy_pack->pmb->mb_size;
  int &nmb = pmy_pack->nmb_thispack;
  EOS_Data &eos = pmy_pack->phydro->peos->eos_data;
  int is = indcs.is, ie = indcs.ie, nx1 = indcs.nx1;
  int js = indcs.js, je = indcs.je, nx2 = indcs.nx2;
  int ks = indcs.ks, ke = indcs.ke, nx3 = indcs.nx3;

  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;

  Real z_lim   = psn_radti.z_lim; // parameter for window function to be applied
  Real z_width = psn_radti.z_width; // parameter for window function to be applied
  int n_slabs  = psn_radti.n_slabs; // number of slabs into which SN will be distributed 

  Real H_sn    = psn_radti.H_sn;    // scale height of SN distribution function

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
    Real expmean_n_sn = psn_radti.hrate_sn/psn_radti.e_sn * pm->dt * slab_normalisation;
    int64_t seed_sn_ = (-pm->ncycle-1)*n_slabs - i_slab;
    std::default_random_engine generator;
    generator.seed(seed_sn_);
    std::poisson_distribution<int> distribution(expmean_n_sn); 
    
    int n_sn = fmin(distribution(generator), psn_radti.max_n_sn);
    // Real dt_src  = pmy_pack->phydro->psrc->dtnew;
    // Real dt_n_sn = std::numeric_limits<Real>::max();
    // if(n_sn==psn_radti.max_n_sn){
    //   dt_n_sn = 0.5*psn_radti.max_n_sn*psn_radti.e_sn/psn_radti.hrate_sn;
    //   pmy_pack->phydro->psrc->dtnew = fmin(dt_src, dt_n_sn);
    //   if(global_variable::my_rank == 0 && bdt==pm->dt) std::cout << "dt_src " << dt_src << " dt_n_sn " << dt_n_sn << std::endl;
    // }  
    // TODO @rajsekhar: set a reduced time step if we get n_sn or expmean_n_sn>max_n_sn

    //For testing
    // if(pm->ncycle<=10) n_sn=1;
    // n_sn=0;
    // if(pm->ncycle==1) n_sn=1;
    // else n_sn=0;

    // std::cout << "n_sn = " << n_sn << std::endl;

    if(n_sn>0 && pm->ncycle>0){

      // if(global_variable::my_rank == 0 && bdt==pm->dt) std::cout << "n_sn " << n_sn << " exp sn rate " << psn_radti.hrate_sn/psn_radti.e_sn << " expmean_n_sn in this time step " << expmean_n_sn << std::endl;
      if(global_variable::my_rank == 0 && bdt==pm->dt) std::cout << "i_slab " << i_slab << " n_sn " << n_sn << std::endl;
      // if(bdt==pm->dt) std::cout << "Memory allocated to SN locations." << std::endl;

      // edited till here @rajsekhar96 3 Oct 2022
      // first generate co-ordinates for each supernova to be injected

      // Initialise the location of SN injection points

      // We shall generate the x1, x2 and x3 center of the supernovae using 
      // the uniform random number generator 
      // std::cout << "SNheating lx min and max arrays initialized" << std::endl;

      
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
          // OutputFilename="SN_injection_points.data";
          // std::ofstream Outputfile(OutputFilename.c_str());
          // Outputfile << "t" <<  std::setw(20) << "x1" <<  std::setw(20) << "x2" <<  std::setw(20) << "x3"<<"\n";

          std :: cout << std::scientific << "xcenter_sn, " << pm->time << ", " << xcenter_sn_.h_view(0) << ", " << xcenter_sn_.h_view(1) << ", " << xcenter_sn_.h_view(2) <<"\n";
        }




        // for testing
        // xcenter_sn_.h_view(0) = 0.5*(lxmax1+lxmin1);
        // xcenter_sn_.h_view(1) = 0.5*(lxmax2+lxmin2);
        // xcenter_sn_.h_view(2) = 0.5*(lxmax3+lxmin3);
        // std::cout << "my_rank " << global_variable::my_rank << std::endl;
        // std::cout << "RK3 time step " << bdt << std::endl;
        // std::cout << "time step stored in pm " << pm->dt << std::endl;
        // std::cout << "seed_sn after " << seed_sn_ << std::endl;
        // std::cout << "random locations of supernovae generated:" << std::endl;
        // std::cout << "i_sn " << i_sn << std::endl;
        // std::cout << "xrand1 " << xrand_array[0] << std::endl;
        // std::cout << "xrand2 " << xrand_array[1] << std::endl;
        // std::cout << "xrand3 " << xrand_array[2] << std::endl;
        // std::cout << "i_sn " << i_sn << std::endl;
        // std::cout << "xcenter_sn_.h_view(0) " << xcenter_sn_.h_view(0) << std::endl;
        // std::cout << "xcenter_sn_.h_view(1) " << xcenter_sn_.h_view(1) << std::endl;
        // std::cout << "xcenter_sn_.h_view(2) " << xcenter_sn_.h_view(2) << std::endl;

        // psn_radti.seed_sn = seed_sn_;
        xcenter_sn_.template modify<HostMemSpace>();
        xcenter_sn_.template sync<DevExeSpace>();
        // std::cout << "random locations of supernovae generated" << std::endl;

        auto r_sn = psn_radti.r_sn;
        // std::cout << "beta " << beta << std::endl;
        auto m_sn = psn_radti.m_sn*beta;
        auto e_sn = psn_radti.e_sn*beta;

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
          // If xcenter_sn_\ +-rad > xmax or < xmin, then make use of periodic boundary conditions
          // to inject energy on the other side of the box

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
            // printf("m_sn = %.20f\n", m_sn);
            // printf("e_sn = %.20f\n", e_sn);
            // printf("i = %d\n", i);
            // printf("j = %d\n", j);
            // printf("k = %d\n", k);
            // printf("dmass_inj_per_cell = %.20f\n", dmass_inj_per_cell);
            // printf("deint_inj_per_cell = %.20f\n", deint_inj_per_cell);
            // Now update density and internal energy in the conservative variables
            
            u0(m,IDN,k,j,i) += dmass_inj_per_cell;
            u0(m,IEN,k,j,i) += deint_inj_per_cell;
          }
        });
      } // end loop over n_sn

      // For Momentum correction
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
        SingleC2P_IdealHyd(u, eos, w, dfloor_used, efloor_used, tfloor_used);
        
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
  const int nmkji = (pm->pmb_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  
  Real &rin = psn_radti.r_in;
  Real dr = psn_radti.mdot_dr;
  Real use_e = eos_data.use_e;
  Real heat_tceiling = psn_radti.heat_tceiling;
  Real radh = psn_radti.rad_heat;
  Real radpow = psn_radti.radpow_heat;
  Real gm1 = eos_data.gamma - 1.0;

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
  Real epsilon = psn_radti.epsilon;
  Real hnorm = epsilon * mdot * SQR(pmbp->punit->speed_of_light());

  if (global_variable::my_rank == 0 && pmbp->pmesh->ncycle % 10 == 0) {
    std::cout << " mdot=" << mdot << " hnorm=" << hnorm << std::endl;
  }

  par_for("add_mdot_heating", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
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

    Real gamma_heating = hnorm * pow(rad+radh, radpow);

    // Apply temperature ceiling
    Real dens = w0(m,IDN,k,j,i);
    Real eint = 1.0;
    if (use_e) {
      eint = w0(m,IEN,k,j,i);
    } else {
      eint = w0(m,ITM,k,j,i)*w0(m,IDN,k,j,i)/gm1;
    }

    if (gm1*(eint/dens+gamma_heating*bdt)>heat_tceiling) {
      gamma_heating = fmax((heat_tceiling/gm1-eint/dens)/bdt,0.0);
    }

    u0(m,IEN,k,j,i) += bdt * w0(m,IDN,k,j,i) * gamma_heating;
  });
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

  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;

  Real dtnew = std::numeric_limits<Real>::max();

  Real min_dens = std::numeric_limits<Real>::max();
  Real min_vtot = std::numeric_limits<Real>::max();
  Real min_temp = std::numeric_limits<Real>::max();
  Real min_eint = std::numeric_limits<Real>::max();
  Real max_dens = std::numeric_limits<Real>::min();
  Real max_vtot = std::numeric_limits<Real>::min();
  Real max_temp = std::numeric_limits<Real>::min();
  Real max_eint = std::numeric_limits<Real>::min();

  // find smallest (e/cooling_rate) in each cell
  Kokkos::parallel_reduce("cooling_newdt", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &min_dt, Real &min_d, Real &min_v, Real &min_t,
  Real &min_e, Real &max_d, Real &max_v, Real &max_t, Real &max_e) {
    // compute m,k,j,i indices of thread and call function
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    Real dx = fmin(fmin(size.d_view(m).dx1,size.d_view(m).dx2),size.d_view(m).dx3);

    // temperature in cgs unit
    Real temp = 1.0;
    Real eint = 1.0;
    if (use_e) {
      temp = w0(m,IEN,k,j,i)/w0(m,IDN,k,j,i)*gm1;
      eint = w0(m,IEN,k,j,i);
    } else {
      temp = w0(m,ITM,k,j,i);
      eint = w0(m,ITM,k,j,i)*w0(m,IDN,k,j,i)/gm1;
    }

    Real vtot = sqrt(SQR(w0(m,IVX,k,j,i))+SQR(w0(m,IVY,k,j,i))+SQR(w0(m,IVZ,k,j,i)));
    min_dt = fmin(dx/sqrt(gamma*temp), min_dt);
    min_d = fmin(w0(m,IDN,k,j,i), min_d);
    min_v = fmin(vtot,min_v);
    min_t = fmin(temp, min_t);
    min_e = fmin(eint, min_e);
    max_d = fmax(w0(m,IDN,k,j,i), max_d);
    max_v = fmax(vtot,max_v);
    max_t = fmax(temp, max_t);
    max_e = fmax(eint, max_e);
    
  }, Kokkos::Min<Real>(dtnew),
     Kokkos::Min<Real>(min_dens),
     Kokkos::Min<Real>(min_vtot),
     Kokkos::Min<Real>(min_temp),
     Kokkos::Min<Real>(min_eint),
     Kokkos::Max<Real>(max_dens),
     Kokkos::Max<Real>(max_vtot),
     Kokkos::Max<Real>(max_temp),
     Kokkos::Max<Real>(max_eint));
#if MPI_PARALLEL_ENABLED
  Real m_min[5] = {dtnew,min_dens,min_vtot,min_temp,min_eint};
  Real m_max[4] = {max_dens,max_vtot,max_temp,max_eint};
  Real gm_min[5];
  Real gm_max[4];
  //MPI_Allreduce(MPI_IN_PLACE, &dtnew, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(m_min, gm_min, 5, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(m_max, gm_max, 4, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  dtnew = gm_min[0];
  min_dens = gm_min[1];
  min_vtot = gm_min[2];
  min_temp = gm_min[3];
  min_eint = gm_min[4];
  max_dens = gm_max[0];
  max_vtot = gm_max[1];
  max_temp = gm_max[2];
  max_eint = gm_max[3];
#endif
  if (global_variable::my_rank == 0) {
    std::cout << " min_d=" << min_dens << " max_d=" << max_dens << std::endl
              << " min_v=" << min_vtot << " max_v=" << max_vtot << std::endl
              << " min_t=" << min_temp << " max_t=" << max_temp << std::endl
              << " min_e=" << min_eint << " max_e=" << max_eint << std::endl
              << " dt_cs=" << dtnew << std::endl;
  }
  return;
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
  Real &gamma = psn_radti.gamma;
  Real &grav = psn_radti.grav;
  Real &mbh = psn_radti.m_bh;
  Real &mstar = psn_radti.m_star;
  Real &rstar = psn_radti.r_star;
  Real &mdm = psn_radti.m_dm;
  Real &rdm = psn_radti.r_dm;
  Real &k0 = psn_radti.k0_entry;
  Real &xi = psn_radti.xi_entry;
  Real &radentry = psn_radti.rad_entry;
  Real r = x*radentry;

  Real accel = radentry*Acceleration(r,mbh,mstar,rstar,mdm,rdm,grav);
  Real grad = (2.0*pow(rho,2.0-gamma)*accel/k0-rho*xi*pow(x,xi-1.0))
              /((1+pow(x,xi))*gamma);
  //std::cout << "rho:" << rho << " gamma:" << gamma << " xi:" << xi << std::endl;
  //std::cout << "x:" << x << " accel:" << accel << " grad:" << grad << std::endl;

  return grad;
}

//-----------------------------------------------------------------------------------------
//! \fn SolveDens()
//! \brief calculates the profile of the density
void SolveDens(DualArray1D<Real> &d_arr) {
  int lntot = NLEN_DENS_ARRAY;
  int linner = lntot/2, louter = lntot/2-1;
  Real logh = 0.005;
  Real x,h,dentry;
  Real &densentry = psn_radti.dens_entry;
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

} // namespace pgen_sn_radti
