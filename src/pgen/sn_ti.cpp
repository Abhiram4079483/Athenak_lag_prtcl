//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file sn_ti.cpp
//! \brief Problem generator for supernovae injection and thermal instability
//! - written by Rajsekhar Mohapatra 2022

#include <algorithm>
#include <cmath>
#include <sstream>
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

namespace {
struct pgen_sn_ti {
  int ndiag;
  Real T_cold;          // temperature cutoff for defining cold phase gas
  Real T_warm;          // temperature cutoff for defining hot phase gas
  Real T_hot;           // temperature cutoff for defining hot phase gas
  bool cool_subc;       // toggle cooling subcycling on/off
  bool use_temp_ceiling;       // toggle temperature ceiling on/off
  Real T_ceiling;       // maximum allowed temperature in the system
  // bool use_dens_ceiling;       // toggle density ceiling for cooling on/off
  // Real dens_ceiling        // switch off cooling for when density exceeds this value
  Real hrate_sn;        // heating rate by supernovae
  Real hrate_euv;       // heating rate by extragalactic UV background
  Real e_sn;            // energy injected by a supernova
  Real m_sn;            // mass injected by a supernova
  Real r_sn;            // radius of injection by a single supernova
  int  max_n_sn;          // maximum number of supernovae allowed in a single time step
  // int64_t seed_sn;      // seed for obtaining injection point of supernova
  // int64_t seed_poisson; // seed for generating no of supernova using poisson distribution 
};
  pgen_sn_ti psn_ti;

void AddUserSrcs(Mesh *pm, const Real bdt);
void Diagnostic(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddISMCooling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void ApplyTempCeiling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                   const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddSNHeating(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0);
void UserHistOutput(HistoryData *pdata, Mesh *pm);
void LoadData(Mesh *pm, ParameterInput *pin);
} // namespace

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//! \brief Problem Generator for nonlinear thermal instability

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_srcs_func = AddUserSrcs;
  user_hist_func = UserHistOutput;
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

  // Get temperature in Kelvin
  Real temp_cgs = pin->GetOrAddReal("problem","temp",3e6);
  Real temp_0 = temp_cgs/pmbp->punit->temperature_cgs();
  psn_ti.T_cold = pin->GetOrAddReal("problem","temp_cold",2.58)/pmbp->punit->temperature_cgs();
  psn_ti.T_warm = pin->GetOrAddReal("problem","temp_warm",71.0)/pmbp->punit->temperature_cgs();
  psn_ti.T_hot = pin->GetOrAddReal("problem","temp_hot",2.81e2)/pmbp->punit->temperature_cgs();

  psn_ti.use_temp_ceiling = pin->GetOrAddBoolean("problem","use_temp_ceiling", false);
  if (psn_ti.use_temp_ceiling) psn_ti.T_ceiling = pin->GetOrAddReal("problem","temp_ceiling", 1e9)/pmbp->punit->temperature_cgs();
  psn_ti.cool_subc = pin->GetOrAddBoolean("problem","cool_subc",false);
  psn_ti.ndiag = pin->GetOrAddInteger("problem","ndiag",-1);

  Real number_density = pin->GetOrAddReal("problem", "n0", 0.1);
  Real rho_0 = number_density*pmbp->punit->mu()*
               pmbp->punit->atomic_mass_unit_cgs/pmbp->punit->density_cgs();
  Real hc_ratio = pin->GetOrAddReal("problem","hc_ratio", 1.02);
  // in .athinput file e_sn is in units of ergs and m_sn is in unit of solar masses
  Real e_sn_cgs = pin->GetOrAddReal("problem","e_sn", 1.0e51);
  Real m_sn_sol = pin->GetOrAddReal("problem","m_sn", 1.0);
  // Maybe better to calculate r_sn from primitive variables
  Real r_sn_pc = pin->GetOrAddReal("problem","r_sn", 24.4); // in pc 
  // default value is from Miao Li's fiducial run
  // Now convert into code units
  psn_ti.e_sn = e_sn_cgs*pmbp->punit->erg();
  psn_ti.m_sn = m_sn_sol*pmbp->punit->msun();
  psn_ti.r_sn = r_sn_pc*pmbp->punit->pc();
  psn_ti.max_n_sn = pin->GetOrAddInteger("problem","max_n_sn",800);
  // scan the seeds from the .athinput file
  // psn_ti.seed_poisson = pin->GetOrAddInteger("problem","seed_poisson",-1);
  // psn_ti.seed_sn = pin->GetOrAddInteger("problem","seed_sn",-10);

  Real pres_0 = number_density*pmbp->punit->k_boltzmann_cgs*temp_cgs/pmbp->punit->pressure_cgs();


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
    psn_ti.hrate_euv = pin->GetReal("problem","hrate");
    Real heating_rate = psn_ti.hrate_euv;
    Real temp_unit = pmbp->punit->temperature_cgs();
    Real n_unit = pmbp->punit->density_cgs()/pmbp->punit->mu()
                  /pmbp->punit->atomic_mass_unit_cgs;
    Real cooling_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()
                        /n_unit/n_unit;
    Real heating_unit = pmbp->punit->pressure_cgs()/pmbp->punit->time_cgs()/n_unit;

    auto &size = pmbp->pmb->mb_size;

    Real totcoolrate = 0.0;
    if (global_variable::my_rank == 0) std::cout << "Now calculating total initial cooling rate" << std::endl;

    // Now calculate total cooling rate using a global sum
    Kokkos::parallel_reduce("PgenTotCoolRate", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &totcoolrate_) {
      // compute n,k,j,i indices of thread
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;

      //use temperature in cgs unit
      Real lambda_cooling = ISMCoolFn(temp_cgs)/cooling_unit;
      Real gamma_heating = heating_rate/heating_unit;
      Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

      totcoolrate_ += dvol * rho_0 * (rho_0 * lambda_cooling - gamma_heating);
    }, Kokkos::Sum<Real>(totcoolrate));
 
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &totcoolrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif 
    psn_ti.hrate_sn = hc_ratio * totcoolrate;
    if (global_variable::my_rank == 0) std::cout << "cooling rate = " << totcoolrate << ", heating rate = " << psn_ti.hrate_sn << std::endl;
  // TODO(@rajsekhar96) Add option to scan and store random number seeds for SN injection
    if (restart) return;


    // Set initial conditions
    par_for("pgen_sn_ti", DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {

      // Real &x2min = size.d_view(m).x2min;
      // Real &x2max = size.d_view(m).x2max;
      // Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
      // u0(m,IDN,k,j,i) = rho_0*(x2v+0.6);
      u0(m,IDN,k,j,i) = rho_0;
      u0(m,IM1,k,j,i) = 0.0;
      u0(m,IM2,k,j,i) = 0.0;
      u0(m,IM3,k,j,i) = 0.0;
      if (eos.is_ideal) {
        u0(m,IEN,k,j,i) = pres_0/gm1;
      }
      // add passive scalars
      for (int n=nhydro; n<(nhydro+nscalars); ++n) {
        u0(m,n,k,j,i) = 0.0;
      }
    });
  }

  return;
}

namespace {

//----------------------------------------------------------------------------------------
//! \fn void AddUserSrcs()
//! \brief Add User Source Terms
// NOTE source terms must all be computed using primitive (w0) and NOT conserved (u0) vars
void AddUserSrcs(Mesh *pm, const Real bdt) {

  DvceArray5D<Real> &u0 = pm->pmb_pack->phydro->u0;
  const DvceArray5D<Real> &w0 = pm->pmb_pack->phydro->w0;
  const EOS_Data &eos_data = pm->pmb_pack->phydro->peos->eos_data;
  if (psn_ti.ndiag>0 && pm->ncycle % psn_ti.ndiag == 0) {
    // std::cout << "Now adding user diagnostics" << std::endl;
    Diagnostic(pm,bdt,u0,w0,eos_data);
  }
  if (psn_ti.cool_subc) {
    //std::cout << "AddISMCooling" << std::endl;
    AddISMCooling(pm,bdt,u0,w0,eos_data);
  }
  if (psn_ti.use_temp_ceiling) ApplyTempCeiling(pm,bdt,u0,w0,eos_data);
  AddSNHeating(pm,bdt,u0);
  // std::cout << "User srcs added" << std::endl;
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
  Real beta = bdt/pm->dt;
  Real cfl_no = pm->cfl_no;
  auto &eos = eos_data;
  Real use_e = eos_data.use_e;
  Real gamma = eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real heating_rate = psn_ti.hrate_euv;
  Real temp_unit = pmy_pack->punit->temperature_cgs();
  Real n_unit = pmy_pack->punit->density_cgs()/pmy_pack->punit->mu()
                /pmy_pack->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                      /n_unit/n_unit;
  Real heating_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()/n_unit;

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
      Real lambda_cooling = ISMCoolFn(temp*temp_unit)/cooling_unit;
      Real cooling_heating =  dens * (dens * lambda_cooling - gamma_heating);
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
    if (psn_ti.ndiag>0 && pm->ncycle % psn_ti.ndiag == 0) {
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
  Real T_ceiling_ = psn_ti.T_ceiling;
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
    if (psn_ti.ndiag>0 && pm->ncycle % psn_ti.ndiag == 0) {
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
  Real dt_hyd  = pmbp->phydro->dtnew;
  Real dt_cond = pmbp->phydro->pcond->dtnew;
  Real dt_src  = pmbp->phydro->psrc->dtnew;
#if MPI_PARALLEL_ENABLED
  Real m_min[8] = {dtnew,min_dens,min_vtot,min_temp,min_eint,dt_hyd,dt_cond,dt_src};
  Real m_max[4] = {max_dens,max_vtot,max_temp,max_eint};
  Real gm_min[8];
  Real gm_max[4];
  //MPI_Allreduce(MPI_IN_PLACE, &dtnew, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(m_min, gm_min, 8, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(m_max, gm_max, 4, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &tot_mass, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &tot_eint, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &totcoolrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  dtnew = gm_min[0];
  min_dens = gm_min[1];
  min_vtot = gm_min[2];
  min_temp = gm_min[3];
  min_eint = gm_min[4];
  dt_hyd   = gm_min[5];
  dt_cond  = gm_min[6];
  dt_src   = gm_min[7];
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
              << " inst_hc_ratio=" << psn_ti.hrate_sn/(totcoolrate+std::numeric_limits<Real>::min()) << std::endl;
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
  // capture class variabels for kernel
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

  // Calculate SN heating rate
  Real expmean_n_sn = psn_ti.hrate_sn/psn_ti.e_sn * pm->dt;
  int64_t seed_sn_ = -pm->ncycle-1;
  std::default_random_engine generator;
  generator.seed(seed_sn_);
  std::poisson_distribution<int> distribution(expmean_n_sn); 
  int n_sn = fmin(distribution(generator), psn_ti.max_n_sn);
  Real heating_rate=n_sn*psn_ti.e_sn/pm->dt;

  // For calculating the cooling rate
  Real temp_unit = pm->pmb_pack->punit->temperature_cgs();
  Real n_unit = pm->pmb_pack->punit->density_cgs()/pm->pmb_pack->punit->mu()
                /pm->pmb_pack->punit->atomic_mass_unit_cgs;
  Real cooling_unit = pm->pmb_pack->punit->pressure_cgs()/pm->pmb_pack->punit->time_cgs()
                      /n_unit/n_unit;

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
    Real cooling_rate =  dens * dens * lambda_cooling;


    // Hydro conserved variables:
    array_sum::GlobalSum hvars;
    hvars.the_array[0] = eint*vol;
    hvars.the_array[1] = cooling_rate*vol;
    // The calculation below assumes that totvol=1.0 in code units
    hvars.the_array[2]= heating_rate*vol;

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

  // If we are using RK3 or similar methods, then we only  inject a 
  // betation of the mass or energy in the sub-time steps.
  Real beta = bdt/pm->dt;

  //The next few lines are similar to the blast wave problem generator
  DualArray1D<Real> xcenter_sn;   // array for x-center of supernovae
  // Allocate memory to xcenter_sn_
  Kokkos::realloc(xcenter_sn, 3);
  
  // Expected number of supernovae - to use as lambda for Poisson distribution
  Real expmean_n_sn = psn_ti.hrate_sn/psn_ti.e_sn * pm->dt;
  int64_t seed_sn_ = -pm->ncycle-1;
  std::default_random_engine generator;
  generator.seed(seed_sn_);
  std::poisson_distribution<int> distribution(expmean_n_sn); 
  
  int n_sn = fmin(distribution(generator), psn_ti.max_n_sn);
  // Real dt_src  = pmy_pack->phydro->psrc->dtnew;
  // Real dt_n_sn = std::numeric_limits<Real>::max();
  // if(n_sn==psn_ti.max_n_sn){
  //   dt_n_sn = 0.5*psn_ti.max_n_sn*psn_ti.e_sn/psn_ti.hrate_sn;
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

    // if(global_variable::my_rank == 0 && bdt==pm->dt) std::cout << "n_sn " << n_sn << " exp sn rate " << psn_ti.hrate_sn/psn_ti.e_sn << " expmean_n_sn in this time step " << expmean_n_sn << std::endl;
    if(global_variable::my_rank == 0 && bdt==pm->dt) std::cout << "n_sn " << n_sn << std::endl;
    // if(bdt==pm->dt) std::cout << "Memory allocated to SN locations." << std::endl;

    // edited till here @rajsekhar96 3 Oct 2022
    // first generate co-ordinates for each supernova to be injected

    // Initialise the location of SN injection points

    // We shall generate the x1, x2 and x3 center of the supernovae using 
    // the uniform random number generator 

    Real lxmax1 = pm->mesh_size.x1max;
    Real lxmin1 = pm->mesh_size.x1min;
    Real lxmax2 = pm->mesh_size.x2max;
    Real lxmin2 = pm->mesh_size.x2min;
    Real lxmax3 = pm->mesh_size.x3max;
    Real lxmin3 = pm->mesh_size.x3min;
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
      xcenter_sn_.h_view(2) = xrand_array[2]*(lxmax3-lxmin3)+lxmin3;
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

      // psn_ti.seed_sn = seed_sn_;
      xcenter_sn_.template modify<HostMemSpace>();
      xcenter_sn_.template sync<DevExeSpace>();
      // std::cout << "random locations of supernovae generated" << std::endl;

      auto r_sn = psn_ti.r_sn;
      // std::cout << "beta " << beta << std::endl;
      auto m_sn = psn_ti.m_sn*beta;
      auto e_sn = psn_ti.e_sn*beta;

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
      u0(m,IM3,k,j,i) -= velz_corr*u0(m,IDN,k,j,i)*vol;

      // if(m==0 && i==is && j==js && k==ks) printf("velx_corr = %.20f, vely_corr = %.20f, velz_corr = %.20f\n", velx_corr, vely_corr, velz_corr);
    });
  } // end if n_sn>0

  return;
}

} //namespace