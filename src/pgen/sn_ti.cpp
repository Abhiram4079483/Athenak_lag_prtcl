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

#include "turb_init.hpp"

namespace {
struct pgen_sn_ti {
  int ndiag;
  Real t_cold;          // temperature cutoff for defining cold phase gas
  Real t_warm;          // temperature cutoff for defining hot phase gas
  Real t_hot;           // temperature cutoff for defining hot phase gas
  bool cool_subc;       // toggle cooling subcycling on/off
  Real hrate_sn;        // heating rate by supernovae
  Real hrate_euv;       // heating rate by extragalactic UV background
  Real e_sn;            // energy injected by a supernova
  Real m_sn;            // mass injected by a supernova
  Real r_sn;            // radius of injection by a single supernova
  int64_t seed_sn;      // seed for obtaining injection point of supernova
  int64_t seed_poisson; // seed for generating no of supernova using poisson distribution 
};
  pgen_sn_ti psn_ti;

void AddUserSrcs(Mesh *pm, const Real bdt);
void Diagnostic(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
                const DvceArray5D<Real> &w0, const EOS_Data &eos_data);
void AddISMCooling(Mesh *pm, const Real bdt, DvceArray5D<Real> &u0,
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
  Real temp_cgs = pin->GetOrAddReal("problem","temp",1.0);
  Real temp = temp_cgs/pmbp->punit->temperature_cgs();
  psn_ti.t_cold = pin->GetOrAddReal("problem","t_cold",2.58);
  psn_ti.t_warm = pin->GetOrAddReal("problem","t_warm",71.0);
  psn_ti.t_hot = pin->GetOrAddReal("problem","t_hot",2.81e2);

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
  psn_ti.e_sn = e_sn_cgs/pmbp->punit->energy_cgs();
  psn_ti.m_sn = pmbp->punit->msun()*m_sn_sol;
  psn_ti.r_sn = pmbp->punit->pc()*r_sn_pc;
  // scan the seeds from the .athinput file
  psn_ti.seed_poisson = pin->GetOrAddInteger("problem","seed_poisson",-1);
  psn_ti.seed_sn = pin->GetOrAddInteger("problem","seed_sn",-10);

  Real cs_iso = std::sqrt(temp);


  // Initialize Hydro variables -------------------------------
  if (pmbp->phydro != nullptr) {
    auto &u0 = pmbp->phydro->u0;
    EOS_Data &eos = pmbp->phydro->peos->eos_data;
    Real gm1 = eos.gamma - 1.0;
    Real pgas_0 = rho_0*cs_iso*cs_iso;
    Real cs = std::sqrt(eos.gamma*pgas_0/rho_0);
    int &nhydro = pmbp->phydro->nhydro;
    int &nscalars = pmbp->phydro->nscalars;

    // Print info
    if (global_variable::my_rank == 0) {
      std::cout << "============== Check Initialization ===============" << std::endl;
      std::cout << "  rho_0 (code) = " << rho_0 << std::endl;
      std::cout << "  sound speed (code) = " << cs << std::endl;
      std::cout << "  temperature (code) = " << SQR(cs_iso) << std::endl;
      std::cout << "  mu = " << pmbp->punit->mu() << std::endl;
      std::cout << "  temperature (c.g.s) = " << temp_cgs << std::endl;
      std::cout << "  cooling function (c.g.s) = " << ISMCoolFn(temp_cgs) << std::endl;
      //std::cout << "  turb_init = " << turb_init << std::endl;
    }
    // End print info

    if (restart) return;

    // Set initial conditions
    par_for("pgen_sn_ti", DevExeSpace(),0,nmb1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      u0(m,IDN,k,j,i) = rho_0;
      u0(m,IM1,k,j,i) = 0.0;
      u0(m,IM2,k,j,i) = 0.0;
      u0(m,IM3,k,j,i) = 0.0;
      if (eos.is_ideal) {
        u0(m,IEN,k,j,i) = pgas_0/gm1;
      }
      // add passive scalars
      for (int n=nhydro; n<(nhydro+nscalars); ++n) {
        u0(m,n,k,j,i) = 0.0;
      }
    });


    // Calculate net cooling rate and then the heating;
    // TODO(@rajsekhar96): 
    // store the heating rate in the restart file - so that we can calculate 

    // Now we calculate the total initial cooling rate and set the heating rate accordingly
    Real use_e = eos.use_e;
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
    std::cout << "Now calculating total initial cooling rate" << std::endl;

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
      // temperature in cgs unit
      Real temp = 1.0;
      if (use_e) {
        temp = temp_unit*u0(m,IEN,k,j,i)/u0(m,IDN,k,j,i)*gm1;
      } else {
        temp = temp_unit*u0(m,ITM,k,j,i);
      }

      Real lambda_cooling = ISMCoolFn(temp)/cooling_unit;
      Real gamma_heating = heating_rate/heating_unit;
      Real dvol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

      totcoolrate_ += dvol * u0(m,IDN,k,j,i) *
                      (u0(m,IDN,k,j,i) * lambda_cooling - gamma_heating);
    }, Kokkos::Sum<Real>(totcoolrate));
 
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &totcoolrate, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif 
    psn_ti.hrate_sn = hc_ratio * totcoolrate;
  }
  // TODO(@rajsekhar96) Add option to scan and store random number seeds for SN injection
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
      temp = w0(m,IEN,k,j,i)/w0(m,IDN,k,j,i)*gm1;
      eint = w0(m,IEN,k,j,i);
    } else {
      temp = w0(m,ITM,k,j,i);
      eint = w0(m,ITM,k,j,i)*w0(m,IDN,k,j,i)/gm1;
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
  Kokkos::parallel_reduce("diagnostic", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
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
    std::cout << " min_d=" << min_dens << " max_d=" << max_dens << std::endl
              << " min_v=" << min_vtot << " max_v=" << max_vtot << std::endl
              << " min_t=" << min_temp << " max_t=" << max_temp << std::endl
              << " min_e=" << min_eint << " max_e=" << max_eint << std::endl
              << " dt_temp=" << dtnew   << " dt_hyd=" << dt_hyd << std::endl
              << " dt_cond=" << dt_cond << " dt_src=" << dt_src << std::endl;
  }
  return;
}


//----------------------------------------------------------------------------------------
//! \fn UserHistOutput
//! \brief Sets user-defined history output

void UserHistOutput(HistoryData *pdata, Mesh *pm) {
  int n0 = pdata->nhist;
  int nuser = 9;
  pdata->nhist += nuser;
  pdata->label[n0+0] = "E-int";
  pdata->label[n0+1] = "Vcnm ";
  pdata->label[n0+2] = "Vunm ";
  pdata->label[n0+3] = "Vwnm ";
  pdata->label[n0+4] = "Vhot ";
  pdata->label[n0+5] = "Mcnm ";
  pdata->label[n0+6] = "Munm ";
  pdata->label[n0+7] = "Vwnm ";
  pdata->label[n0+8] = "Mhot ";
  //pdata->label[n0+1] = "Mdot ";
  EOS_Data &eos = pm->pmb_pack->phydro->peos->eos_data;
  Real use_e = eos.use_e;
  Real gm1 = eos.gamma - 1.0;
  Real t_cold = psn_ti.t_cold;
  Real t_warm = psn_ti.t_warm;
  Real t_hot = psn_ti.t_hot;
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

    Real dv_cnm  = (temp<t_cold)? vol : 0.0;
    Real dv_unm  = (temp>=t_cold && temp<t_warm)? vol : 0.0;
    Real dv_wnm  = (temp>=t_warm && temp<t_hot)? vol : 0.0;
    Real dv_hot  = (temp>=t_hot)? vol : 0.0;
    Real dm_cnm = dv_cnm*dens;
    Real dm_unm = dv_unm*dens;
    Real dm_wnm = dv_wnm*dens;
    Real dm_hot  = dv_hot*dens;

    // Hydro conserved variables:
    array_sum::GlobalSum hvars;
    hvars.the_array[0] = eint*vol;
    hvars.the_array[1] = dv_cnm;
    hvars.the_array[2] = dv_unm;
    hvars.the_array[3] = dv_wnm;
    hvars.the_array[4] = dv_hot;
    hvars.the_array[5] = dm_cnm;
    hvars.the_array[6] = dm_unm;
    hvars.the_array[7] = dm_wnm;
    hvars.the_array[8] = dm_hot;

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
  int is = indcs.is, ie = indcs.ie, nx1 = indcs.nx1;
  int js = indcs.js, je = indcs.je, nx2 = indcs.nx2;
  int ks = indcs.ks, ke = indcs.ke, nx3 = indcs.nx3;

  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  //The next few lines are similar to the blast wave problem generator
  DualArray1D<Real> x1center_sn;   // array for x1-center of supernovae
  DualArray1D<Real> x2center_sn;   // array for x2-center of supernovae
  DualArray1D<Real> x3center_sn;   // array for x3-center of supernovae
  
  // Expected number of supernovae - to use as lambda for Poisson distribution
  Real expmean_n_sn = psn_ti.hrate_sn/psn_ti.e_sn * bdt;

  // parameters of injecting
  int n_sn = 0;
  // Generate this from a Poisson distribution in final implementation
  // This should be a global variable
  // Let this be 1 for now only at the first time step
  if (pm->ncycle==10) n_sn = 1; 
  else n_sn = 0;

  // std::cout << "n_sn = " << n_sn << std::endl;

  if(n_sn>0){
    // Allocate memory to xcenter_sn_
    Kokkos::realloc(x1center_sn, n_sn);
    Kokkos::realloc(x2center_sn, n_sn);
    Kokkos::realloc(x3center_sn, n_sn);

    // edited till here @rajsekhar96 3 Oct 2022
    // first generate co-ordinates for each supernova to be injected

    // Initialise the location of SN injection points
    // initialize force to zero
    int &nmb = pmy_pack->nmb_thispack;
    // auto xcenter_sn_ = xcenter_sn;

    // We shall generate the x1, x2 and x3 center of the supernovae using 
    // the uniform random number generator 

    Real lxmax1 = pmy_pack->pmesh->mesh_size.x1max;
    Real lxmin1 = pmy_pack->pmesh->mesh_size.x1min;
    Real lxmax2 = pmy_pack->pmesh->mesh_size.x2max;
    Real lxmin2 = pmy_pack->pmesh->mesh_size.x2min;
    Real lxmax3 = pmy_pack->pmesh->mesh_size.x3max;
    Real lxmin3 = pmy_pack->pmesh->mesh_size.x3min;
    // std::cout << "SNheating lx min and max arrays initialized" << std::endl;

    int64_t seed_sn_ = psn_ti.seed_sn;
    auto x1center_sn_ = x1center_sn;
    auto x2center_sn_ = x2center_sn;
    auto x3center_sn_ = x3center_sn;

    for(int i_sn = 0; i_sn < n_sn; i_sn ++)
    {
      Real xrand_array[3];
      if (global_variable::my_rank == 0){
        for (int dirn = 0; dirn < 3; dirn++){
          xrand_array[dirn] = Ran2((int64_t*)&seed_sn_);
          xrand_array[dirn] = 0.0; // This is just for the test case
        }
      }
#if MPI_PARALLEL_ENABLED
      MPI_Bcast(xrand_array, 3, MPI_ATHENA_REAL, 0, MPI_COMM_WORLD);
#endif
      x1center_sn_.h_view(i_sn) = xrand_array[0]*(lxmax1-lxmin1)+lxmin1;
      x2center_sn_.h_view(i_sn) = xrand_array[1]*(lxmax2-lxmin2)+lxmin2;
      x3center_sn_.h_view(i_sn) = xrand_array[2]*(lxmax3-lxmin3)+lxmin3;
      // std::cout << "random locations of supernovae generated:" << std::endl;
      // std::cout << "n_sn " << n_sn << std::endl;
      // std::cout << "i_sn " << i_sn << std::endl;
      // std::cout << "xrand1 " << xrand_array[0] << std::endl;
      // std::cout << "xrand2 " << xrand_array[1] << std::endl;
      // std::cout << "xrand3 " << xrand_array[2] << std::endl;
      // std::cout << "x1center_sn_.h_view(i_sn) " << x1center_sn_.h_view(i_sn) << std::endl;
      // std::cout << "x2center_sn_.h_view(i_sn) " << x2center_sn_.h_view(i_sn) << std::endl;
      // std::cout << "x3center_sn_.h_view(i_sn) " << x3center_sn_.h_view(i_sn) << std::endl;
    }

    psn_ti.seed_sn = seed_sn_;
    x1center_sn_.template modify<HostMemSpace>();
    x2center_sn_.template modify<HostMemSpace>();
    x3center_sn_.template modify<HostMemSpace>();
    x1center_sn_.template sync<DevExeSpace>();
    x2center_sn_.template sync<DevExeSpace>();
    x3center_sn_.template sync<DevExeSpace>();
    // std::cout << "random locations of supernovae generated" << std::endl;

    auto &size = pmy_pack->pmb->mb_size;
    auto r_sn = psn_ti.r_sn;
    auto m_sn = psn_ti.m_sn;
    auto e_sn = psn_ti.e_sn;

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
      for (int i_sn=0; i_sn<n_sn; i_sn++){
        Real rad = std::sqrt(SQR(x1v-x1center_sn_.d_view(i_sn)) + 
        SQR(x2v-x2center_sn_.d_view(i_sn)) + SQR(x3v-x3center_sn_.d_view(i_sn)));
        if(rad<r_sn) totvol_ = totvol_+dvol;
      }

    }, Kokkos::Sum<Real>(totvol));

  #if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &totvol, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  #endif

    // auto dvol_ = size.d_view(0).dx1*size.d_view(0).dx2*size.d_view(0).dx3;
    std::cout << "totvol = " << totvol << std::endl;
    std::cout << "dmass_inj = " << m_sn/128./128./128. * (n_sn/totvol)<<std::endl;
    std::cout << "deint_inj = " << e_sn/128./128./128. * (n_sn/totvol)<<std::endl;

    par_for("sn_inj_rad",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,0,n_sn-1,
    KOKKOS_LAMBDA(int m,int k,int j,int i, int i_sn) {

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
      Real rad = std::sqrt(
      SQR(x1v-x1center_sn_.d_view(i_sn)) + 
      SQR(x2v-x2center_sn_.d_view(i_sn)) + 
      SQR(x3v-x3center_sn_.d_view(i_sn)));

      if(rad<r_sn) {
        Real dmass_inj = m_sn * dvol * (n_sn/totvol);
        Real deint_inj = e_sn * dvol * (n_sn/totvol);
        printf("m_sn = %.20f\n", m_sn);
        printf("e_sn = %.20f\n", e_sn);
        printf("dmass_inj = %.20f\n", dmass_inj);
        printf("deint_inj = %.20f\n", deint_inj);

        // Now update density and internal energy in the conservative variables
        
        u0(m,IDN,k,j,i) += dmass_inj;
        u0(m,IEN,k,j,i) += deint_inj;
      }
    });

  }
  return;
}

} //namespace