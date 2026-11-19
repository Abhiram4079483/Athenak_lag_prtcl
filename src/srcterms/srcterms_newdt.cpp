//========================================================================================  // NOLINT(whitespace/line_length)
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================  // NOLINT(whitespace/line_length)
//! \file srcterms_newdt.cpp
//! \brief function to compute timestep for source terms across all MeshBlock(s) in a
//! MeshBlockPack

#include <float.h>

#include <cstdint>

#include <limits>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "ismcooling.hpp"
#include "srcterms.hpp"
#include "turb_driver.hpp"
#include "units/units.hpp"

//----------------------------------------------------------------------------------------  // NOLINT(whitespace/line_length)
//! \fn void SourceTerms::NewTimeStep()
//! \brief Compute new timestep for source terms.

void SourceTerms::NewTimeStep(const DvceArray5D<Real> &w0, const EOS_Data &eos_data) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  dtnew = static_cast<Real>(std::numeric_limits<float>::max());

  // Exact (Townsend) integration is stable for any dt, so cooling limits the timestep
  // only if cooling_dtfac > 0: then dt <= cooling_dtfac * min(t_cool). Cells at (or
  // within 1% of) the energy floor are skipped, they cannot cool further.
  if (ism_cooling && cool_townsend) {
    if (cool_dtfac > 0.0) {
      Real gm1 = eos_data.gamma - 1.0;
      Real pfloor = eos_data.pfloor;
      Real tfloor_code = eos_data.tfloor;
      Real heating_rate = hrate;
      Real temp_unit = pmy_pack->punit->temperature_cgs();
      Real n_unit = CoolingNumberUnit();
      Real cooling_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                          / n_unit/n_unit;
      Real heating_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                          / n_unit;
      auto ct = ctab;
      Real tmin = dtnew;
      Kokkos::parallel_reduce("srcterms_townsend_newdt",
                              Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
      KOKKOS_LAMBDA(const int &idx, Real &min_dt) {
        int m = (idx)/nkji;
        int k = (idx - m*nkji)/nji;
        int j = (idx - m*nkji - k*nji)/nx1;
        int i = (idx - m*nkji - k*nji - j*nx1) + is;
        k += ks;
        j += js;
        Real rho = w0(m,IDN,k,j,i);
        Real eint = w0(m,IEN,k,j,i);
        Real efl = fmax(pfloor, rho*tfloor_code)/gm1;
        if (eint > 1.01*efl) {
          Real temp = temp_unit*gm1*eint/rho;
          Real net = FLT_MIN + fabs(rho*(rho*CoolLambdaTab(ct, temp)/cooling_unit
                                         - heating_rate/heating_unit));
          min_dt = fmin(eint/net, min_dt);
        }
      }, Kokkos::Min<Real>(tmin));
      // Mesh::NewTimeStep multiplies dtnew by the CFL number, so divide it out here
      dtnew = fmin(dtnew, cool_dtfac*tmin/(pmy_pack->pmesh->cfl_no));
    }
  } else if (ism_cooling) {
    Real use_e = eos_data.use_e;
    Real gamma = eos_data.gamma;
    Real gm1 = gamma - 1.0;
    Real heating_rate = hrate;
    Real temp_unit = pmy_pack->punit->temperature_cgs();
    Real tfloor = eos_data.tfloor*temp_unit;
    // n = rho/(mu m_u) (legacy) or n_H = X rho/m_H (cooling_norm = nh2 or ne_nh)
    Real n_unit = CoolingNumberUnit();
    Real cooling_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                        / n_unit/n_unit;
    Real heating_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                        / n_unit;
    const bool use_tab = cool_gs07;
    auto ct = ctab;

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

      Real lambda_cooling = (use_tab ? CoolLambdaTab(ct, temp) : ISMCoolFn(temp, tfloor))
                            /cooling_unit;
      Real gamma_heating = heating_rate/heating_unit;

      // add a tiny number
      Real cooling_heating = FLT_MIN + fabs(w0(m,IDN,k,j,i) *
                             (w0(m,IDN,k,j,i) * lambda_cooling - gamma_heating));

      min_dt = fmin((eint/cooling_heating), min_dt);
    }, Kokkos::Min<Real>(dtnew));
  }

  if (rel_cooling) {
    Real use_e = eos_data.use_e;
    Real gamma = eos_data.gamma;
    Real gm1 = gamma - 1.0;
    Real cooling_rate = crate_rel;
    Real cooling_power = cpower_rel;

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
        temp = w0(m,IEN,k,j,i)/w0(m,IDN,k,j,i)*gm1;
        eint = w0(m,IEN,k,j,i);
      } else {
        temp = w0(m,ITM,k,j,i);
        eint = w0(m,ITM,k,j,i)*w0(m,IDN,k,j,i)/gm1;
      }

      auto &ux = w0(m, IVX, k, j, i);
      auto &uy = w0(m, IVY, k, j, i);
      auto &uz = w0(m, IVZ, k, j, i);

      auto ut = 1. + ux * ux + uy * uy + uz * uz;
      ut = sqrt(ut);

      // The following should be approximately correct
      // add a tiny number
      Real cooling_heating = FLT_MIN + fabs(w0(m,IDN,k,j,i) * ut *
                             pow(temp*cooling_rate, cooling_power));

      min_dt = fmin((eint/cooling_heating), min_dt);
    }, Kokkos::Min<Real>(dtnew));
  }

  // For turbulence driver
  // we make sure that the code time is within dt_turb_thresh of an integer multiple of dt_turb_update  // NOLINT(whitespace/line_length)
  if(pmy_pack->pturb != nullptr) {
    Real current_time = pmy_pack->pmesh->time;
    Real dt_turb_update = pmy_pack->pturb->dt_turb_update;
    Real dt_turb_thresh = pmy_pack->pturb->dt_turb_thresh;

    int64_t n_turb_updates_yet = static_cast<int64_t>(current_time/dt_turb_update);
    Real next_update_time = dt_turb_update*static_cast<Real>(n_turb_updates_yet+1);
    Real dtnew_turb = fmax(dt_turb_thresh,fmin(dt_turb_update, next_update_time-current_time));  // NOLINT(whitespace/line_length)
    dtnew = fmin(dtnew,dtnew_turb);
  }

  return;
}
