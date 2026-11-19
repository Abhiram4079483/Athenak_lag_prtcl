//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file srcterms_cooling.cpp
//! \brief Options for optically thin ISM cooling, the tabulated Gnat & Sternberg (2007)
//! cooling curve, and the exact integration scheme of Townsend (2009).
//!
//! Input parameters (block <hydro_srcterms> or <mhd_srcterms>, with ism_cooling = true):
//!
//!   hrate              heating rate per particle [erg/s] (as before)
//!   cooling_curve      schure (default): legacy ISMCoolFn of ismcooling.hpp (SPEX curve of
//!                        Schure+09, KI02 near 1e4 K, Lambda = 0 below 1.01e4 K and above
//!                        0.95e7 K), integrated explicitly in the RK stages. With the
//!                        default cooling_norm = n2 the result is identical to before.
//!                      gs07: CIE curve of Gnat & Sternberg (2007) for 1e4 <= T <= 1e8 K
//!                        (extrapolated with the last power law above 1e8 K), optionally
//!                        Koyama & Inutsuka (2002) below 1e4 K.
//!   cooling_norm       how the volumetric cooling rate is normalised:
//!                        n2    : n^2 Lambda with n = rho/(mu m_u)          (schure default)
//!                        nh2   : n_H^2 Lambda with n_H = X rho/m_H          (schure or gs07)
//!                        ne_nh : n_e n_H Lambda_GS07 = n_H^2 [(n_e/n_H) Lambda_GS07], with
//!                                n_e/n_H(T) of GS07's CIE ionisation state  (gs07 default)
//!                      Heating is n Gamma (n2) or n_H Gamma (nh2, ne_nh).
//!   cooling_xh         hydrogen mass fraction X for n_H. Default: gs07 -> X of the GS07
//!                      abundances at cooling_z (0.741 at Z = 1); schure -> 0.7.
//!   cooling_z          (gs07) metallicity in solar units, 1e-3 <= Z <= 2 (default 1).
//!                      Lambda is interpolated linearly in Z between the tabulated GS07
//!                      columns Z = 1e-3, 1e-2, 0.1, 1, 2 (Z = 1 is the table itself).
//!   cooling_ki02       (gs07) true: Koyama & Inutsuka (2002) Lambda (per n_H^2) below 1e4 K.
//!                      false (default): no cooling below 1e4 K (hard cut-off).
//!   cooling_tlow       (gs07) no cooling at or below this T [K]. Default 1e4 without KI02,
//!                      10 K with KI02. (The <hydro> tfloor is applied in addition.)
//!   cooling_thigh      (gs07) no cooling above this T [K]; <= 0 (default): no cut-off.
//!   cooling_integrator (gs07) townsend (default): exact integration (Townsend 2009),
//!                        operator split, once per cycle after the RK stages (Driver).
//!                      explicit: same tabulated Lambda, explicit in the RK stages with
//!                        the usual dt <= cfl * t_cool limit.
//!   cooling_dtfac      (townsend) if > 0: dt <= cooling_dtfac * min t_cool. Default 0:
//!                      cooling does not limit the timestep.

#include "srcterms.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "eos/eos.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "units/units.hpp"
#include "cooling_gs07_data.hpp"

namespace {

void CoolFatal(const std::string &msg) {
  std::cout << "### FATAL ERROR in " << __FILE__ << std::endl << msg << std::endl;
  std::exit(EXIT_FAILURE);
}

// Koyama & Inutsuka (2002) cooling, as corrected by Vazquez-Semadeni et al. (2007),
// erg cm^3 s^-1, volumetric rate n_H^2 Lambda (same expression as in ismcooling.hpp)
double LambdaKI02(double t) {
  return 2.0e-19*std::exp(-1.184e5/(t + 1.0e3)) + 2.8e-28*std::sqrt(t)*std::exp(-92.0/t);
}

// hydrogen mass fraction of the GS07 abundances (Table 1, A_He = 1/12) at metallicity Z
double HydrogenMassFractionGS07(double zmet) {
  double msum = gs07::kAmassH + gs07::kAbund[0]*gs07::kAmass[0];
  for (int i = 1; i < 9; ++i) {msum += zmet*gs07::kAbund[i]*gs07::kAmass[i];}
  return gs07::kAmassH/msum;
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::InitISMCooling()
//! \brief parse cooling options and build the cooling table (called by the constructor)

void SourceTerms::InitISMCooling(std::string block, ParameterInput *pin) {
  std::string curve = pin->GetOrAddString(block, "cooling_curve", "schure");
  std::string norm, integ;
  Real zmet = 1.0, tlow = 0.0, thigh = -1.0;
  bool ki02 = false;

  if (curve == "schure") {
    cool_gs07 = false;
    norm = pin->GetOrAddString(block, "cooling_norm", "n2");
    if (norm == "n2") {
      cool_per_nh = false;
    } else if (norm == "nh2") {
      cool_per_nh = true;
    } else {
      CoolFatal("cooling_norm = " + norm + " not valid for cooling_curve = schure"
                " (use n2 or nh2)");
    }
    cool_xh = pin->GetOrAddReal(block, "cooling_xh", 0.7);
    integ = pin->GetOrAddString(block, "cooling_integrator", "explicit");
    if (integ != "explicit") {
      CoolFatal("cooling_integrator = " + integ + " requires cooling_curve = gs07");
    }
    cool_townsend = false;
  } else if (curve == "gs07") {
    cool_gs07 = true;
    zmet = pin->GetOrAddReal(block, "cooling_z", 1.0);
    if (zmet < gs07::kZ[0] || zmet > gs07::kZ[4]) {
      CoolFatal("cooling_z must lie in [1e-3, 2] (range of the GS07 tables)");
    }
    norm = pin->GetOrAddString(block, "cooling_norm", "ne_nh");
    if (norm != "ne_nh" && norm != "nh2") {
      CoolFatal("cooling_norm = " + norm + " not valid for cooling_curve = gs07"
                " (use ne_nh or nh2)");
    }
    cool_per_nh = true;
    cool_xh = pin->GetOrAddReal(block, "cooling_xh", HydrogenMassFractionGS07(zmet));
    ki02 = pin->GetOrAddBoolean(block, "cooling_ki02", false);
    tlow = pin->GetOrAddReal(block, "cooling_tlow", ki02 ? 10.0 : 1.0e4);
    thigh = pin->GetOrAddReal(block, "cooling_thigh", -1.0);
    if (tlow <= 0.0) {CoolFatal("cooling_tlow must be > 0");}
    if (thigh > 0.0 && thigh <= tlow) {CoolFatal("cooling_thigh must be > cooling_tlow");}
    integ = pin->GetOrAddString(block, "cooling_integrator", "townsend");
    if (integ == "townsend") {
      cool_townsend = true;
    } else if (integ == "explicit") {
      cool_townsend = false;
    } else {
      CoolFatal("cooling_integrator must be townsend or explicit");
    }
    cool_dtfac = pin->GetOrAddReal(block, "cooling_dtfac", 0.0);
    BuildGS07Table(zmet, norm == "ne_nh", ki02, tlow, thigh);
  } else {
    CoolFatal("cooling_curve = " + curve + " unknown (use schure or gs07)");
  }
  if (cool_xh <= 0.0 || cool_xh > 1.0) {CoolFatal("cooling_xh must lie in (0, 1]");}

  if (global_variable::my_rank == 0) {
    std::cout << std::endl << "ISM cooling (" << block << "): curve = " << curve
              << ", norm = " << norm << ", integrator = " << integ;
    if (cool_per_nh) {std::cout << ", X_H = " << cool_xh;}
    std::cout << std::endl;
    if (cool_gs07) {
      std::cout << "  GS07 CIE, Z = " << zmet << (ki02 ? ", KI02 below 1e4 K" : "")
                << ", cooling for " << ctab.tmin << " K < T"
                << (thigh > 0.0 ? " <= " + std::to_string(thigh) + " K" : "")
                << (cool_townsend && cool_dtfac > 0.0 ?
                    ", dt <= " + std::to_string(cool_dtfac) + " t_cool" : "")
                << std::endl;
      // print Lambda at a few temperatures (per n_H^2), straight from the host table
      auto ht = Kokkos::create_mirror_view_and_copy(HostMemSpace(), ctab.tk);
      auto hl = Kokkos::create_mirror_view_and_copy(HostMemSpace(), ctab.lam);
      auto ha = Kokkos::create_mirror_view_and_copy(HostMemSpace(), ctab.alp);
      std::cout << "  Lambda [erg cm^3/s] per n_H^2:";
      const double tprint[8] = {1.0e2, 5.0e3, 1.0e4, 1.2e4, 2.0e4, 1.0e5, 1.0e6, 1.0e7};
      for (double tp : tprint) {
        if (tp <= ctab.tmin) continue;
        int k = 0;
        while (k < ctab.n - 2 && ht(k+1) <= tp) {++k;}
        std::cout << "  " << std::setprecision(3) << tp << ": "
                  << hl(k)*std::pow(tp/ht(k), ha(k));
      }
      std::cout << std::setprecision(6) << std::endl;
    }
    std::cout << std::endl;
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn Real SourceTerms::CoolingNumberUnit()
//! \brief number density [cm^-3] that corresponds to unit code density: n_H = X rho/m_H
//! if cool_per_nh, else the legacy n = rho/(mu m_u)

Real SourceTerms::CoolingNumberUnit() const {
  if (cool_per_nh) {
    return cool_xh*pmy_pack->punit->density_cgs()
           /(gs07::kAmassH*units::Units::atomic_mass_unit_cgs);
  }
  return pmy_pack->punit->density_cgs()/pmy_pack->punit->mu()
         /units::Units::atomic_mass_unit_cgs;
}

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::BuildGS07Table()
//! \brief Builds the piecewise power-law table (nodes, slopes, TEF) on the host and
//! copies it to the device. Lambda is stored per n_H^2:
//!   T <  1e4 K : KI02 (if use_ki02), nodes every <= 0.01 dex up to 10^3.999 K
//!   T >= 1e4 K : GS07 nodes (Table 4), times n_e/n_H(T) if norm_ne_nh
//! The jump between KI02 and GS07 at 1e4 K is thus spread over 10^3.999 - 10^4 K.

void SourceTerms::BuildGS07Table(Real zmet, bool norm_ne_nh, bool use_ki02,
                                 Real tlow, Real thigh) {
  std::vector<double> tn, ln;

  // (1) KI02 below 1e4 K
  if (use_ki02 && tlow < 1.0e4) {
    const double ltop = 4.0 - 1.0e-3;
    double l0 = std::log10(tlow);
    if (l0 < ltop) {
      int nki = std::max(2, static_cast<int>(std::ceil((ltop - l0)/0.01)) + 1);
      for (int i = 0; i < nki; ++i) {
        double t = std::pow(10.0, l0 + (ltop - l0)*i/(nki - 1));
        tn.push_back(t);
        ln.push_back(LambdaKI02(t));
      }
    }
  }

  // (2) GS07, interpolated linearly in Z between the bracketing tabulated columns
  int jz = 0;
  while (jz < 3 && zmet > gs07::kZ[jz+1]) {++jz;}
  double wz = (zmet - gs07::kZ[jz])/(gs07::kZ[jz+1] - gs07::kZ[jz]);
  for (int i = 0; i < gs07::kN; ++i) {
    double lam = (1.0 - wz)*gs07::kLam[jz][i] + wz*gs07::kLam[jz+1][i];
    if (norm_ne_nh) {lam *= gs07::kXeHHe[i] + zmet*gs07::kXeMet[i];}
    tn.push_back(gs07::kT[i]);
    ln.push_back(lam);
  }

  // (3) lower cut-off: drop nodes below tlow, add a node at tlow (power-law interpolated)
  if (tlow >= tn.back()) {CoolFatal("cooling_tlow must be below 1e8 K");}
  if (tlow > tn[0]) {
    int k = 0;
    while (tn[k+1] <= tlow) {++k;}
    if (std::fabs(tlow/tn[k] - 1.0) < 1.0e-9) {
      tn.erase(tn.begin(), tn.begin() + k);
      ln.erase(ln.begin(), ln.begin() + k);
    } else {
      double a = std::log(ln[k+1]/ln[k])/std::log(tn[k+1]/tn[k]);
      double lnew = ln[k]*std::pow(tlow/tn[k], a);
      tn.erase(tn.begin(), tn.begin() + k + 1);
      ln.erase(ln.begin(), ln.begin() + k + 1);
      tn.insert(tn.begin(), tlow);
      ln.insert(ln.begin(), lnew);
    }
  }

  // (4) slopes and TEF, Y(T_ref = T_(n-1)) = 0, integrating downwards (Townsend eq. A6)
  const int n = static_cast<int>(tn.size());
  std::vector<double> al(n, 0.0), yk(n, 0.0);
  for (int k = 0; k < n-1; ++k) {
    if (!(tn[k+1] > tn[k]) || !(ln[k] > 0.0) || !(ln[k+1] > 0.0)) {
      CoolFatal("cooling table: nodes must increase in T and have Lambda > 0");
    }
    al[k] = std::log(ln[k+1]/ln[k])/std::log(tn[k+1]/tn[k]);
  }
  const double tref = tn[n-1], lref = ln[n-1];
  for (int k = n-2; k >= 0; --k) {
    double c = (lref/ln[k])*(tn[k]/tref);
    double dy;   // Y(T_k) - Y(T_k+1) = c/(1-a) [ (T_k/T_k+1)^(a-1) - 1 ]  (> 0)
    if (std::fabs(al[k] - 1.0) < 1.0e-10) {
      dy = c*std::log(tn[k+1]/tn[k]);
    } else {
      dy = c/(1.0 - al[k])*(std::pow(tn[k]/tn[k+1], al[k] - 1.0) - 1.0);
    }
    yk[k] = yk[k+1] + dy;
  }

  // (5) copy to device
  ctab.n = n;
  ctab.tmin = tn[0];
  ctab.tcut_hi = (thigh > 0.0) ? thigh : static_cast<Real>(1.0e30);
  ctab.tref = tref;
  ctab.lref = lref;
  ctab.tk   = DvceArray1D<Real>("cool_tk", n);
  ctab.logt = DvceArray1D<Real>("cool_logt", n);
  ctab.lam  = DvceArray1D<Real>("cool_lam", n);
  ctab.alp  = DvceArray1D<Real>("cool_alp", n);
  ctab.yk   = DvceArray1D<Real>("cool_yk", n);
  auto htk = Kokkos::create_mirror_view(ctab.tk);
  auto hlt = Kokkos::create_mirror_view(ctab.logt);
  auto hla = Kokkos::create_mirror_view(ctab.lam);
  auto hal = Kokkos::create_mirror_view(ctab.alp);
  auto hyk = Kokkos::create_mirror_view(ctab.yk);
  for (int k = 0; k < n; ++k) {
    htk(k) = tn[k];
    hlt(k) = std::log10(tn[k]);
    hla(k) = ln[k];
    hal(k) = al[k];
    hyk(k) = yk[k];
  }
  Kokkos::deep_copy(ctab.tk, htk);
  Kokkos::deep_copy(ctab.logt, hlt);
  Kokkos::deep_copy(ctab.lam, hla);
  Kokkos::deep_copy(ctab.alp, hal);
  Kokkos::deep_copy(ctab.yk, hyk);
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void SourceTerms::TownsendCooling()
//! \brief Exact integration of the cooling over the full step dt (Townsend 2009, eq. 26),
//! called by the Driver once per cycle after the RK stages, when u0 and w0 are consistent.
//! At fixed density (operator split) the TEF advances by
//!   Y(T_new) = Y(T) + (T/T_ref)(Lambda_ref/Lambda(T)) dt/t_cool(T)
//!            = Y(T) + dt (gamma-1) rho Lambda_ref T_unit / (Lambda_unit T_ref)
//! which is independent of T. The result never drops below tmin (cooling_tlow) or the
//! <hydro> floors. Heating (hrate) is then added explicitly. Only the internal energy
//! changes: w0(IEN) = e_new, u0(IEN) += e_new - e_old.
//! The kernel runs over active AND ghost cells: the update is local, so ghost cells
//! reproduce their neighbours' result and no boundary exchange is needed (exact on uniform
//! grids; approximate at AMR fine/coarse boundaries, as for any operator-split source).

void SourceTerms::TownsendCooling(DvceArray5D<Real> &w0, DvceArray5D<Real> &u0,
                                  const EOS_Data &eos_data, const Real dt) {
  if (!eos_data.use_e) {
    CoolFatal("cooling_integrator = townsend requires an EOS that evolves the internal "
              "energy (use_e)");
  }
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int nc1 = indcs.nx1 + 2*(indcs.ng);
  const int nc2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
  const int nc3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
  const int nmb = pmy_pack->nmb_thispack;

  const Real gm1 = eos_data.gamma - 1.0;
  const Real pfloor = eos_data.pfloor;
  const Real tfloor_code = eos_data.tfloor;
  const Real temp_unit = pmy_pack->punit->temperature_cgs();
  const Real n_unit = CoolingNumberUnit();
  const Real cooling_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                            /n_unit/n_unit;
  const Real heating_unit = pmy_pack->punit->pressure_cgs()/pmy_pack->punit->time_cgs()
                            /n_unit;
  const Real heat = hrate/heating_unit;
  auto ct = ctab;
  // dY per unit (dt*rho), in code units
  const Real ycoef = gm1*(ct.lref/cooling_unit)*temp_unit/ct.tref;

  const int nji = nc2*nc1, nkji = nc3*nji, nmkji = nmb*nkji;
  par_for("srcterms_townsend", DevExeSpace(), 0, nmkji-1,
  KOKKOS_LAMBDA(const int idx) {
    int m = idx/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nc1;
    int i = (idx - m*nkji - k*nji - j*nc1);

    Real rho = w0(m,IDN,k,j,i);
    Real e0  = w0(m,IEN,k,j,i);
    Real efl = fmax(pfloor, rho*tfloor_code)/gm1;
    Real e   = e0;
    Real temp = temp_unit*gm1*e0/rho;
    if (temp > ct.tmin && temp <= ct.tcut_hi && e0 > efl) {
      Real y = CoolTEF(ct, temp) + dt*rho*ycoef;
      Real tnew = fmax(CoolTEFInv(ct, y), ct.tmin);
      tnew = fmin(tnew, temp);                  // cooling only, guard against round-off
      e = fmax(rho*tnew/(temp_unit*gm1), efl);
    }
    e += dt*rho*heat;
    w0(m,IEN,k,j,i)  = e;
    u0(m,IEN,k,j,i) += (e - e0);
  });
  return;
}
