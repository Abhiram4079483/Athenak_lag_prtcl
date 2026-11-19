#ifndef SRCTERMS_COOLING_TABLE_HPP_
#define SRCTERMS_COOLING_TABLE_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cooling_table.hpp
//! \brief Piecewise power-law cooling function Lambda(T) and its temporal evolution
//! function (TEF) Y(T) for the exact integration scheme of Townsend (2009, ApJS 181, 391).
//!
//! Nodes T_k (k = 0..n-1) with Lambda_k > 0. On segment k (T_k <= T < T_k+1):
//!   Lambda(T) = Lambda_k (T/T_k)^alpha_k
//! The last segment is extended to T > T_(n-1). Cooling is zero for T <= tmin = T_0 and
//! for T > tcut_hi. The reference point of the TEF is (T_ref, Lambda_ref) = (T_(n-1),
//! Lambda_(n-1)), so Y(T_ref) = 0 and Y increases monotonically towards low T:
//!   Y(T) = (Lambda_ref/T_ref) int_T^T_ref dT'/Lambda(T')             (Townsend eq. 24)
//! The table is built on the host in srcterms_cooling.cpp.

#include "athena.hpp"

struct CoolTable {
  DvceArray1D<Real> tk;    // T_k [K]
  DvceArray1D<Real> logt;  // log10(T_k)
  DvceArray1D<Real> lam;   // Lambda_k [erg cm^3 s^-1], per n_H^2 (or per n^2, see norm)
  DvceArray1D<Real> alp;   // power-law slope of segment k (k = 0..n-2)
  DvceArray1D<Real> yk;    // Y(T_k)
  int n = 0;               // number of nodes
  Real tmin = 0.0;         // no cooling at or below this temperature (= T_0) [K]
  Real tcut_hi = 0.0;      // no cooling above this temperature [K]
  Real tref = 1.0;         // T_(n-1)
  Real lref = 1.0;         // Lambda_(n-1)
};

//----------------------------------------------------------------------------------------
//! \fn int CoolSegT()
//! \brief index k of the segment containing log10(T), clamped to [0, n-2]

KOKKOS_INLINE_FUNCTION
int CoolSegT(const CoolTable &ct, const Real logt) {
  if (logt >= ct.logt(ct.n-2)) return ct.n-2;
  int lo = 0, hi = ct.n-2;
  while (hi - lo > 1) {
    int mid = (lo + hi)/2;
    if (ct.logt(mid) <= logt) {lo = mid;} else {hi = mid;}
  }
  return lo;
}

//----------------------------------------------------------------------------------------
//! \fn Real CoolLambdaTab()
//! \brief Lambda(T) [erg cm^3 s^-1]; zero outside (tmin, tcut_hi]

KOKKOS_INLINE_FUNCTION
Real CoolLambdaTab(const CoolTable &ct, const Real temp) {
  if (temp <= ct.tmin || temp > ct.tcut_hi) return 0.0;
  int k = CoolSegT(ct, log10(temp));
  return ct.lam(k)*pow(temp/ct.tk(k), ct.alp(k));
}

//----------------------------------------------------------------------------------------
//! \fn Real CoolTEF()
//! \brief Y(T) for T >= tmin (Townsend 2009, eq. A6)

KOKKOS_INLINE_FUNCTION
Real CoolTEF(const CoolTable &ct, const Real temp) {
  int k = CoolSegT(ct, log10(temp));
  Real a = ct.alp(k);
  Real t0 = ct.tk(k);
  Real c = (ct.lref/ct.lam(k))*(t0/ct.tref);
  if (fabs(a - 1.0) < 1.0e-10) {
    return ct.yk(k) + c*log(t0/temp);
  }
  return ct.yk(k) + c/(1.0 - a)*(1.0 - pow(t0/temp, a - 1.0));
}

//----------------------------------------------------------------------------------------
//! \fn Real CoolTEFInv()
//! \brief inverse of Y(T) (Townsend 2009, eq. A7); returns tmin for Y >= Y(tmin)

KOKKOS_INLINE_FUNCTION
Real CoolTEFInv(const CoolTable &ct, const Real y) {
  if (y >= ct.yk(0)) return ct.tk(0);
  int k;
  if (y <= ct.yk(ct.n-2)) {
    k = ct.n-2;
  } else {
    // yk is decreasing in k: find k with yk(k+1) < y <= yk(k)
    int lo = 0, hi = ct.n-2;
    while (hi - lo > 1) {
      int mid = (lo + hi)/2;
      if (ct.yk(mid) >= y) {lo = mid;} else {hi = mid;}
    }
    k = lo;
  }
  Real a = ct.alp(k);
  Real t0 = ct.tk(k);
  Real cinv = (ct.lam(k)/ct.lref)*(ct.tref/t0);
  if (fabs(a - 1.0) < 1.0e-10) {
    return t0*exp(-cinv*(y - ct.yk(k)));
  }
  Real base = 1.0 - (1.0 - a)*cinv*(y - ct.yk(k));
  base = fmax(base, static_cast<Real>(1.0e-30));   // only hit by round-off at segment ends
  return t0*pow(base, 1.0/(1.0 - a));
}

#endif  // SRCTERMS_COOLING_TABLE_HPP_
