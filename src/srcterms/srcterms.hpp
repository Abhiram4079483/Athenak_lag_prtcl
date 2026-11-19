#ifndef SRCTERMS_SRCTERMS_HPP_
#define SRCTERMS_SRCTERMS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file srcterms.hpp
//! \brief Data, functions, and classes to implement various source terms in the hydro
//! and/or MHD equations of motion.  Currently implemented:
//!  (1) constant (gravitational) acceleration - for RTI
//!  (2) shearing box in 2D (x-z), for both hydro and MHD
//!  (3) random forcing to drive turbulence - implemented in TurbulenceDriver class

#include <map>
#include <string>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "srcterms/cooling_table.hpp"

//----------------------------------------------------------------------------------------
//! \class SourceTerms
//! \brief data and functions for physical source terms

class SourceTerms {
 public:
  SourceTerms(std::string block, MeshBlockPack *pp, ParameterInput *pin);
  ~SourceTerms();

  // data
  // flags for various source terms
  bool const_accel;
  bool ism_cooling;
  bool rel_cooling;
  bool rad_beam;

  // new timestep
  Real dtnew;

  // data for constant accel
  Real const_accel_val;   // magnitude of accn
  int const_accel_dir;    // direction of accn

  // data for ISM cooling
  Real hrate;
  // cooling curve and integrator options (parsed in srcterms_cooling.cpp, see there):
  //   cooling_curve = schure (default, ISMCoolFn in ismcooling.hpp, explicit in RK stages)
  //                 | gs07   (Gnat & Sternberg 2007 CIE, optional Koyama & Inutsuka 2002
  //                           below 1e4 K, tabulated as piecewise power laws)
  bool cool_gs07;        // true: tabulated GS07 curve (ctab), false: legacy ISMCoolFn
  bool cool_townsend;    // true: exact integration, operator split after the RK stages
  bool cool_per_nh;      // rates per n_H (true) or per n = rho/(mu m_u) (false, legacy)
  Real cool_xh;          // hydrogen mass fraction used for n_H = X rho/m_H
  Real cool_dtfac;       // Townsend only: dt <= cool_dtfac*t_cool,min (<= 0: no limit)
  CoolTable ctab;        // tabulated Lambda(T) and TEF (GS07 only)

  // data for relativistic cooling
  Real crate_rel;
  Real cpower_rel;

  // data for radiation beam source
  Real dii_dt;            // injection rate
  Real pos1, pos2, pos3;  // position of source
  Real dir1, dir2, dir3;  // direction of source
  Real width, spread;     // spatial width of source region, spread in angles

  // functions
  void ApplySrcTerms(const DvceArray5D<Real> &w0, const EOS_Data &eos,
                     const Real bdt, DvceArray5D<Real> &u0);
  void ApplySrcTerms(DvceArray5D<Real> &i0, const Real bdt);
  void ConstantAccel(const DvceArray5D<Real> &w0, const EOS_Data &eos,
                     const Real bdt, DvceArray5D<Real> &u0);
  void ISMCooling(const DvceArray5D<Real> &w0, const EOS_Data &eos,
                  const Real bdt, DvceArray5D<Real> &u0);
  void RelCooling(const DvceArray5D<Real> &w0, const EOS_Data &eos,
                  const Real bdt, DvceArray5D<Real> &u0);
  void BeamSource(DvceArray5D<Real> &i0, const Real bdt);
  void NewTimeStep(const DvceArray5D<Real> &w0, const EOS_Data &eos);
  // ISM cooling helpers (srcterms_cooling.cpp)
  void InitISMCooling(std::string block, ParameterInput *pin);
  Real CoolingNumberUnit() const;  // number density [cm^-3] per unit code density
  void TownsendCooling(DvceArray5D<Real> &w0, DvceArray5D<Real> &u0,
                       const EOS_Data &eos, const Real dt);

 private:
  MeshBlockPack *pmy_pack;
  void BuildGS07Table(Real zmet, bool norm_ne_nh, bool use_ki02, Real tlow, Real thigh);
};

#endif  // SRCTERMS_SRCTERMS_HPP_
