#ifndef SRCTERMS_ISMCOOLING_HPP_
#define SRCTERMS_ISMCOOLING_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ismcooling.hpp
//! \brief function to implement ISM cooling

// Athena++ headers
#include "athena.hpp"

//----------------------------------------------------------------------------------------
//! \fn Real ISMCoolFn()
//! \brief Cooling curve generated using Grackle for 0.5 solar metallicity (https://grackle.readthedocs.io/)
//! mu variation with temperature already taken into account

KOKKOS_INLINE_FUNCTION
Real ISMCoolFn(Real temp) {
  // Cooling curve generated using Grackle for 0.5 solar metallicity, covers 4.12 < logt < 8.16
  const float lhd[102] = {
    -23.26517657, -22.93326805, -22.63796989, -22.40973537,
    -22.26005841, -22.21599206, -22.25497922, -22.31231982,
    -22.35406381, -22.36853484, -22.35508367, -22.32211698,
    -22.27968794, -22.22739593, -22.16303664, -22.09056666,
    -22.01206255, -21.92831122, -21.84542115, -21.77127338,
    -21.71596585, -21.68227198, -21.65971875, -21.6563814 ,
    -21.6648108 , -21.67317909, -21.67415402, -21.66589336,
    -21.65755025, -21.65233668, -21.64761901, -21.64623749,
    -21.65641319, -21.7188734 , -21.82111124, -21.92877828,
    -22.01632767, -22.06644305, -22.08407888, -22.09502101,
    -22.10822458, -22.12882097, -22.1582308 , -22.17830561,
    -22.18391337, -22.1807896 , -22.17554936, -22.17577454,
    -22.18844644, -22.206522  , -22.23007546, -22.25964848,
    -22.29621647, -22.35150029, -22.41876688, -22.49051308,
    -22.56001499, -22.62142692, -22.67580002, -22.72782387,
    -22.77488412, -22.81528243, -22.84813114, -22.86911053,
    -22.88389291, -22.89361219, -22.90055236, -22.90797691,
    -22.91163936, -22.91185587, -22.9079296 , -22.90274408,
    -22.90231545, -22.90334766, -22.90973356, -22.91887917,
    -22.93055155, -22.94616573, -22.96389641, -22.97768301,
    -22.98741893, -22.99317925, -22.99518832, -22.99333901,
    -22.98864226, -22.98156492, -22.97255766, -22.96199732,
    -22.94990944, -22.93678142, -22.92281211, -22.90819956,
    -22.89314353, -22.87775845, -22.86220907, -22.84659313,
    -22.83093332, -22.81525281, -22.79963669, -22.78395253,
    -22.76815934, -22.7522289
  };


  Real logt = log10(temp);

  // for temperatures less than 10^4 K, use Koyama & Inutsuka (2002)
  if (logt <= 4.2) {
    return (2.0e-19*exp(-1.184e5/(temp + 1.0e3)) + 2.8e-28*sqrt(temp)*exp(-92.0/temp));
  }

  // for temperatures above 10^8.15 use CGOLS fit
  if (logt > 8.15) {
    return pow(10.0, (0.45*logt - 26.065));
  }

  // in between values of 4.2 < log(T) < 8.15
  // linear interpolation of tabulated cooling rate generated using Grackle
  int ipps  = static_cast<int>(25.0*logt) - 103;
  ipps = (ipps < 100)? ipps : 100;
  ipps = (ipps > 0 )? ipps : 0;
  Real x0 = 4.12 + 0.04*static_cast<Real>(ipps);
  Real dx = logt - x0;
  Real logcool = (lhd[ipps+1]*dx - lhd[ipps]*(dx - 0.04))*25.0;
  return pow(10.0,logcool);
}

#endif // SRCTERMS_ISMCOOLING_HPP_
