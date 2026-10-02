#ifndef PGEN_XRAY_AGE_HPP_
#define PGEN_XRAY_AGE_HPP_
//========================================================================================
// Eulerian "continuous-residence" X-ray age for AthenaK (TRML pgen).
//
//   s(x,t) = time since the gas in a cell most recently entered tlo <= T < thi
//   stored as passive scalar n = <problem>/xage_scalar:
//       conserved u0(m, nhydro+n, ...) = rho*s      primitive w0(m, nhydro+n, ...) = s
//   every hydro step:  in band  -> rho*s += rho*dt
//                      outside  -> rho*s  = 0
//   Advection/mixing of rho*s is done by AthenaK's normal scalar transport.
//
//   On-the-fly diagnostic, accumulated EVERY hydro step (no output-cadence limit),
//   written every <problem>/xage_hist_dt to <basename>.xagehist.txt :
//       t_end  interval  intM  intA  H[0..nbins-1]
//   with  intM = sum_steps sum_band rho dV dt           (time-integrated band mass)
//         intA = sum_steps sum_band rho s dV dt         (time-integrated mass x age)
//         H[b] = sum_steps sum_band(age in bin b) rho dV dt   (mass-time age histogram)
//   Eulerian t_X over a window = sum(intA)/sum(intM);  age PDF = H/sum(H).
//   Bins are log-spaced like TRML.reshist.txt (ages below/above the range go into the
//   first/last bin), so the two files can be compared bin by bin.
//
// Use: include once in the pgen; call Init() in UserProblem (before the restart
// return), Source() from the enrolled user source function, Finalize() from
// pgen_final_func. Set the age to 0 in the initial condition and in inflow BCs.
//========================================================================================

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "units/units.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace xage {

struct Params {
  bool on = false;             // <problem>/xage
  int  n  = 0;                 // <problem>/xage_scalar (0-based scalar number)
  int  ix = -1;                // array index nhydro + n
  Real tlo = 1.0e6, thi = 8.0e6;          // <problem>/xband_tlo, xband_thi [K]
  bool zero_at_start = false;  // <problem>/xage_zero_at_start
  bool zeroed = false;
  // running histogram
  int  nbins = 60;             // <problem>/xage_hist_nbins
  Real lrmin = -5.0, lrmax = 1.0;         // log10 of xage_hist_rmin, xage_hist_rmax
  Real write_dt = 0.05;        // <problem>/xage_hist_dt (code time)
  int  last_cycle = -1;
  bool started = false;
  Real t_prev = 0.0, next_write = 0.0;
  std::string fname;
  DvceArray1D<Real> acc;       // [0]=intM, [1]=intA, [2..2+nbins)=H
};
static Params P;

//----------------------------------------------------------------------------------------
// Call in UserProblem BEFORE "if (restart) return;" so it also runs on restarts.
inline void Init(ParameterInput *pin, MeshBlockPack *pmbp) {
  P.on = pin->GetOrAddBoolean("problem", "xage", false);
  if (!P.on) return;
  P.n   = pin->GetOrAddInteger("problem", "xage_scalar", 0);
  P.tlo = pin->GetOrAddReal("problem", "xband_tlo", 1.0e6);
  P.thi = pin->GetOrAddReal("problem", "xband_thi", 8.0e6);
  P.zero_at_start = pin->GetOrAddBoolean("problem", "xage_zero_at_start", false);
  P.nbins = pin->GetOrAddInteger("problem", "xage_hist_nbins", 60);
  Real rmin = pin->GetOrAddReal("problem", "xage_hist_rmin", 1.0e-5);
  Real rmax = pin->GetOrAddReal("problem", "xage_hist_rmax", 10.0);
  P.write_dt = pin->GetOrAddReal("problem", "xage_hist_dt", 0.05);

  bool bad = false;
  if (pmbp->phydro == nullptr) {
    std::cout << "### FATAL ERROR in xage::Init: hydro is not enabled" << std::endl;
    bad = true;
  } else if (P.n < 0 || pmbp->phydro->nscalars <= P.n) {
    std::cout << "### FATAL ERROR in xage::Init: need <hydro>/nscalars > "
              << "<problem>/xage_scalar (nscalars=" << pmbp->phydro->nscalars
              << ", xage_scalar=" << P.n << ")" << std::endl;
    bad = true;
  }
  if (pmbp->punit == nullptr) {
    std::cout << "### FATAL ERROR in xage::Init: a <units> block is required" << std::endl;
    bad = true;
  }
  if (P.nbins < 1 || rmin <= 0.0 || rmax <= rmin || P.write_dt <= 0.0) {
    std::cout << "### FATAL ERROR in xage::Init: bad xage_hist_* settings" << std::endl;
    bad = true;
  }
  if (bad) std::exit(EXIT_FAILURE);

  P.ix = pmbp->phydro->nhydro + P.n;
  P.lrmin = std::log10(rmin);
  P.lrmax = std::log10(rmax);
  P.acc = DvceArray1D<Real>("xage_acc", 2 + P.nbins);
  Kokkos::deep_copy(P.acc, 0.0);
  P.fname = pin->GetString("job", "basename") + ".xagehist.txt";

  if (global_variable::my_rank == 0) {
    std::FILE *f = std::fopen(P.fname.c_str(), "a");
    if (f == nullptr) {
      std::cout << "### FATAL ERROR in xage::Init: cannot open " << P.fname << std::endl;
      std::exit(EXIT_FAILURE);
    }
    std::fseek(f, 0, SEEK_END);
    if (std::ftell(f) == 0) {
      std::fprintf(f, "# Eulerian X-ray age running histogram (xray_age.hpp), "
                      "accumulated every hydro step\n");
      std::fprintf(f, "# band %.6e <= T < %.6e K, scalar %d\n", P.tlo, P.thi, P.n);
      std::fprintf(f, "# nbins %d  log10 edges (code time):", P.nbins);
      for (int b = 0; b <= P.nbins; ++b) {
        std::fprintf(f, " %.6f", P.lrmin + (P.lrmax - P.lrmin)*b/P.nbins);
      }
      std::fprintf(f, "\n# columns: t_end interval intM intA H[0..nbins-1]  "
                      "(intM = sum rho dV dt, intA = sum rho s dV dt, H = mass*time)\n");
    }
    std::fclose(f);
    std::cout << "xage: age in scalar " << P.n << " (index " << P.ix << "), band "
              << P.tlo << " <= T < " << P.thi << " K, histogram -> " << P.fname
              << " every " << P.write_dt
              << (P.zero_at_start ? ", age zeroed at first step" : "") << std::endl;
  }
}

//----------------------------------------------------------------------------------------
// Set the age to zero everywhere (all cells incl. ghosts) in u0, u1 and w0.
inline void ZeroAll(MeshBlockPack *pmbp) {
  auto sub = std::make_pair(P.ix, P.ix + 1);
  Kokkos::deep_copy(DevExeSpace(), Kokkos::subview(pmbp->phydro->u0, Kokkos::ALL, sub,
                    Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), 0.0);
  Kokkos::deep_copy(DevExeSpace(), Kokkos::subview(pmbp->phydro->w0, Kokkos::ALL, sub,
                    Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), 0.0);
  if (pmbp->phydro->u1.extent(1) > static_cast<size_t>(P.ix)) {
    Kokkos::deep_copy(DevExeSpace(), Kokkos::subview(pmbp->phydro->u1, Kokkos::ALL, sub,
                      Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), 0.0);
  }
}

//----------------------------------------------------------------------------------------
// Add (state at the start of this step) x dt to the running sums. w0 at the first RK
// stage still holds the end-of-previous-step primitives, so this is a per-step
// quadrature of the time integrals -- the output cadence plays no role.
inline void Accumulate(Mesh *pm, const Real wdt) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto &w0 = pmbp->phydro->w0;
  auto &size = pmbp->pmb->mb_size;
  auto acc = P.acc;
  const int  ix = P.ix, nb = P.nbins;
  const Real gm1   = pmbp->phydro->peos->eos_data.gamma - 1.0;
  const Real tunit = pmbp->punit->temperature_cgs();
  const Real tlo = P.tlo, thi = P.thi;
  const Real lrmin = P.lrmin, dl = (P.lrmax - P.lrmin)/P.nbins;

  par_for("xage_accumulate", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real d    = w0(m,IDN,k,j,i);
    const Real temp = tunit*gm1*w0(m,IEN,k,j,i)/d;   // w0(IEN) = internal energy
    if (temp >= tlo && temp < thi) {
      const Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
      const Real mdt = d*vol*wdt;
      const Real a   = w0(m,ix,k,j,i);
      int b = 0;
      if (a > 0.0) b = static_cast<int>(floor((log10(a) - lrmin)/dl));  // device-safe
      b = (b < 0) ? 0 : ((b > nb - 1) ? nb - 1 : b);
      Kokkos::atomic_add(&acc(0), mdt);
      Kokkos::atomic_add(&acc(1), mdt*a);
      Kokkos::atomic_add(&acc(2 + b), mdt);
    }
  });
}

//----------------------------------------------------------------------------------------
// Sum over ranks, rank 0 appends one line, then reset the sums.
inline void WriteRecord(const Real t_end) {
  const int nv = 2 + P.nbins;
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), P.acc);
  std::vector<Real> buf(h.data(), h.data() + nv);
#if MPI_PARALLEL_ENABLED
  if (global_variable::my_rank == 0) {
    MPI_Reduce(MPI_IN_PLACE, buf.data(), nv, MPI_ATHENA_REAL, MPI_SUM, 0, MPI_COMM_WORLD);
  } else {
    MPI_Reduce(buf.data(), buf.data(), nv, MPI_ATHENA_REAL, MPI_SUM, 0, MPI_COMM_WORLD);
  }
#endif
  if (global_variable::my_rank == 0) {
    std::FILE *f = std::fopen(P.fname.c_str(), "a");
    if (f != nullptr) {
      std::fprintf(f, "%.10e %.10e", t_end, t_end - P.t_prev);
      for (int v = 0; v < nv; ++v) std::fprintf(f, " %.8e", buf[v]);
      std::fprintf(f, "\n");
      std::fclose(f);
    }
  }
  Kokkos::deep_copy(P.acc, 0.0);
  P.t_prev = t_end;
}

//----------------------------------------------------------------------------------------
// Call from the enrolled user source function. AthenaK calls it once per RK stage with
// bdt = beta[stage]*dt; the RK combination makes the increments add up to exactly dt
// per step, and the reset at the last stage acts on the final state. It runs before the
// boundary exchange + ConToPrim, so ghost cells and w0 stay consistent.
inline void Source(Mesh *pm, const Real bdt) {
  if (!P.on) return;
  MeshBlockPack *pmbp = pm->pmb_pack;

  // ---- once per hydro step (first RK stage): diagnostics ----
  if (pm->ncycle != P.last_cycle) {
    P.last_cycle = pm->ncycle;
    if (!P.started) {
      P.t_prev = pm->time;
      P.next_write = (std::floor(pm->time/P.write_dt + 1.0e-9) + 1.0)*P.write_dt;
      P.started = true;
    }
    if (P.zero_at_start && !P.zeroed) {
      ZeroAll(pmbp);
      P.zeroed = true;
    }
    Accumulate(pm, pm->dt);
    const Real t_end = pm->time + pm->dt;
    if (t_end >= P.next_write - 1.0e-12*P.write_dt) {
      WriteRecord(t_end);
      while (P.next_write <= t_end + 1.0e-12*P.write_dt) P.next_write += P.write_dt;
    }
  }

  // ---- every RK stage: the age update ----
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto &u0 = pmbp->phydro->u0;
  const int  ix    = P.ix;
  const Real gm1   = pmbp->phydro->peos->eos_data.gamma - 1.0;
  const Real tunit = pmbp->punit->temperature_cgs();   // same factor as ISM cooling
  const Real tlo = P.tlo, thi = P.thi;

  par_for("xage_source", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real d    = u0(m,IDN,k,j,i);
    const Real ekin = 0.5*(SQR(u0(m,IM1,k,j,i)) + SQR(u0(m,IM2,k,j,i))
                         + SQR(u0(m,IM3,k,j,i)))/d;
    const Real temp = tunit*gm1*(u0(m,IEN,k,j,i) - ekin)/d;   // post-cooling cell T
    if (temp >= tlo && temp < thi) {
      u0(m,ix,k,j,i) += d*bdt;
    } else {
      u0(m,ix,k,j,i) = 0.0;
    }
  });
}

//----------------------------------------------------------------------------------------
// Call from pgen_final_func: writes the last partial window and frees device memory
// before Kokkos is finalised.
inline void Finalize(Mesh *pm) {
  if (!P.on) return;
  if (P.started && pm->time > P.t_prev + 1.0e-12*P.write_dt) WriteRecord(pm->time);
  P.acc = DvceArray1D<Real>();
}

}  // namespace xage

#endif  // PGEN_XRAY_AGE_HPP_
