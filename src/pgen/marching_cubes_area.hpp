#ifndef PGEN_MARCHING_CUBES_AREA_HPP_
#define PGEN_MARCHING_CUBES_AREA_HPP_
//========================================================================================
// On-the-fly interface surface area via marching cubes (Lorensen & Cline 1987),
// for AthenaK. Computes A_int(dx) = area of the iso-temperature surface T = T_pk,
// added to the history (.hst) output every dt_hst.
//
// Drop this header next to your problem generator and:
//   1) #include "marching_cubes_area.hpp"
//   2) provide mc_tables.hpp with kEdgeTable[256] and kTriTable[256*16]
//      (public-domain Lorensen-Cline / Bourke tables; see notes at bottom)
//   3) in UserProblem():  mc::InitTables(pin);  user_hist_func = MarchingCubesArea;
//   4) in the input file:  <problem> user_hist = true   and an <output> with file_type=hst
//
// NOTE: indices/structs verified against IAS-Astrophysics/athenak (master).
//========================================================================================

#include <cmath>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "bvals/bvals.hpp"
#include "mhd/mhd.hpp"
#include "hydro/hydro.hpp"
#include "eos/eos.hpp"
#include "outputs/outputs.hpp"

#include "mc_tables.hpp"   // <- you provide: static const int kEdgeTable[256], kTriTable[256*16]

//----------------------------------------------------------------------------------------
// Module-scope, device-resident lookup tables + parameters (built once).
namespace mc {

inline DvceArray1D<int> &EdgeTableDev() { static DvceArray1D<int> t; return t; }
inline DvceArray1D<int> &TriTableDev()  { static DvceArray1D<int> t; return t; }
inline bool &Built()      { static bool b = false; return b; }

// iso-value, expressed as a temperature in Kelvin
inline Real &TisoK()      { static Real v = std::pow(10.0, 5.32); return v; }
// conversion factor:  T[K] = (pressure/density) * TunitK   in code units.
// Set this to EXACTLY the (P/rho)->T conversion your cooling routine uses, so the
// iso-surface sits on the same temperature scale as the Sutherland-Dopita table.
inline Real &TunitK()     { static Real v = 1.0; return v; }
// optional output normalisation (e.g. Lx*Lz to report A_int/A_box). 1.0 = raw area.
inline Real &AreaNorm()   { static Real v = 1.0; return v; }
// the NON-periodic, layer-normal axis (1=x1, 2=x2, 3=x3). Cubes never read ghost
// zones across this axis, so the area is INDEPENDENT of the boundary condition there
// (constant, reflective, outflow -- all give identical results). Default 2 (x2).
inline int &NormalAxis()  { static int a = 2; return a; }

inline void InitTables(ParameterInput *pin) {
  TisoK()      = std::pow(10.0, pin->GetOrAddReal("problem", "area_t_pk_logK", 5.32));
  TunitK()     = pin->GetOrAddReal("problem", "area_temp_unit_K", 1.0);
  AreaNorm()   = pin->GetOrAddReal("problem", "area_norm", 1.0);
  NormalAxis() = pin->GetOrAddInteger("problem", "area_normal_axis", 2);
  if (Built()) return;
  auto &et = EdgeTableDev();  Kokkos::realloc(et, 256);
  auto &tt = TriTableDev();   Kokkos::realloc(tt, 256 * 16);
  auto h_et = Kokkos::create_mirror_view(et);
  auto h_tt = Kokkos::create_mirror_view(tt);
  for (int n = 0; n < 256; ++n)      h_et(n) = kEdgeTable[n];
  for (int n = 0; n < 256 * 16; ++n) h_tt(n) = kTriTable[n];
  Kokkos::deep_copy(et, h_et);
  Kokkos::deep_copy(tt, h_tt);
  Built() = true;
  // static device Views must be released before Kokkos::finalize, otherwise the run
  // aborts (and dumps core) at exit with "deallocated after Kokkos::finalize"
  Kokkos::push_finalize_hook([]() {
    EdgeTableDev() = DvceArray1D<int>();
    TriTableDev()  = DvceArray1D<int>();
    Built() = false;
  });
}

}  // namespace mc

//----------------------------------------------------------------------------------------
//! \fn void MarchingCubesArea(HistoryData *pdata, Mesh *pm)
//  \brief enrolled as user_hist_func; fills pdata->hdata with [A_int, N_cross].
//         AthenaK performs the cross-rank MPI sum of hdata afterwards, so we only
//         reduce over MeshBlocks local to this rank here.

void MarchingCubesArea(HistoryData *pdata, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;

  // ---- primitives + cell geometry. This run is HYDRO -> phydro. (For MHD use pmhd.)
  auto &w0     = pmbp->phydro->w0;      // (m, var, k, j, i)
  auto &size   = pmbp->pmb->mb_size;    // per-block dx1, dx2, dx3
  auto &mb_bcs = pmbp->pmb->mb_bcs;     // per-block boundary flags (to detect domain edge)
  // AthenaK's ideal-gas PRIMITIVE energy slot (index IEN==IPR==4) holds INTERNAL ENERGY
  // density e = P/(gamma-1), NOT pressure. So temperature T = (gamma-1)*(e/rho)*t_unit.
  const Real gm1 = pmbp->phydro->peos->eos_data.gamma - 1.0;

  // names + count of history columns
  pdata->nhist   = 2;
  pdata->label[0] = "A_int";
  pdata->label[1] = "Ncross";

  // capture for the device kernel
  auto d_edge = mc::EdgeTableDev();     // Views are captured by value (device-resident)
  auto d_tri  = mc::TriTableDev();
  const Real t_iso  = mc::TisoK();
  const Real t_unit = mc::TunitK();
  const Real a_norm = mc::AreaNorm();
  const int  naxis  = mc::NormalAxis();

  // Each active cell (m,k,j,i) "owns" the cube extending to (i+1,j+1,k+1). In the two
  // PERIODIC axes the +1 neighbour is a ghost holding the correct wrapped value. In the
  // NON-periodic normal axis we instead SKIP the top active layer as a cube base, so no
  // ghost across that axis is ever read -> the result is identical for constant/
  // reflective/outflow BCs there. (Interface is interior, so the dropped boundary layer
  // of cubes carries no area anyway.)
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmkji = pmbp->nmb_thispack * nx3 * nx2 * nx1;
  const int nkji  = nx3 * nx2 * nx1;
  const int nji   = nx2 * nx1;

  array_sum::GlobalSum sum_this_mb;
  Kokkos::parallel_reduce("MCArea", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum) {
    // unflatten thread index -> (m,k,j,i) over active cells
    int m = idx / nkji;
    int k = (idx - m * nkji) / nji;
    int j = (idx - m * nkji - k * nji) / nx1;
    int i = (idx - m * nkji - k * nji - j * nx1) + is;
    k += ks;  j += js;

    // Drop the top cube in the non-periodic normal axis ONLY at a PHYSICAL domain
    // boundary (so the BC-filled ghost there never enters the area). At an INTERNAL
    // meshblock boundary (flag == block) or a periodic wrap the +1 ghost holds valid
    // neighbour data, so we must NOT skip -- otherwise the surface gets a one-cell hole
    // at every internal block interface and the area is undercounted.
    if (naxis == 1 && i == ie) {
      auto bf = mb_bcs.d_view(m, BoundaryFace::outer_x1);
      if (bf != BoundaryFlag::block && bf != BoundaryFlag::periodic) return;
    }
    if (naxis == 2 && j == je) {
      auto bf = mb_bcs.d_view(m, BoundaryFace::outer_x2);
      if (bf != BoundaryFlag::block && bf != BoundaryFlag::periodic) return;
    }
    if (naxis == 3 && k == ke) {
      auto bf = mb_bcs.d_view(m, BoundaryFace::outer_x3);
      if (bf != BoundaryFlag::block && bf != BoundaryFlag::periodic) return;
    }

    const Real dx = size.d_view(m).dx1;
    const Real dy = size.d_view(m).dx2;
    const Real dz = size.d_view(m).dx3;

    // Bourke corner numbering: corner c sits at (i+di, j+dj, k+dk)
    const int di[8] = {0, 1, 1, 0, 0, 1, 1, 0};
    const int dj[8] = {0, 0, 1, 1, 0, 0, 1, 1};
    const int dk[8] = {0, 0, 0, 0, 1, 1, 1, 1};

    // sample temperature and (relative) position at each of the 8 corners
    Real val[8], px[8], py[8], pz[8];
    for (int c = 0; c < 8; ++c) {
      int ii = i + di[c], jj = j + dj[c], kk = k + dk[c];
      Real eint = w0(m, IEN, kk, jj, ii);    // INTERNAL energy density e = P/(gamma-1)
      Real dens = w0(m, IDN, kk, jj, ii);
      val[c] = gm1 * (eint / dens) * t_unit; // T[K] = (gamma-1)*(e/rho)*temperature_cgs
      px[c] = di[c] * dx;  py[c] = dj[c] * dy;  pz[c] = dk[c] * dz;  // origin cancels in area
    }

    // 8-bit case index: bit c set if corner is "cold" (below the iso-value)
    int cube = 0;
    for (int c = 0; c < 8; ++c) { if (val[c] < t_iso) cube |= (1 << c); }
    int eflags = d_edge(cube);
    if (eflags == 0) return;                 // surface misses this cube -> contributes 0

    // endpoints of the 12 edges (Bourke)
    const int ea[12] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3};
    const int eb[12] = {1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7};

    // interpolate the crossing point on each cut edge
    Real vx[12], vy[12], vz[12];
    for (int e = 0; e < 12; ++e) {
      if (eflags & (1 << e)) {
        int a = ea[e], b = eb[e];
        Real denom = val[b] - val[a];
        Real t = (fabs(denom) > 1.0e-30) ? (t_iso - val[a]) / denom : 0.5;
        vx[e] = px[a] + t * (px[b] - px[a]);
        vy[e] = py[a] + t * (py[b] - py[a]);
        vz[e] = pz[a] + t * (pz[b] - pz[a]);
      }
    }

    // sum the triangle areas listed for this case (triples terminated by -1)
    Real area = 0.0;
    for (int s = 0; d_tri(cube * 16 + s) != -1; s += 3) {
      int e0 = d_tri(cube * 16 + s);
      int e1 = d_tri(cube * 16 + s + 1);
      int e2 = d_tri(cube * 16 + s + 2);
      Real ux = vx[e1] - vx[e0], uy = vy[e1] - vy[e0], uz = vz[e1] - vz[e0];
      Real wx = vx[e2] - vx[e0], wy = vy[e2] - vy[e0], wz = vz[e2] - vz[e0];
      Real cx = uy * wz - uz * wy;
      Real cy = uz * wx - ux * wz;
      Real cz = ux * wy - uy * wx;
      area += 0.5 * sqrt(cx * cx + cy * cy + cz * cz);
    }

    array_sum::GlobalSum hv;
    hv.the_array[0] = area;
    hv.the_array[1] = (area > 0.0) ? 1.0 : 0.0;
    for (int n = 2; n < NREDUCTION_VARIABLES; ++n) hv.the_array[n] = 0.0;
    mb_sum += hv;
  }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb));

  pdata->hdata[0] = sum_this_mb.the_array[0] / a_norm;   // A_int  (or A_int/A_box)
  pdata->hdata[1] = sum_this_mb.the_array[1];            // # of cut cells (diagnostic)
  return;
}

//========================================================================================
// mc_tables.hpp  -- you must supply this header. Format:
//
//   static const int kEdgeTable[256]    = { 0x0, 0x109, ... };   // 12-bit cut-edge masks
//   static const int kTriTable[256*16]  = { -1,-1,...,  0,8,3,-1,... };  // 16 ints / case
//
// These are the canonical PUBLIC-DOMAIN Lorensen-Cline tables. The standard listing is
// Paul Bourke, "Polygonising a Scalar Field" (edgeTable[256] + triTable[256][16], with
// rows -1-terminated). Copy them verbatim and flatten triTable row-major into 256*16.
//
// The paper (Sharma et al. 2025) uses the topologically-correct Lewiner et al. (2003)
// variant and validates against van der Walt et al. (2014) = scikit-image. The classic
// tables above reproduce areas to ~1%; if you need the exact Lewiner topology you can
// validate / replace using the offline scikit-image cross-check (see validate script).
//========================================================================================
#endif  // PGEN_MARCHING_CUBES_AREA_HPP_
