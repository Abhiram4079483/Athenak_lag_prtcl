//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file sod_shock_tube.cpp
//! \brief Problem generator for shock tube (1-D Riemann) problems in only hydro.
//!  Built from scratch for practice by Abhiram K

#include <iostream>
#include <sstream>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "pgen/pgen.hpp"

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::ShockTube()
//! \brief Problem generator for 1D Sod shock tube (Riemann problem) in hydro.
//!
//! This version:
//! - Assumes non-relativistic hydro (no MHD, no GR).
//! - Shock normal is along x1 only (1D).
//! - Reads left/right states from the input file under [problem].

void ProblemGenerator::ShockTube(ParameterInput *pin, const bool restart){
    // Do nothing on restart: initial conditions already set.
    if (restart) return;

    const int shk_dir = 1;

    // Velocity indices from the VariableIndex enum
    const int ivx = IVX;  // x1-velocity
    const int ivy = IVY;  // x2-velocity
    const int ivz = IVZ;  // x3-velocity

    Real xshock = pin->GetOrAddReal("problem","xshock", 0.5);

      // Check that xshock lies inside the x1 domain.
    if (xshock < pmy_mesh_->mesh_size.x1min ||
        xshock > pmy_mesh_->mesh_size.x1max) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "xshock = " << xshock
                << " lies outside x1 domain ["
                << pmy_mesh_->mesh_size.x1min << ", "
                << pmy_mesh_->mesh_size.x1max << "]" << std::endl;
        exit(EXIT_FAILURE);
    }

    MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
    Real gm1;
    if (pmbp->phydro != nullptr) {
        gm1 = (pmbp->phydro->peos->eos_data.gamma) - 1.0;
    }
      // Read left state from [problem]: dl, ul, vl, wl, pl
    Real dl = pin->GetOrAddReal("problem", "dl", 1.0);
    Real ul = pin->GetOrAddReal("problem", "ul", 0.0);  // vx (left)
    Real vl = pin->GetOrAddReal("problem", "vl", 0.0);  // vy (left)
    Real wl = pin->GetOrAddReal("problem", "wl", 0.0);  // vz (left)
    Real pl = pin->GetOrAddReal("problem", "pl", 1.0);
    Real el = pl / gm1;                       // specific internal energy (left)

    // Read right state from [problem]: dr, ur, vr, wr, pr
    Real dr = pin->GetOrAddReal("problem", "dr", 0.125);
    Real ur = pin->GetOrAddReal("problem", "ur", 0.0);  // vx (right)
    Real vr = pin->GetOrAddReal("problem", "vr", 0.0);  // vy (right)
    Real wr = pin->GetOrAddReal("problem", "wr", 0.0);  // vz (right)
    Real pr = pin->GetOrAddReal("problem", "pr", 0.1);
    Real er = pr / gm1; 
    
    // Capture mesh indices.
    auto &indcs = pmy_mesh_->mb_indcs;
    int &is = indcs.is;
    int &ie = indcs.ie;
    int &js = indcs.js;
    int &je = indcs.je;
    int &ks = indcs.ks;
    int &ke = indcs.ke;

    // Capture MeshBlockPack and related data.
    MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
    auto &size = pmbp->pmb->mb_size;

    // Hydro data.
    auto &w0 = pmbp->phydro->w0;
    auto &nscalars = pmbp->phydro->nscalars;

    // Loop over all cells in the MeshBlockPack.
     // Initialize hydro primitives on all cells (GPU kernel).
    par_for("pgen_sod_shock", DevExeSpace(), 0, (pmbp->nmb_thispack - 1), ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
        Real &x1min = size.d_view(m).x1min;
        Real &x1max = size.d_view(m).x1max;
        int nx1 = indcs.nx1;
        Real x = CellCenterX(i - is, nx1, x1min, x1max);

        Real rho, vx, vy, vz, eint;
        if (x < xshock) {
            rho  = dl;
            vx   = ul;
            vy   = vl;
            vz   = wl;
            eint = el;
        } else {
            rho  = dr;
            vx   = ur;
            vy   = vr;
            vz   = wr;
            eint = er;
        }

        w0(m, IDN, k, j, i) = rho;
        w0(m, ivx, k, j, i) = vx;
        w0(m, ivy, k, j, i) = vy;
        w0(m, ivz, k, j, i) = vz;
        w0(m, IEN, k, j, i) = eint;

        for (int n = 0; n < nscalars; ++n) {
            w0(m, IYF + n, k, j, i) = 0.0;
        }
        });

    auto &u0 = pmbp->phydro->u0;
    pmbp->phydro->peos->PrimToCons(w0, u0, is, ie, js, je, ks, ke);


}
