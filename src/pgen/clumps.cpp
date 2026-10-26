//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

//! \file clumps.cpp
//  \brief Problem generator for cloud crushing and clumps in a cocoon setup. 
//  Can also turn on radiative cooling by setting "ism_cooling" to true in the input file.

#include <iostream>
#include <sstream>
#include <cmath>
#include <string> 
#include <cstdlib> 

#include "athena.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "pgen.hpp"
#include "srcterms/ismcooling.hpp" // Included ISM cooling function
#include "units/units.hpp" 
#include "utils/random.hpp"
#include "globals.hpp"
#include "outputs/outputs.hpp" 
#include "xray_age.hpp" 
#include "particles/particles.hpp"  
#include <Kokkos_Random.hpp> 

#if MPI_PARALLEL_ENABLED
#include <mpi.h>             // for MPI_Allreduce
#endif

struct CloudSums {
    Real mass;
    Real px;
};

struct CloudSumReducer {
    using value_type = CloudSums;

    KOKKOS_INLINE_FUNCTION
    void init(value_type &sum) const {
        sum.mass = 0.0;
        sum.px = 0.0;
    }

    KOKKOS_INLINE_FUNCTION
    void join(value_type &dst, const value_type &src) const {
        dst.mass += src.mass;
        dst.px += src.px;
    }
};

Real rhohot_g, rhocl_g, press_g, vwind_lab; // global variables for the wind and cloud properties. Using _g got global boundary state variables to avoid confusion with local environment variables. 
Real vframe_x = 0.0;
Real cl_mass_g = 0.0;                       //latest total cloud mass, written to history   
ParameterInput *ppin_g = nullptr;           // lets CloudFrameBoost store vframe_x in pin, so it is written into every restart file

void CloudFrameBoost(Mesh *pm, const Real bdt); // forward declaration of source term function
void WindInflowBC(Mesh *pm);
void ClumpsHistory(HistoryData *pdata, Mesh *pm);
void ClumpsAllSrcTerms(Mesh *pm, const Real bdt);  // wrapper = frame boost + X-ray age
void XageFinal(ParameterInput *pin, Mesh *pm);     // flush last histogram record

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart){

    Real rcloud   = pin->GetOrAddReal("problem","rcloud",1.0);
    Real acloud   = pin->GetOrAddReal("problem","acloud",0.234375);
    Real rho_cl   = pin->GetOrAddReal("problem","rho_cl",1.86);
    Real rho_hot  = pin->GetOrAddReal("problem","rho_hot",1.86e-3);
    Real v_wind   = pin->GetOrAddReal("problem","vx_wind",0.7226);
    Real p_in     = pin->GetOrAddReal("problem","press",2.590e-4);
    Real x1cloud  = pin->GetOrAddReal("problem","x1cloud",0.0);
    Real x2cloud  = pin->GetOrAddReal("problem","x2cloud",0.0);
    Real x3cloud  = pin->GetOrAddReal("problem","x3cloud",0.0);

    rhohot_g = rho_hot;
    rhocl_g = rho_cl;
    press_g = p_in;
    vwind_lab = v_wind;

    std::string integrator = pin->GetString("time","integrator");
    if (integrator != "rk2") {
        std::cout << "FATAL ERROR: clumps.cpp CloudFrameBoost assumes integrator = rk2 "
                  << "(got " << integrator << ")." << std::endl;
        exit(EXIT_FAILURE);
    }

    // user_srcs_func = CloudFrameBoost; // Add source term to boost the frame to the cloud frame (only called if <problem> user_srcs = true in the input file)
    user_srcs_func  = ClumpsAllSrcTerms; // enrol a wrapper instead of CloudFrameBoost directly as earlier, see the above comment.(only called if <problem> user_srcs = true) 
    user_bcs_func = WindInflowBC;
    user_hist_func = ClumpsHistory;   // needs <problem> user_hist = true
    pgen_final_func = XageFinal; 


    // added: recover the accumulated frame velocity. On a fresh start this is 0; on restart it is read back from the parameter dump in the .rst header,
    // which CloudFrameBoost keeps updated through ppin_g->SetReal(...)
    ppin_g   = pin;
    vframe_x = pin->GetOrAddReal("problem","vframe_x",0.0); 

    MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
    if (pmbp->phydro == nullptr) {
        std::cout << "FATAL ERROR: clumps requires a <hydro> block." << std::endl;
        exit(EXIT_FAILURE);
    }

    xage::Init(pin, pmbp);

    const int nscal_needed = xage::P.on ? 2 : 1;
    if (pmbp->phydro->nscalars != nscal_needed) {
        std::cout << "FATAL ERROR: clumps needs <hydro>/nscalars = " << nscal_needed
                  << (xage::P.on ? " (cloud fraction C + X-ray age)" : " (cloud fraction C)")
                  << ", got " << pmbp->phydro->nscalars << std::endl;
        exit(EXIT_FAILURE);
    }
    if (xage::P.on && xage::P.n != 1) {
        std::cout << "FATAL ERROR: set <problem>/xage_scalar = 1; scalar 0 is the cloud "
                  << "fraction C used by CloudFrameBoost." << std::endl;
        exit(EXIT_FAILURE);
    }

    // Do nothing else on restart: initial conditions already set.
    if (restart) return;

    Real gm1     = (pmbp->phydro->peos->eos_data.gamma) - 1.0;
    int nfluid   = pmbp->phydro->nhydro;
    int nscalars = pmbp->phydro->nscalars;
    const int ix_age = xage::P.on ? xage::P.ix : -1;

    // Capture mesh indices.
    auto &indcs = pmy_mesh_->mb_indcs;
    int &is = indcs.is;
    int &ie = indcs.ie;
    int &js = indcs.js;
    int &je = indcs.je;
    int &ks = indcs.ks;
    int &ke = indcs.ke;
    auto &size = pmbp->pmb->mb_size;
    // Hydro data.
    auto &w0 = pmbp->phydro->w0;

    par_for("clumps_in_cocoon", DevExeSpace(), 0, (pmbp->nmb_thispack - 1), ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {

        Real dens, pres, vx , vy, vz;

        // Calculating the cell center coordinates
        Real &x1min = size.d_view(m).x1min;
        Real &x1max = size.d_view(m).x1max;
        int nx1 = indcs.nx1;
        Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
        Real &x2min = size.d_view(m).x2min;
        Real &x2max = size.d_view(m).x2max;
        int nx2 = indcs.nx2;
        Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
        Real &x3min = size.d_view(m).x3min;
        Real &x3max = size.d_view(m).x3max;
        int nx3 = indcs.nx3;
        Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);

        Real dx1 = x1v - x1cloud;
        Real dx2 = x2v - x2cloud;
        Real dx3 = x3v - x3cloud;

        Real r = sqrt(dx1*dx1 + dx2*dx2 + dx3*dx3);

        Real f_cl =  0.5*(1.0 - tanh((r - rcloud)/acloud));

        dens = rho_hot + f_cl*(rho_cl - rho_hot);
        vx = v_wind*(1.0 - f_cl);
        vy = 0.0;
        vz = 0.0;
        pres = p_in;

        // setting primitives
        w0(m,IDN,k,j,i) = dens;
        w0(m,IEN,k,j,i) = pres/gm1;
        w0(m,IVX,k,j,i) = vx;
        w0(m,IVY,k,j,i) = vy;
        w0(m,IVZ,k,j,i) = vz;

        // setting scalars
        for (int n = nfluid; n < nfluid + nscalars; ++n) {
            w0(m, n, k, j, i) = (n == ix_age) ? 0.0 : f_cl;   // [XAGE] age starts at 0
            // was: w0(m, n, k, j, i) = f_cl;
        }
    
    });

    // Convert primitives to conserved
    auto &u0 = pmbp->phydro->u0;
    pmbp->phydro->peos->PrimToCons(w0, u0, is, ie, js, je, ks, ke);


    // Initialize particles if enabled

    if (pmbp->ppart != nullptr) {
        auto &u0p    = pmbp->phydro->u0;
        auto &w0p    = pmbp->phydro->w0;
        auto &mbsize = pmbp->pmb->mb_size;
        auto &mblev  = pmbp->pmb->mb_lev;
        const int gids_ = pmbp->gids;
        const int nmbp  = pmbp->nmb_thispack;
        const int is_ = indcs.is, js_ = indcs.js, ks_ = indcs.ks;
        const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
        const int nji = nx2*nx1, nkji = nx3*nx2*nx1, nmkji = nmbp*nkji;
        const int cscal = nfluid;          // scalar 0 = cloud fraction C

        // 1. total gas mass (all ranks) -> mass per tracer
        Real mtot = 0.0;
        Kokkos::parallel_reduce("part_mtot", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
        KOKKOS_LAMBDA(const int idx, Real &sum) {
            const int m = idx/nkji;
            const int k = (idx - m*nkji)/nji + ks_;
            const int j = (idx - m*nkji - (k-ks_)*nji)/nx1 + js_;
            const int i = (idx - m*nkji - (k-ks_)*nji - (j-js_)*nx1) + is_;
            sum += u0p(m,IDN,k,j,i)*mbsize.d_view(m).dx1*mbsize.d_view(m).dx2*mbsize.d_view(m).dx3;
        }, Kokkos::Sum<Real>(mtot));
#if MPI_PARALLEL_ENABLED
        MPI_Allreduce(MPI_IN_PLACE, &mtot, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
        const Real ntarget = pin->GetOrAddReal("particles","target_count",1.0e6);
        const Real mp = mtot/ntarget;

        // 2. tracers per cell: mean rho*V/m_p, stochastic rounding -> equal mass, and the
        //    total is exactly unbiased (E[sum m_p] = total gas mass)
        DualArray2D<int> npz("part_npz", nmkji, 2);
        Kokkos::Random_XorShift64_Pool<> rpool(gids_ + 2718281);
        par_for("part_count", DevExeSpace(), 0, nmkji-1,
        KOKKOS_LAMBDA(const int idx) {
            const int m = idx/nkji;
            const int k = (idx - m*nkji)/nji + ks_;
            const int j = (idx - m*nkji - (k-ks_)*nji)/nx1 + js_;
            const int i = (idx - m*nkji - (k-ks_)*nji - (j-js_)*nx1) + is_;
            const Real vol = mbsize.d_view(m).dx1*mbsize.d_view(m).dx2*mbsize.d_view(m).dx3;
            const Real nbar = u0p(m,IDN,k,j,i)*vol/mp;
            int n = static_cast<int>(nbar);
            auto rg = rpool.get_state();
            if (rg.frand() < nbar - static_cast<Real>(n)) n += 1;
            rpool.free_state(rg);
            npz.d_view(idx,0) = n;
        });

        // 3. host prefix sum -> first slot of each cell
        npz.template modify<DevExeSpace>();
        npz.template sync<HostMemSpace>();
        int nthis = 0;
        for (int idx=0; idx<nmkji; ++idx) {
            npz.h_view(idx,1) = nthis;
            nthis += npz.h_view(idx,0);
        }
        npz.template modify<HostMemSpace>();
        npz.template sync<DevMemSpace>();

        // 4. allocate and place (tags are assigned later by the Mesh)
        pmbp->ppart->ReallocateParticles(nthis);
        auto &pr = pmbp->ppart->prtcl_rdata;
        auto &pi = pmbp->ppart->prtcl_idata;
        const int nr = pmbp->ppart->nrdata, ni = pmbp->ppart->nidata;
        par_for("part_place", DevExeSpace(), 0, nmkji-1,
        KOKKOS_LAMBDA(const int idx) {
            const int n = npz.d_view(idx,0);
            if (n == 0) return;
            const int m = idx/nkji;
            const int k = (idx - m*nkji)/nji + ks_;
            const int j = (idx - m*nkji - (k-ks_)*nji)/nx1 + js_;
            const int i = (idx - m*nkji - (k-ks_)*nji - (j-js_)*nx1) + is_;
            const Real x = CellCenterX(i-is_, nx1, mbsize.d_view(m).x1min, mbsize.d_view(m).x1max);
            const Real y = CellCenterX(j-js_, nx2, mbsize.d_view(m).x2min, mbsize.d_view(m).x2max);
            const Real z = CellCenterX(k-ks_, nx3, mbsize.d_view(m).x3min, mbsize.d_view(m).x3max);
            const int p0 = npz.d_view(idx,1);
            for (int q=0; q<n; ++q) {
                const int p = p0 + q;
                for (int r=0; r<nr; ++r) {pr(r,p) = 0.0;}
                for (int r=0; r<ni; ++r) {pi(r,p) = 0;}
                pr(IPX,p) = x;
                pr(IPY,p) = y;
                pr(IPZ,p) = z;
                pr(IPM,p) = mp;                   // equal mass
                pi(PGID,p) = gids_ + m;
                pi(PLASTMOVE,p) = 0;              // active
                pi(PLASTLEVEL,p) = mblev.d_view(m);
            }
        });

        // 5. hand m_p to the injector and to the restart files
        pmbp->ppart->inject_mass = mp;
        pin->SetReal("particles","inject_mass", mp);

        // 6. report: total, and how many start in the cloud (C > 0.5)
        int ncl = 0;
        Kokkos::parallel_reduce("part_ncloud", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
        KOKKOS_LAMBDA(const int idx, int &c) {
            const int m = idx/nkji;
            const int k = (idx - m*nkji)/nji + ks_;
            const int j = (idx - m*nkji - (k-ks_)*nji)/nx1 + js_;
            const int i = (idx - m*nkji - (k-ks_)*nji - (j-js_)*nx1) + is_;
            if (w0p(m,cscal,k,j,i) > 0.5) c += npz.d_view(idx,0);
        }, Kokkos::Sum<int>(ncl));
        int ntot = nthis;
#if MPI_PARALLEL_ENABLED
        MPI_Allreduce(MPI_IN_PLACE, &ncl, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &ntot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
        if (global_variable::my_rank == 0) {
            std::cout << "[PART] equal-mass tracers: m_p = " << mp << "  (M_gas = " << mtot
                      << ")  N = " << ntot << "  in cloud (C>0.5) = " << ncl
                      << "  inject = " << (pmbp->ppart->inject_on ? "on" : "off")
                      << std::endl;
        }
    }
}

// CloudFrameBoost: source term to boost the frame to the cloud frame
void CloudFrameBoost(Mesh *pm, const Real bdt) {
    
    if (bdt > 0.75*pm->dt) return;
    MeshBlockPack *pmbp = pm->pmb_pack;
    
    if (pmbp->phydro == nullptr) {
    std::cout << "WARNING: phydro is null, returning immediately" << std::endl;
    return;
    }

    auto &indcs = pm->mb_indcs;
    int is = indcs.is, ie = indcs.ie;
    int js = indcs.js, je = indcs.je;
    int ks = indcs.ks, ke = indcs.ke;
    int nmb1 = pmbp->nmb_thispack - 1;

    auto &size = pmbp->pmb->mb_size;
    auto &w0   = pmbp->phydro->w0;  // primitives (rho, vx, vy, vz, P)
    auto &u0   = pmbp->phydro->u0;  // conserved (rho, mx, my, mz, E)

    const int cloud_scalar = pmbp->phydro->nhydro; 

    Real cl_mass = 0.0;
    Real cl_px   = 0.0;

    Kokkos::parallel_reduce("CloudFrameBoost_mass",
        Kokkos::MDRangePolicy<Kokkos::Rank<4>>(
            {0, ks, js, is}, {nmb1 + 1, ke + 1, je + 1, ie + 1}),
        KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &sum) {
        const Real dvol = size.d_view(m).dx1 * size.d_view(m).dx2 * size.d_view(m).dx3;
        sum += w0(m, IDN, k, j, i) * w0(m, cloud_scalar, k, j, i) * dvol;
        }, Kokkos::Sum<Real>(cl_mass));

    Kokkos::parallel_reduce("CloudFrameBoost_px",
        Kokkos::MDRangePolicy<Kokkos::Rank<4>>(
            {0, ks, js, is}, {nmb1 + 1, ke + 1, je + 1, ie + 1}),
        KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &sum) {
        const Real dvol = size.d_view(m).dx1 * size.d_view(m).dx2 * size.d_view(m).dx3;
        sum += w0(m, IDN, k, j, i) * w0(m, cloud_scalar, k, j, i) * dvol * w0(m, IVX, k, j, i);
        }, Kokkos::Sum<Real>(cl_px));

    Kokkos::fence();

    #if MPI_PARALLEL_ENABLED
        Real sendbuf[2] = {cl_mass, cl_px};
        Real recvbuf[2];

        MPI_Allreduce(sendbuf, recvbuf, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);

        cl_mass = recvbuf[0];
        cl_px   = recvbuf[1];
    #endif
    
    cl_mass_g = cl_mass; // store the latest total cloud mass in a global variable, so it can be written to history
    
    if (cl_mass <= 1.0e-20) {
    return;
    }

    const Real vcloud_x = cl_px / cl_mass;

    if (std::abs(vcloud_x) <= 1.0e-14) {
        return;
    }

    const Real vshift = vcloud_x;

    par_for("cloud_frame_boost", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    
        const Real rho = u0(m, IDN, k, j, i);
        const Real im1 = u0(m, IM1, k, j, i);

        u0(m, IM1, k, j, i) = im1 - rho*vshift;
        u0(m, IEN, k, j, i) = u0(m, IEN, k, j, i) - vshift*im1 + 0.5*rho*vshift*vshift;
    });

    Kokkos::fence();

    vframe_x += vshift;

    ppin_g->SetReal("problem", "vframe_x", vframe_x); // keep vframe_x in the ParameterInput so the next .rst file carries it (the restart header dumps the current pin).
  
}

void WindInflowBC(Mesh *pm) {
    auto &indcs = pm->mb_indcs;
    const int ng = indcs.ng;
    const int is = indcs.is;
    // full transverse extent INCLUDING ghost cells, so the corners get filled too
    const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
    const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;

    MeshBlockPack *pmbp = pm->pmb_pack;
    auto &mbbcs = pmbp->pmb->mb_bcs;
    auto &u0 = pmbp->phydro->u0;

    const Real gm1     = pmbp->phydro->peos->eos_data.gamma - 1.0;
    const int nfluid   = pmbp->phydro->nhydro;
    const int nscalars = pmbp->phydro->nscalars;
    const int nmb1     = pmbp->nmb_thispack - 1;

    // copy host globals into local constants so the device lambda captures them by value
    const Real d_in  = rhohot_g;
    const Real e_in  = press_g/gm1;            // internal energy density of the wind
    const Real vx_in = vwind_lab - vframe_x;   // wind speed in the current (cloud) frame

    par_for("wind_inflow_x1", DevExeSpace(), 0, nmb1, 0, (n3 - 1), 0, (n2 - 1),
    KOKKOS_LAMBDA(const int m, const int k, const int j) {
        if (mbbcs.d_view(m, BoundaryFace::inner_x1) == BoundaryFlag::user) {
            for (int n = 0; n < ng; ++n) {
                const int i = is - n - 1;
                u0(m, IDN, k, j, i) = d_in;
                u0(m, IM1, k, j, i) = d_in*vx_in;
                u0(m, IM2, k, j, i) = 0.0;
                u0(m, IM3, k, j, i) = 0.0;
                u0(m, IEN, k, j, i) = e_in + 0.5*d_in*vx_in*vx_in;
                for (int nvar = nfluid; nvar < nfluid + nscalars; ++nvar) {
                    u0(m, nvar, k, j, i) = 0.0;   // conserved scalar = rho*C = 0 in the wind
                }
            }
        }
    });
}

void ClumpsHistory(HistoryData *pdata, Mesh *pm) {
    const bool root = (global_variable::my_rank == 0);

    pdata->nhist = 5;                          
    pdata->label[0] = "vframe_x";
    pdata->label[1] = "cl_mass";
    pdata->label[2] = "cl_M";                  // sum rho*C*dV
    pdata->label[3] = "cl_Mx";                 // sum rho*C*x*dV  (x_cen = cl_Mx/cl_M)
    pdata->label[4] = "x_head";                // upstream-most cell with C>0.5, rho>0.1*rho_cl
    pdata->hdata[0] = root ? vframe_x  : 0.0;
    pdata->hdata[1] = root ? cl_mass_g : 0.0;

    // centroid of the rho*C gas and position of the cloud head.
    // If the frame boost works, x_cen = cl_Mx/cl_M stays ~constant; x_head may drift.
    auto &indcs = pm->mb_indcs;
    auto &size  = pm->pmb_pack->pmb->mb_size;
    auto &w0    = pm->pmb_pack->phydro->w0;
    const int cs  = pm->pmb_pack->phydro->nhydro;      // cloud scalar C
    const int is = indcs.is, js = indcs.js, ks = indcs.ks, nx1 = indcs.nx1;
    const int nmb = pm->pmb_pack->nmb_thispack;
    const Real rcut = 0.1*rhocl_g;

    Real sM = 0.0, sMx = 0.0, xh = 1.0e30;
    auto pol = Kokkos::MDRangePolicy<Kokkos::Rank<4>>(
        {0, ks, js, is}, {nmb, indcs.ke+1, indcs.je+1, indcs.ie+1});

    Kokkos::parallel_reduce("hist_M", pol,
    KOKKOS_LAMBDA(int m, int k, int j, int i, Real &s) {
        s += w0(m,IDN,k,j,i)*w0(m,cs,k,j,i)
           * size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    }, Kokkos::Sum<Real>(sM));

    Kokkos::parallel_reduce("hist_Mx", pol,
    KOKKOS_LAMBDA(int m, int k, int j, int i, Real &s) {
        Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        s += x*w0(m,IDN,k,j,i)*w0(m,cs,k,j,i)
           * size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    }, Kokkos::Sum<Real>(sMx));

    Kokkos::parallel_reduce("hist_head", pol,
    KOKKOS_LAMBDA(int m, int k, int j, int i, Real &mn) {
        if (w0(m,cs,k,j,i) > 0.5 && w0(m,IDN,k,j,i) > rcut) {
            Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
            if (x < mn) mn = x;
        }
    }, Kokkos::Min<Real>(xh));

#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &xh, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
#endif
    if (xh > 1.0e29) xh = 0.0;                 // no cold cloud cell found

    pdata->hdata[2] = sM;                      // per-rank sums, added over ranks by AthenaK
    pdata->hdata[3] = sMx;
    pdata->hdata[4] = root ? xh : 0.0;         // already global after the MIN reduce
}

void ClumpsAllSrcTerms(Mesh *pm, const Real bdt) {
    CloudFrameBoost(pm, bdt);
    xage::Source(pm, bdt);     // returns immediately if <problem>/xage = false
}

void XageFinal(ParameterInput *pin, Mesh *pm) {
    xage::Finalize(pm);
}





