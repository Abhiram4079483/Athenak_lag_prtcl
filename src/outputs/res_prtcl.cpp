//========================================================================================  // NOLINT(whitespace/line_length)
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================  // NOLINT(whitespace/line_length)
//! \file res_prtcl.cpp
//! \brief writes particle restart data in binary format.
//!
//! [RST] changed: new format (magic 43), read back by Particles::ReadParticleRestart():
//!   - Header: 8 int64_t values
//!       [0] magic number 43   [1] ntot = number of tracers in the file
//!       [2] nrdata            [3] nidata
//!       [4] ncycle            [5] number of ranks that wrote the file
//!       [6] time (the 8 bytes of a double)
//!       [7] next free tag: above every tag used so far in the run, including tracers
//!           that left the domain (which are not written). [RST] was: 0 (reserved)
//!   - Data: nrdata + nidata columns of ntot doubles each, in this order:
//!       prtcl_rdata(0..nrdata-1), then prtcl_idata(0..nidata-1) (integers stored as
//!       doubles, exact below 2^53). Within each column the tracers of rank 0 come
//!       first, then rank 1, and so on.
//!   - Only active tracers (PLASTMOVE >= 0) are written; frozen slots are not tracers.
//!   - The per-rank counts are computed here from nprtcl_thispack, not taken from
//!     Mesh::nprtcl_total / nprtcl_eachrank, which are not updated when [INJECT] grows
//!     the particle arrays.
//!   - A line with the column sums is printed; the reader prints the same sums.
//! With single_file_per_rank each rank writes a self-contained file (ntot = its own
//! tracers); the reader does not read those.
//!
//! was (old format, magic 42):
//!   - Header: 2 int64_t values (magic number 42, total particle count)
//!   - Data: 6 double/Real arrays (all as Real/double to avoid type issues)
//!     - gid[nparticles]      : MeshBlock global ID (double)
//!     - tag[nparticles]      : Particle tag (double)
//!     - plastmove[nparticles]: Last move status (double, -1 = frozen/deleted)
//!     - x[nparticles]        : X position (double)
//!     - y[nparticles]        : Y position (double)
//!     - z[nparticles]        : Z position (double)
//! Note: Random seeds are NOT stored - they are computed deterministically from tag+ncycle  // NOLINT(whitespace/line_length)
//! Data over multiple MeshBlocks and MPI ranks is written to a single file using MPI-IO.

#include <sys/stat.h>  // mkdir
#include <vector>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <cstdint>   // [RST] added
#include <cstring>   // [RST] added: memcpy

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "particles/particles.hpp"
#include "outputs.hpp"
#if MPI_PARALLEL_ENABLED
#include <mpi.h>     // [RST] added
#endif

//----------------------------------------------------------------------------------------  // NOLINT(whitespace/line_length)
// ctor: also calls BaseTypeOutput base class constructor

ParticleRestartOutput::ParticleRestartOutput(ParameterInput *pin, Mesh *pm,
                                             OutputParameters op) :
  BaseTypeOutput(pin, pm, op) {
  // create new directory for this output
  mkdir("prst",0775);
  bool single_file_per_rank = op.single_file_per_rank;
  if (single_file_per_rank) {
    char rank_dir[20];
    std::snprintf(rank_dir, sizeof(rank_dir), "prst/rank_%08d/", global_variable::my_rank);  // NOLINT(whitespace/line_length)
    mkdir(rank_dir, 0775);
  }
}

//----------------------------------------------------------------------------------------  // NOLINT(whitespace/line_length)
// ParticleRestartOutput::LoadOutputData()
// [RST] changed: copies the ACTIVE particles (all nrdata + nidata fields) to host arrays.
// was: copied npout_thisrank = pm->nprtcl_thisrank particles with a deep_copy of the whole
//      device arrays, which aborts when the arrays are larger than that count (they are
//      after [INJECT] grows them, until the next particle exchange), and took
//      npout_total from pm->nprtcl_total, which is never updated after the first step.

void ParticleRestartOutput::LoadOutputData(Mesh *pm) {
  particles::Particles *pp = pm->pmb_pack->ppart;
  const int nr = pp->nrdata, ni = pp->nidata;
  const int np = pp->nprtcl_thispack;
  auto h_r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pp->prtcl_rdata);
  auto h_i = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pp->prtcl_idata);
  int nact = 0;
  for (int p=0; p<np; ++p) {
    if (h_i(PLASTMOVE,p) >= 0) {++nact;}
  }
  Kokkos::realloc(outpart_rdata, nr, nact);
  Kokkos::realloc(outpart_idata, ni, nact);
  int q = 0;
  for (int p=0; p<np; ++p) {
    if (h_i(PLASTMOVE,p) < 0) continue;
    for (int c=0; c<nr; ++c) {outpart_rdata(c,q) = h_r(c,p);}
    for (int c=0; c<ni; ++c) {outpart_idata(c,q) = h_i(c,p);}
    ++q;
  }
  npout_thisrank = nact;
  npout_total = nact;   // global value set in WriteOutputFile
}

//----------------------------------------------------------------------------------------  // NOLINT(whitespace/line_length)
//! \fn void ParticleRestartOutput::WriteOutputFile(Mesh *pm)
//! \brief [RST] changed: writes the magic-43 format described at the top of this file.
//! was: magic 42, six columns (gid, tag, plastmove, x, y, z), offsets from
//!      pm->nprtcl_eachrank / pm->nprtcl_total.

void ParticleRestartOutput::WriteOutputFile(Mesh *pm, ParameterInput *pin) {
  // create filename: "prst/file_basename"."file_id"."XXXXX".prtclrst
  // or "prst/rank_YYYYYYY/file_basename"."file_id"."XXXXX".prtclrst for single_file_per_rank  // NOLINT(whitespace/line_length)
  // where XXXXX = 5-digit file_number
  // where YYYYYYY = 8-digit rank number
  bool single_file_per_rank = out_params.single_file_per_rank;
  std::string fname;
  char number[6];
  std::snprintf(number, sizeof(number), "%05d", out_params.file_number);

  fname.assign("prst/");
  if (single_file_per_rank) {
    char rank_dir[20];
    std::snprintf(rank_dir, sizeof(rank_dir), "rank_%08d/", global_variable::my_rank);
    fname.append(rank_dir);
  }
  fname.append(out_params.file_basename);
  if (!out_params.file_id.empty()) {
    fname.append(".");
    fname.append(out_params.file_id);
  }
  fname.append(".");
  if (out_params.gid >= 0) {
    fname.append(std::to_string(out_params.gid));
    fname.append(".");
  }
  fname.append(number);
  fname.append(".prtclrst");

  particles::Particles *pp = pm->pmb_pack->ppart;
  const int nr = pp->nrdata, ni = pp->nidata;
  const int ncols = nr + ni;
  const int nranks = global_variable::nranks;
  const int myrank = global_variable::my_rank;

  // per-rank counts of active tracers (computed here, see LoadOutputData)
  std::vector<int> each(nranks, 0);
  each[myrank] = npout_thisrank;
#if MPI_PARALLEL_ENABLED
  MPI_Allgather(&npout_thisrank, 1, MPI_INT, each.data(), 1, MPI_INT, MPI_COMM_WORLD);
#endif
  int64_t ntot = 0, myoff = 0;
  int npout_min = each[0];
  for (int n=0; n<nranks; ++n) {
    if (n < myrank) {myoff += each[n];}
    ntot += each[n];
    npout_min = std::min(npout_min, each[n]);
  }
  if (single_file_per_rank) {      // self-contained file per rank
    ntot = npout_thisrank;
    myoff = 0;
  }
  npout_total = static_cast<int>(ntot);

  // [RST] added: first tag never used in the run (max over ranks), stored in header[7] so
  // the restarted run never reuses the tag of a tracer that has left the domain
  int tag_next = pp->LocalNextFreeTag();
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &tag_next, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif

  IOWrapper partfile;
  partfile.Open(fname.c_str(), IOWrapper::FileMode::write, single_file_per_rank);

  // header
  const std::size_t hbytes = 8*sizeof(int64_t);
  if (myrank == 0 || single_file_per_rank) {
    // [RST] changed: header[7] = tag_next. was: {43, ntot, nr, ni, ncycle, nranks, 0, 0}
    int64_t header[8] = {43, ntot, nr, ni, pm->ncycle, nranks, 0, tag_next};
    double t = static_cast<double>(pm->time);
    std::memcpy(&header[6], &t, sizeof(double));
    if (partfile.Write_any_type(header, hbytes, "byte", single_file_per_rank) != hbytes) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
          << std::endl << "header not written correctly to particle restart file"
          << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  // columns: collective write of the part every rank has, then the remainder
  std::vector<double> rdata((npout_thisrank > 0) ? npout_thisrank : 1);
  std::vector<double> lsum(ncols + 1, 0.0);
  for (int c=0; c<ncols; ++c) {
    for (int p=0; p<npout_thisrank; ++p) {
      rdata[p] = (c < nr) ? static_cast<double>(outpart_rdata(c,p))
                          : static_cast<double>(outpart_idata(c - nr,p));
      lsum[c] += rdata[p];
    }
    std::size_t myoffset = hbytes + (static_cast<int64_t>(c)*ntot + myoff)*sizeof(double);
    if (partfile.Write_any_type_at_all(rdata.data(), npout_min, myoffset, "double",
                                       single_file_per_rank) !=
        static_cast<std::size_t>(npout_min)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
          << std::endl << "column " << c << " not written correctly to particle restart "
          << "file" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    myoffset += sizeof(double)*npout_min;
    int nremain = npout_thisrank - npout_min;
    if (nremain > 0) {
      if (partfile.Write_any_type_at(&(rdata[npout_min]), nremain, myoffset, "double",
                                     single_file_per_rank) !=
          static_cast<std::size_t>(nremain)) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
            << std::endl << "column " << c << " not written correctly to particle "
            << "restart file" << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
  }
  partfile.Close(single_file_per_rank);

  // column sums (the reader prints the same line on restart)
  lsum[ncols] = static_cast<double>(npout_thisrank);
  std::vector<double> gsum(ncols + 1, 0.0);
#if MPI_PARALLEL_ENABLED
  MPI_Reduce(lsum.data(), gsum.data(), ncols + 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
#else
  gsum = lsum;
#endif
  if (myrank == 0) {
    // [RST] changed: also prints the next free tag
    std::printf("[RST] wrote %.0f tracers to %s (cycle %d t = %.10e, next free tag %d)\n",
                gsum[ncols], fname.c_str(), pm->ncycle, static_cast<double>(pm->time),
                tag_next);
    std::printf("[RST]   column sums: real");
    for (int c=0; c<nr; ++c) {std::printf(" %.10e", gsum[c]);}
    std::printf("  int");
    for (int c=nr; c<ncols; ++c) {std::printf(" %.0f", gsum[c]);}
    std::printf("\n");
    std::fflush(stdout);
  }

  // increment counters
  out_params.file_number++;
  if (out_params.last_time < 0.0) {
    out_params.last_time = pm->time;
  } else {
    out_params.last_time += out_params.dt;
  }
  pin->SetInteger(out_params.block_name, "file_number", out_params.file_number);
  pin->SetReal(out_params.block_name, "last_time", out_params.last_time);

  return;
}
