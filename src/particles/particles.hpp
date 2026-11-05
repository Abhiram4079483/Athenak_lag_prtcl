#ifndef PARTICLES_PARTICLES_HPP_
#define PARTICLES_PARTICLES_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file particles.hpp
//  \brief definitions for Particles class

#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"
#include "bvals/bvals.hpp"

#include <Kokkos_Random.hpp>

// forward declarations

// constants that enumerate ParticlesPusher options
enum class ParticlesPusher {drift, leap_frog, lagrangian_tracer, lagrangian_mc, ito_2};

// constants that enumerate ParticleTypes
enum class ParticleType {cosmic_ray, lagrangian_tracer};

//----------------------------------------------------------------------------------------
//! \struct ParticlesTaskIDs
//  \brief container to hold TaskIDs of all particles tasks

struct ParticlesTaskIDs {
  TaskID push;
  TaskID newgid;
  TaskID count;
  TaskID irecv;
  TaskID sendp;
  TaskID recvp;
  TaskID csend;
  TaskID crecv;
  TaskID mradj;
  TaskID track;   // [TRACK] per-timestep history of selected tracers
  TaskID inject;  // [INJECT] add equal-mass tracers where mass flows in through a boundary
  TaskID rstread; // [RST] added: read the particle restart file before the first push
};

namespace particles {

//----------------------------------------------------------------------------------------
//! \class Particles

class Particles {
  friend class ParticlesBoundaryValues;
 public:
  Particles(MeshBlockPack *ppack, ParameterInput *pin);
  ~Particles();

  // data
  ParticleType particle_type;
  int nprtcl_thispack;             // number of particles this MeshBlockPack
  int nrdata, nidata;
//  DvceArray1D<int>  prtcl_gid;     // GID of MeshBlock containing each par
//  DvceArray2D<Real> prtcl_pos;     // positions
//  DvceArray2D<Real> prtcl_vel;     // velocities
  DvceArray2D<Real> prtcl_rdata;   // real number properties each particle (x,v,etc.)
  DvceArray2D<int>  prtcl_idata;   // integer properties each particle (gid, tag, etc.)
  Real dtnew;

  Real min_radius;  // particles that enter within this radius will not be updated
  int64_t random_seed;  // base random seed for particle random number generation

  ParticlesPusher pusher;

  // Boundary communication buffers and functions for particles
  ParticlesBoundaryValues *pbval_part;

  // container to hold names of TaskIDs
  ParticlesTaskIDs id;

  // [TRACK] per-timestep temperature history of a few selected tracers
  bool track_on;                 // write the history file?
  int  track_n;                  // number of tracers requested
  int  track_dcycle;             // write every track_dcycle cycles (1 = every step)
  Real track_y0;                 // interface position used to pick tracers
  Real track_dist;               // pick tracers within track_dist cells of track_y0
  Real track_temp_unit;          // converts code P/rho to Kelvin
  Real track_sel_tmin;           // if > 0: pick only tracers with T >= this [K]
  bool track_selected = false;   // tracers chosen yet?
  int  track_nsel = 0;           // number of tracers actually chosen
  std::vector<int>  track_tags_host;  // their tags (host copy, for writing)
  DvceArray1D<int>  track_tags;       // their tags (device copy, for lookup)
  DvceArray2D<Real> track_rec;        // one step of data for each tracer
  std::FILE *track_fp = nullptr;      // history file (rank 0 only)

  // [TRACK] band entry/exit log for ALL tracers (entry time kept in prtcl_rdata(IPTIN))
  bool track_events;             // write the entry/exit log?
  Real track_tlo, track_thi;     // band limits [K]
  bool track_events_init = false;     // IPTIN initialised yet?
  bool track_events_raw;              // also write every visit (large files!)
  DvceArray2D<Real> track_evbuf;      // exits found this step: (tag, t_in, t_out, side)
  Kokkos::View<int, DevMemSpace> track_evcount;  // number of exits this step
  std::FILE *track_evfp = nullptr;    // raw event file (one per rank)

  // [TRACK] running histogram of residence times, split into classes by entry and
  // exit side.
  // [BND] changed: 9 classes instead of 4. Sides are hot (0), cold (1) and boundary (2):
  //   entry "boundary" = tracer was injected while already in the band,
  //   exit  "boundary" = tracer left the domain (and was frozen) while in the band.
  //   class = 3*entry + exit:
  //     0 hot->hot   1 hot->cold   2 hot->bnd
  //     3 cold->hot  4 cold->cold  5 cold->bnd
  //     6 bnd->hot   7 bnd->cold   8 bnd->bnd
  // was: 4 classes (0 hot->hot, 1 hot->cold, 2 cold->hot, 3 cold->cold); visits that
  //      ended at the domain boundary or started with an in-band injection were dropped.
  static constexpr int track_ncls = 9;  // [BND] added
  int  track_hist_nbins;              // number of log-spaced bins
  Real track_hist_rmin, track_hist_rmax;  // bin range in code time
  Real track_hist_dt;                 // write (and reset) the histogram this often
  Real track_hist_next = -1.0;        // time of the next write
  // [BND] (2*track_ncls, nbins): rows 0-8 counts, rows 9-17 mass
  // was: (8, nbins): rows 0-3 counts, rows 4-7 mass
  DvceArray2D<Real> track_hist;
  std::FILE *track_histfp = nullptr;  // histogram file (rank 0 only)

  // [AGE] added: all members and functions down to WriteAgeHistogram are new.
  // Current-age diagnostics for the visit-duration vs age comparison,
  // accumulated every step (weight dt) and written with reshist to <basename>.agehist.txt.
  // Same log bins as reshist / xagehist. Curves (A = reshist, E = xagehist):
  //   B  tracer current-age histogram, weight m_p*dt
  //   C  age PDF predicted from completed visits: each visit adds m_j*|bin intersect [0,tau_j)|
  //      (per class, like reshist), i.e. the survival-function integral over each bin
  //   D  histogram of particle-derived cell-mean ages over band cells, weighted by
  //      M_c*dt and by (tracer mass in cell)*dt
  bool track_agehist = false;         // <particles>/track_agehist
  DvceArray1D<Real> track_age;        // accumulators, layout in AgeOff* below
  DvceArray5D<Real> track_cellsum;    // (nmb, 4, nx3, nx2, nx1): in-band tracer sums
                                      //   m, m*a, m*a^2 (known age), m (unknown age)
  std::FILE *track_agefp = nullptr;   // age histogram file (rank 0 only)
  // offsets into track_age
  static constexpr int age_nB = 4;    // B scalars: M, M*a, M*a^2, M_unknown_age
  static constexpr int age_nD = 7;    // D scalars, see WriteAgeHistogram header
  int AgeOffD() const {return age_nB + track_hist_nbins;}
  int AgeOffC() const {return AgeOffD() + age_nD + 2*track_hist_nbins;}
  int AgeSize() const {return AgeOffC() + track_ncls*track_hist_nbins;}
  void AccumulateCellMeanAges(Real dt);  // [AGE] curve D
  void WriteAgeHistogram(Real t_end, Real interval);   // [AGE]

  // [INJECT] equal-mass tracers injected wherever gas flows IN through a physical
  // (non-periodic) domain boundary, so the tracer field keeps following the gas mass.
  // Uses the same time-integrated face mass flux (uflxidnsaved) as the MC pusher.
  bool inject_on = false;             // <particles>/inject
  Real inject_mass = 0.0;             // mass per tracer [code units]; set by the pgen,
                                      // read back from <particles>/inject_mass on restart
  Real inject_grow = 0.1;             // grow arrays by this fraction when out of free slots
  int  inject_diag_dcycle = 1000;     // print injection rates every this many cycles
  bool inject_init = false;           // tag base computed yet?
  bool inject_warned = false;         // warned about inject_mass = 0?
  bool inject_tag_warned = false;     // [TAGCHK] warned that tags are near INT_MAX?
  int  inject_tag_base = 0;           // first tag free for injected tracers (all ranks)
  int  inject_tag_count = 0;          // tracers injected so far on this rank
  DvceArray4D<Real> inject_res1;      // fractional tracer carry on x1 faces (side,m,k,j)
  DvceArray4D<Real> inject_res2;      // ... on x2 faces (side,m,k,i)
  DvceArray4D<Real> inject_res3;      // ... on x3 faces (side,m,j,i)
  Real inject_mface[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};  // mass injected per face
  Real inject_ntot = 0.0;             // tracers injected since the last diagnostic line
  Real inject_tlast = -1.0;           // time of the last diagnostic line

  // [RST] added: particle restart. On a restart (Mesh ncycle > 0 when the Particles object
  // is built) the tracers are read from <particles>/restart_file by a task that runs once,
  // before the first push. was: nothing read the .prtclrst files back, so a restarted run
  // continued with the ppc*ncells zero-filled particles the constructor allocates.
  bool rst_is_restart = false;        // this run started from a restart file
  bool rst_pending = false;           // restart file not read yet
  std::string rst_file;               // <particles>/restart_file
  ParameterInput *rst_pin = nullptr;  // to clear restart_file once it has been read
  // [RST] added: first tag never used by any tracer of the run so far (including tracers
  // that left the domain, which are not in the restart file). Read from header[7] of the
  // particle restart file; 0 = unknown (old files). InjectAtBoundaries starts new tags at
  // or above it, so a tag is never given to two different tracers across a restart.
  int rst_tag_next = 0;
  int LocalNextFreeTag();             // this rank's bound; the writer takes the MPI max
  void ReadParticleRestart();
  TaskStatus ReadRestartTask(Driver *pdriver, int stage);

  // functions...
  void ReallocateParticles(int new_nprtcl_thispack);
  void CreateParticleTags(ParameterInput *pin);
  void AssembleTasks(std::map<std::string, std::shared_ptr<TaskList>> tl);
  TaskStatus Push(Driver *pdriver, int stage);
  TaskStatus NewGID(Driver *pdriver, int stage);
  TaskStatus SendCnt(Driver *pdriver, int stage);
  TaskStatus InitRecv(Driver *pdriver, int stage);
  TaskStatus SendP(Driver *pdriver, int stage);
  TaskStatus RecvP(Driver *pdriver, int stage);
  TaskStatus ClearSend(Driver *pdriver, int stage);
  TaskStatus ClearRecv(Driver *pdriver, int stage);
  TaskStatus AdjustMeshRefinement(Driver *pdriver, int stage);
  TaskStatus RecordTrack(Driver *pdriver, int stage);   // [TRACK]
  void SelectTrackedParticles();                        // [TRACK]
  void RecordTrackedHistory();                          // [TRACK]
  void RecordBandEvents();                              // [TRACK]
  void WriteResidenceHistogram(Real t_end);             // [TRACK]
  TaskStatus InjectAtBoundaries(Driver *pdriver, int stage);   // [INJECT]

  // ... for particle pushers
  void PushDrift();
  void PushLagrangianTracer();
  void PushLagrangianMC();
  void PushIto2();

 private:
  MeshBlockPack* pmy_pack;  // ptr to MeshBlockPack containing this Particles
  Kokkos::Random_XorShift64_Pool<> rand_pool64;
};

} // namespace particles
#endif // PARTICLES_PARTICLES_HPP_
