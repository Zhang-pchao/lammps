/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing authors: Gareth Tribello (Queens U, Belfast)
                         Pablo Piaggi (EPFL)
------------------------------------------------------------------------- */

#include "fix_plumed.h"

#include "atom.h"
#include "atom_masks.h"
#include "comm.h"
#include "compute.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "modify.h"
#include "pair.h"
#include "respa.h"
#include "timer.h"
#include "universe.h"
#include "update.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>

#include "plumed/wrapper/Plumed.h"

#if defined(__PLUMED_DEFAULT_KERNEL)
#define PLUMED_QUOTE_DIRECT(name) #name
#define PLUMED_QUOTE(macro) PLUMED_QUOTE_DIRECT(macro)
static const char plumed_default_kernel[] = "PLUMED_KERNEL=" PLUMED_QUOTE(__PLUMED_DEFAULT_KERNEL);
#endif

/* -------------------------------------------------------------------- */

using namespace LAMMPS_NS;
using namespace FixConst;

FixPlumed::FixPlumed(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), path_contraction_flag(0), path_contraction(1.0), p(nullptr),
    pimd_core(nullptr), last_pimd_update_step(-1), nlocal(-1), natoms(0),
    path_integral_mode(PATH_INTEGRAL_OFF), plumed_active(1), gatindex(nullptr), masses(nullptr),
    charges(nullptr), centroid_positions(nullptr), centroid_forces(nullptr),
    centroid_forces_all(nullptr), nlevels_respa(0), bias(0.0), c_pe(nullptr), c_press(nullptr),
    plumedNeedsEnergy(0), id_pe(nullptr), id_press(nullptr), id_pimd(nullptr)
{

  if (!atom->tag_enable) error->all(FLERR, "Fix plumed requires atom tags");

  if (atom->tag_consecutive() == 0) error->all(FLERR, "Fix plumed requires consecutive atom IDs");

  if (igroup != 0 && comm->me == 0)
    error->warning(FLERR, "Fix group for fix plumed is not 'all'. Group will be ignored.");

  const char *plumedfile = nullptr;
  const char *outfile = nullptr;
  for (int i = 3; i < narg; i += 2) {
    if (i + 1 >= narg) utils::missing_cmd_args(FLERR, "fix plumed", error);
    if (strcmp(arg[i], "plumedfile") == 0) {
      plumedfile = arg[i + 1];
    } else if (strcmp(arg[i], "outfile") == 0) {
      outfile = arg[i + 1];
    } else if (strcmp(arg[i], "path_integral") == 0) {
      if (strcmp(arg[i + 1], "off") == 0)
        path_integral_mode = PATH_INTEGRAL_OFF;
      else if (strcmp(arg[i + 1], "coordinate_mean") == 0)
        path_integral_mode = PATH_INTEGRAL_COORDINATE_MEAN;
      else if (strcmp(arg[i + 1], "cv_mean") == 0)
        path_integral_mode = PATH_INTEGRAL_CV_MEAN;
      else
        error->all(FLERR, "Unknown fix plumed path_integral value: {}", arg[i + 1]);
    } else if (strcmp(arg[i], "path_contraction") == 0) {
      if (path_contraction_flag)
        error->all(FLERR, "Fix plumed path_contraction may be specified only once");
      path_contraction = utils::numeric(FLERR, arg[i + 1], false, lmp);
      if (!std::isfinite(path_contraction) || path_contraction < 0.0 || path_contraction > 1.0)
        error->all(FLERR, "Fix plumed path_contraction must be finite and in [0,1]");
      path_contraction_flag = 1;
    } else if (strcmp(arg[i], "pimd_fix") == 0) {
      delete[] id_pimd;
      id_pimd = utils::strdup(arg[i + 1]);
    } else {
      error->all(FLERR, "Unknown fix plumed keyword: {}", arg[i]);
    }
  }
  if (path_integral_mode != PATH_INTEGRAL_OFF && id_pimd == nullptr)
    error->all(FLERR, "Fix plumed path_integral mode requires the pimd_fix keyword");
  if (path_integral_mode == PATH_INTEGRAL_OFF && id_pimd != nullptr)
    error->all(FLERR, "Fix plumed pimd_fix requires a path_integral mode");

  if (path_contraction_flag && path_integral_mode != PATH_INTEGRAL_CV_MEAN)
    error->all(FLERR, "Fix plumed path_contraction requires path_integral cv_mean");

  // Keep the full host view when the PIMD integrator shares the bias.
  if (path_integral_mode == PATH_INTEGRAL_OFF) {
    datamask_read = X_MASK | F_MASK | TAG_MASK | TYPE_MASK | MASS_MASK | RMASS_MASK | Q_MASK;
    datamask_modify = F_MASK;
  }

  double settings[3] = {double(path_integral_mode), double(path_contraction_flag),
                        path_contraction};
  double minimum[3], maximum[3];
  MPI_Allreduce(settings, minimum, 3, MPI_DOUBLE, MPI_MIN, universe->uworld);
  MPI_Allreduce(settings, maximum, 3, MPI_DOUBLE, MPI_MAX, universe->uworld);
  for (int i = 0; i < 3; ++i)
    if (minimum[i] != maximum[i])
      error->all(FLERR, "Fix plumed path-integral options must match in all partitions");

  plumed_active = (path_integral_mode != PATH_INTEGRAL_COORDINATE_MEAN) || (universe->iworld == 0);

#if defined(__PLUMED_DEFAULT_KERNEL)
  if (getenv("PLUMED_KERNEL") == nullptr) platform::putenv(plumed_default_kernel);
#endif

  // Check API version

  int api_version = 0;
  if (plumed_active) {
    try {
      p = new PLMD::Plumed;
      p->cmd("getApiVersion", &api_version);
    } catch (const std::exception &exception) {
      error->universe_one(FLERR, fmt::format("Could not initialize PLUMED: {}", exception.what()));
    }
  }
  if (path_integral_mode == PATH_INTEGRAL_COORDINATE_MEAN)
    MPI_Bcast(&api_version, 1, MPI_INT, 0, universe->uworld);
  if ((api_version < 5) || (api_version > 15))
    error->all(FLERR,
               "Incompatible API version for PLUMED in fix plumed. "
               "This evaluation build accepts PLUMED command API versions 5 through 15.");

#if !defined(MPI_STUBS)
  // If the -partition option is activated then enable
  // inter-partition communication

  try {
    if ((plumed_active) && (path_integral_mode != PATH_INTEGRAL_COORDINATE_MEAN) &&
        (universe->existflag == 1)) {
      MPI_Comm inter_comm;

      // Change MPI_COMM_WORLD to universe->uworld which seems more appropriate

      MPI_Comm_split(universe->uworld, comm->me, 0, &inter_comm);
      p->cmd("GREX setMPIIntracomm", &world);
      if (comm->me == 0) {
        // The inter-partition communicator is only defined for the root in
        //    each partition (a.k.a. world). This is due to the way in which
        //    it is defined inside plumed.
        p->cmd("GREX setMPIIntercomm", &inter_comm);
      }
      p->cmd("GREX init", nullptr);
      // PLUMED duplicates the communicator passed to setMPIIntercomm.
      MPI_Comm_free(&inter_comm);
    }

    // The general communicator is independent of the existence of partitions,
    // if there are partitions, world is defined within each partition,
    // whereas if partitions are not defined then world is equal to
    // MPI_COMM_WORLD.

    // plumed does not know about LAMMPS using the MPI STUBS library and will
    // fail if this is called under these circumstances
    if (plumed_active) p->cmd("setMPIComm", &world);
  } catch (const std::exception &exception) {
    error->universe_one(FLERR, fmt::format("Could not configure PLUMED MPI: {}", exception.what()));
  }
#endif

  // Set up units
  // LAMMPS units wrt kj/mol - nm - ps
  // Set up units

  if (plumed_active && strcmp(update->unit_style, "lj") == 0) {
    // LAMMPS units lj
    try {
      p->cmd("setNaturalUnits");
    } catch (const std::exception &exception) {
      error->universe_one(FLERR,
                          fmt::format("Could not configure PLUMED units: {}", exception.what()));
    }
  } else if (plumed_active) {

    // Conversion factor from LAMMPS energy units to kJ/mol (units of PLUMED)

    double energyUnits = 1.0;

    // LAMMPS units real :: kcal/mol;

    if (strcmp(update->unit_style, "real") == 0) {
      energyUnits = 4.184;

      // LAMMPS units metal :: eV;

    } else if (strcmp(update->unit_style, "metal") == 0) {
      energyUnits = 96.48530749925792;

      // LAMMPS units si :: Joule;

    } else if (strcmp(update->unit_style, "si") == 0) {
      energyUnits = 0.001;

      // LAMMPS units cgs :: erg;

    } else if (strcmp(update->unit_style, "cgs") == 0) {
      energyUnits = 6.0221418e13;

      // LAMMPS units electron :: Hartree;

    } else if (strcmp(update->unit_style, "electron") == 0) {
      energyUnits = 2625.5257;

    } else
      error->all(FLERR, "Fix plumed cannot handle {} units", update->unit_style);

    // Conversion factor from LAMMPS length units to nm (units of PLUMED)

    double lengthUnits = 0.1 / force->angstrom;

    // Conversion factor from LAMMPS time unit to ps (units of PLUMED)

    double timeUnits = 0.001 / force->femtosecond;

    try {
      p->cmd("setMDEnergyUnits", &energyUnits);
      p->cmd("setMDLengthUnits", &lengthUnits);
      p->cmd("setMDTimeUnits", &timeUnits);
    } catch (const std::exception &exception) {
      error->universe_one(FLERR,
                          fmt::format("Could not configure PLUMED units: {}", exception.what()));
    }
  }

  if (atom->natoms > MAXSMALLINT)
    error->all(FLERR, "Fix plumed can only handle up to 2.1 billion atoms");

  natoms = int(atom->natoms);
  double dt = update->dt;

  if (plumed_active) {
    try {
      if (outfile) {
        if ((path_integral_mode != PATH_INTEGRAL_COORDINATE_MEAN) && (universe->existflag == 1))
          p->cmd("setLogFile", fmt::format("{}.{}", outfile, universe->iworld).c_str());
        else
          p->cmd("setLogFile", outfile);
      }
      if (plumedfile) p->cmd("setPlumedDat", plumedfile);
      p->cmd("setMDEngine", "LAMMPS");
      p->cmd("setNatoms", &natoms);
      p->cmd("setTimestep", &dt);
      p->cmd("init");
    } catch (const std::exception &exception) {
      error->universe_one(FLERR, fmt::format("Could not configure PLUMED: {}", exception.what()));
    }
  }

  extscalar = 1;
  scalar_flag = 1;
  energy_global_flag = virial_global_flag = 1;
  thermo_energy = thermo_virial = 1;

  // Define compute to calculate potential energy

  if (path_integral_mode != PATH_INTEGRAL_COORDINATE_MEAN) {
    delete[] id_pe;
    id_pe = utils::strdup("plmd_pe");
    c_pe = modify->add_compute(std::string(id_pe) + " all pe");

    // Define compute to calculate pressure tensor

    delete[] id_press;
    id_press = utils::strdup("plmd_press");
    c_press = modify->add_compute(std::string(id_press) + " all pressure NULL virial");
  }

  for (const auto &fix : modify->get_fix_list()) {
    const char *const check_style = fix->style;

    // There must be only one

    if (strcmp(check_style, "plumed") == 0)
      error->all(FLERR, "There must be only one instance of fix plumed");

    // Avoid conflict with fixes that define internal pressure computes.
    // See comment in the setup method

    if (utils::strmatch(check_style, "^nph") || utils::strmatch(check_style, "^press/berendsen") ||
        utils::strmatch(check_style, "^npt") || utils::strmatch(check_style, "^deform/pressure") ||
        utils::strmatch(check_style, "^msst") || utils::strmatch(check_style, "^press/langevin") ||
        utils::strmatch(check_style, "^nphug") || utils::strmatch(check_style, "^tgnpt/drude") ||
        utils::strmatch(check_style, "^qbmsst") || utils::strmatch(check_style, "^rigid/nph") ||
        utils::strmatch(check_style, "^rigid/npt") || utils::strmatch(check_style, "^box/relax"))
      error->all(FLERR,
                 "Fix plumed must be defined before any other fixes like fix {} that compute "
                 "pressure internally",
                 check_style);
  }
  check_path_integral_compatibility();
}

/* ---------------------------------------------------------------------- */

void FixPlumed::check_path_integral_compatibility()
{
  int has_path_integral_fix = 0;
  for (const auto &fix : modify->get_fix_list())
    if (utils::strmatch(fix->style, "^pimd") || utils::strmatch(fix->style, "^ipi"))
      has_path_integral_fix = 1;

  if (path_integral_mode == PATH_INTEGRAL_OFF && has_path_integral_fix)
    error->all(FLERR, "Fix plumed is incompatible with path-integrals");
  if (path_integral_mode != PATH_INTEGRAL_OFF) {
    auto *pimd_fix = modify->get_fix_by_id(id_pimd);
    int dim = -1;
    pimd_core = pimd_fix
        ? static_cast<PIMDBiasInterface *>(pimd_fix->extract("pimd_bias_interface", dim))
        : nullptr;
    if (!pimd_core || dim != 0)
      error->all(FLERR, "Fix plumed pimd_fix {} does not provide a PIMD bias interface", id_pimd);
  }
}

/* ---------------------------------------------------------------------- */

FixPlumed::~FixPlumed()
{
  if (pimd_registration && pimd_registration->owner)
    pimd_registration->owner->unregister_bias(*pimd_registration);
  delete p;
  if (id_pe) modify->delete_compute(id_pe);
  if (id_press) modify->delete_compute(id_press);
  delete[] id_pe;
  delete[] id_press;
  delete[] id_pimd;
  delete[] masses;
  delete[] charges;
  delete[] gatindex;
  delete[] centroid_positions;
  delete[] centroid_forces;
  delete[] centroid_forces_all;
}

int FixPlumed::setmask()
{
  // set with a bitmask how and when apply the force from plumed
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

void FixPlumed::init()
{
  check_path_integral_compatibility();

  if (path_integral_mode != PATH_INTEGRAL_OFF) {
    // All partitions enter the same coordinate and force collectives.
    double settings[2] = {double(path_contraction_flag), path_contraction};
    double settings_min[2], settings_max[2];
    MPI_Allreduce(settings, settings_min, 2, MPI_DOUBLE, MPI_MIN, universe->uworld);
    MPI_Allreduce(settings, settings_max, 2, MPI_DOUBLE, MPI_MAX, universe->uworld);
    if (settings_min[0] != settings_max[0] || settings_min[1] != settings_max[1])
      error->all(FLERR, "Fix plumed path_contraction must match in all partitions");
    if (utils::strmatch(update->integrate_style, "^respa"))
      error->all(FLERR, "Fix plumed path_integral modes do not support r-RESPA");

    const auto capabilities = pimd_core->bias_capabilities();
    if (capabilities.beads != universe->nworlds)
      error->all(FLERR, "Fix plumed could not determine the PIMD bead count");
    if (path_contraction_flag) {
      int unsupported = !capabilities.contraction;
      MPI_Allreduce(MPI_IN_PLACE, &unsupported, 1, MPI_INT, MPI_MAX, universe->uworld);
      if (unsupported)
        error->all(FLERR, "Fix plumed path_contraction requires a supported PIMD ensemble");
      if (natoms > MAXSMALLINT / 3)
        error->all(FLERR, "Too many atoms for fix plumed path_contraction");
    }
    if (path_integral_mode == PATH_INTEGRAL_COORDINATE_MEAN && !capabilities.coordinate_mean)
      error->all(
          FLERR,
          "Fix plumed path_integral coordinate_mean requires method pimd with ensemble nvt or "
          "method nmpimd with ensemble nvt, nph, or npt");
    if (path_integral_mode != PATH_INTEGRAL_COORDINATE_MEAN) {
      if (!capabilities.bead_modes)
        error->all(FLERR,
                   "Fix plumed path_integral bead modes require method pimd with ensemble nvt or "
                   "method nmpimd with ensemble nvt, nph, or npt");
      if (universe->existflag == 0 || universe->nworlds < 2)
        error->all(FLERR, "Fix plumed path_integral bead modes require multiple partitions");
    }
    const auto mode = path_integral_mode == PATH_INTEGRAL_COORDINATE_MEAN
        ? PIMDBiasMode::COORDINATE_MEAN
        : PIMDBiasMode::CV_MEAN;
    pimd_registration = pimd_core->register_bias(this, mode, path_contraction_flag != 0);

    if (path_integral_mode == PATH_INTEGRAL_COORDINATE_MEAN) {
      delete[] centroid_forces_all;
      centroid_forces_all = new double[3 * natoms]();
      if (plumed_active) {
        delete[] centroid_positions;
        delete[] centroid_forces;
        centroid_positions = new double[3 * natoms];
        centroid_forces = new double[3 * natoms];
      }
      for (int i = 0; i < 6; i++) virial[i] = 0.0;
      return;
    }
  }

  if (utils::strmatch(update->integrate_style, "^respa"))
    nlevels_respa = ((Respa *) update->integrate)->nlevels;

  // This avoids nan pressure if compute_pressure is called
  // in a setup method

  for (int i = 0; i < 6; i++) virial[i] = 0.;

  c_pe = modify->get_compute_by_id(id_pe);
  if (!c_pe) {
    error->all(FLERR, "Potential energy compute ID {} for fix plumed does not exist", id_pe);
  } else {
    if (c_pe->peflag == 0)
      error->all(FLERR, "Compute ID {} does not compute potential energy", id_pe);
  }

  c_press = modify->get_compute_by_id(id_press);
  if (!c_press) {
    error->all(FLERR, "Pressure compute ID {} for fix plumed does not exist", id_press);
  } else {
    if (c_press->pressflag == 0)
      error->all(FLERR, "Compute ID {} does not compute pressure", id_press);
  }
}

void FixPlumed::setup(int vflag)
{
  // Here there is a crucial issue connected to constant pressure
  // simulations. The fix_nh will call the compute_pressure inside
  // the setup method, that is executed once and for all at the
  // beginning of the simulation. Since our fix has a contribution
  // to the virial, when this happens the variable virial must have
  // been calculated. In other words, the setup method of fix_plumed
  // has to be executed first. This creates a race condition with the
  // setup method of fix_nh. This is why in the constructor I check if
  // nh fixes have already been called.
  if (utils::strmatch(update->integrate_style, "^respa")) {
    ((Respa *) update->integrate)->copy_flevel_f(nlevels_respa - 1);
    post_force_respa(vflag, nlevels_respa - 1, 0);
    ((Respa *) update->integrate)->copy_f_flevel(nlevels_respa - 1);
  } else {
    post_force(vflag);
  }
}

void FixPlumed::min_setup(int vflag)
{
  if (path_integral_mode != PATH_INTEGRAL_OFF)
    error->all(FLERR, "Fix plumed path_integral modes do not support minimization");
  // This has to be checked.
  // For instance it might have problems with fix_box_relax
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixPlumed::update_atom_data()
{
  int update_gatindex = 0;

  if (natoms != int(atom->natoms))
    error->all(FLERR, "Fix plumed does not support simulations with varying numbers of atoms");

  if (nlocal != atom->nlocal) {
    delete[] charges;
    delete[] masses;
    delete[] gatindex;

    nlocal = atom->nlocal;
    const int local_capacity = nlocal > 0 ? nlocal : 1;
    gatindex = new int[local_capacity];
    masses = new double[local_capacity];
    charges = new double[local_capacity];
    update_gatindex = 1;
  } else {
    for (int i = 0; i < nlocal; i++) {
      if (gatindex[i] != atom->tag[i] - 1) {
        update_gatindex = 1;
        break;
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &update_gatindex, 1, MPI_INT, MPI_SUM, world);

  if (update_gatindex) {
    for (int i = 0; i < nlocal; i++) gatindex[i] = atom->tag[i] - 1;
    if (atom->rmass_flag) {
      for (int i = 0; i < nlocal; i++) masses[i] = atom->rmass[i];
    } else {
      for (int i = 0; i < nlocal; i++) masses[i] = atom->mass[atom->type[i]];
    }
    if (atom->q_flag) {
      for (int i = 0; i < nlocal; i++) charges[i] = atom->q[i];
    } else {
      for (int i = 0; i < nlocal; i++) charges[i] = 0.0;
    }
    try {
      p->cmd("setAtomsNlocal", &nlocal);
      p->cmd("setAtomsGatindex", gatindex);
    } catch (const std::exception &exception) {
      error->universe_one(FLERR,
                          fmt::format("Could not update PLUMED atom data: {}", exception.what()));
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixPlumed::post_force(int /* vflag */)
{

  if (path_integral_mode != PATH_INTEGRAL_OFF) {
    if (!pimd_registration || !pimd_registration->owner)
      error->all(FLERR, "Fix plumed PIMD bias registration is no longer valid");
    const auto coordinates = pimd_registration->owner->bias_coordinates(*pimd_registration);
    if (path_integral_mode == PATH_INTEGRAL_COORDINATE_MEAN)
      post_force_centroid(coordinates);
    else
      post_force_beads(coordinates);
    return;
  }

  int update_gatindex = 0;

  if (natoms != int(atom->natoms))
    error->all(FLERR, "Fix plumed does not support simulations with varying numbers of atoms");

  // Try to find out if the domain decomposition has been updated:

  if (nlocal != atom->nlocal) {

    delete[] charges;
    delete[] masses;
    delete[] gatindex;

    nlocal = atom->nlocal;
    gatindex = new int[nlocal];
    masses = new double[nlocal];
    charges = new double[nlocal];
    update_gatindex = 1;

  } else {

    for (int i = 0; i < nlocal; i++) {
      if (gatindex[i] != atom->tag[i] - 1) {
        update_gatindex = 1;
        break;
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &update_gatindex, 1, MPI_INT, MPI_SUM, world);

  // In case it has been updated, rebuild the local mass/charges array
  // and tell plumed about the change:

  if (update_gatindex) {
    for (int i = 0; i < nlocal; i++) gatindex[i] = atom->tag[i] - 1;
    // Get masses
    if (atom->rmass_flag) {
      for (int i = 0; i < nlocal; i++) masses[i] = atom->rmass[i];
    } else {
      for (int i = 0; i < nlocal; i++) masses[i] = atom->mass[atom->type[i]];
    }
    // Get charges
    if (atom->q_flag) {
      for (int i = 0; i < nlocal; i++) charges[i] = atom->q[i];
    } else {
      for (int i = 0; i < nlocal; i++) charges[i] = 0.0;
    }
    p->cmd("setAtomsNlocal", &nlocal);
    p->cmd("setAtomsGatindex", gatindex);
  }

  // set up local virial/box. plumed uses full 3x3 matrices
  double plmd_virial[3][3];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) plmd_virial[i][j] = 0.0;
  double box[3][3];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) box[i][j] = 0.0;
  box[0][0] = domain->h[0];
  box[1][1] = domain->h[1];
  box[2][2] = domain->h[2];
  box[2][1] = domain->h[3];
  box[2][0] = domain->h[4];
  box[1][0] = domain->h[5];

  // Make initial of virial of this fix zero
  // The following line is very important, otherwise
  // the compute pressure will include
  for (int i = 0; i < 6; ++i) virial[i] = 0.;

  // local variable with timestep:
  if (update->ntimestep > MAXSMALLINT)
    error->all(FLERR, "Fix plumed can only handle up to 2.1 billion timesteps");
  int step = int(update->ntimestep);

  // pass all pointers to plumed:
  p->cmd("setStep", &step);
  plumedStopCondition = 0;
  p->cmd("setStopFlag", &plumedStopCondition);
  p->cmd("setPositions", &atom->x[0][0]);
  p->cmd("setBox", &box[0][0]);
  p->cmd("setForces", &atom->f[0][0]);
  p->cmd("setMasses", &masses[0]);
  p->cmd("setCharges", &charges[0]);

  // Pass virial to plumed
  // If energy is needed plmd_virial is equal to LAMMPS' virial
  // If energy is not needed plmd_virial is initialized to zero
  // In the first case the virial will be rescaled and an extra term will be added
  // In the latter case only an extra term will be added
  p->cmd("setVirial", &plmd_virial[0][0]);
  p->cmd("prepareCalc");

  plumedNeedsEnergy = 0;
  p->cmd("isEnergyNeeded", &plumedNeedsEnergy);

  // Pass potential energy and virial if needed
  double *virial_lmp;
  if (plumedNeedsEnergy) {
    // Error if tail corrections are included
    if (force->pair && force->pair->tail_flag && comm->me == 0)
      error->warning(FLERR,
                     "Tail corrections to the pair potential included."
                     " The energy cannot be biased correctly in this case."
                     " Remove the tail corrections by removing the"
                     " command: pair_modify tail yes");

    atom->sync_host_arrays(ALL_MASK);

    // compute the potential energy
    double pot_energy = 0.;
    c_pe->compute_scalar();
    pot_energy = c_pe->scalar;

    // Divide energy by number of processes
    // Plumed wants it this way
    pot_energy /= comm->nprocs;
    p->cmd("setEnergy", &pot_energy);

    // Compute pressure due to the virial (no kinetic energy term!)
    c_press->compute_vector();
    atom->modified_host_arrays(ALL_MASK);
    virial_lmp = c_press->vector;

    // Check if pressure is finite
    if (!std::isfinite(virial_lmp[0]) || !std::isfinite(virial_lmp[1]) ||
        !std::isfinite(virial_lmp[2]) || !std::isfinite(virial_lmp[3]) ||
        !std::isfinite(virial_lmp[4]) || !std::isfinite(virial_lmp[5]))
      error->all(FLERR, "Non-numeric virial - Plumed cannot work with that");

    // Convert pressure to virial per number of MPI processes
    // From now on all virials are divided by the number of MPI processes

    double nktv2p = force->nktv2p;
    double inv_volume;
    if (domain->dimension == 3) {
      inv_volume = 1.0 / (domain->xprd * domain->yprd * domain->zprd);
    } else {
      inv_volume = 1.0 / (domain->xprd * domain->yprd);
    }
    for (int i = 0; i < 6; i++) virial_lmp[i] /= (inv_volume * nktv2p * comm->nprocs);
    // Convert virial from lammps to plumed representation
    plmd_virial[0][0] = -virial_lmp[0];
    plmd_virial[1][1] = -virial_lmp[1];
    plmd_virial[2][2] = -virial_lmp[2];
    plmd_virial[0][1] = -virial_lmp[3];
    plmd_virial[0][2] = -virial_lmp[4];
    plmd_virial[1][2] = -virial_lmp[5];
  }
  // do the real calculation:
  p->cmd("performCalc");
  p->cmd("getBias", &bias);

  if (plumedStopCondition) timer->force_timeout();

  // retransform virial to lammps representation and assign it to this
  // fix's virial. If the energy is biased, Plumed is giving back the full
  // virial and therefore we have to subtract the initial virial i.e. virial_lmp.
  // The vector virial contains only the contribution added by plumed.
  // The calculation of the pressure will be done by a compute pressure
  // and will include this contribution.
  if (plumedNeedsEnergy) {
    virial[0] = -plmd_virial[0][0] - virial_lmp[0];
    virial[1] = -plmd_virial[1][1] - virial_lmp[1];
    virial[2] = -plmd_virial[2][2] - virial_lmp[2];
    virial[3] = -plmd_virial[0][1] - virial_lmp[3];
    virial[4] = -plmd_virial[0][2] - virial_lmp[4];
    virial[5] = -plmd_virial[1][2] - virial_lmp[5];
  } else {
    virial[0] = -plmd_virial[0][0];
    virial[1] = -plmd_virial[1][1];
    virial[2] = -plmd_virial[2][2];
    virial[3] = -plmd_virial[0][1];
    virial[4] = -plmd_virial[0][2];
    virial[5] = -plmd_virial[1][2];
  }

  // Ask for the computes in the next time step
  // such that the virial and energy are tallied.
  // This should be changed to something that triggers the
  // calculation only if plumed needs it.
  c_pe->addstep(update->ntimestep + 1);
  c_press->addstep(update->ntimestep + 1);
}

/* ---------------------------------------------------------------------- */

void FixPlumed::post_force_beads(const PIMDBiasCoordinates &coordinates)
{
  update_atom_data();
  const int capacity = nlocal > 0 ? 3 * nlocal : 1;
  bias_positions.resize(capacity);
  bias_forces.assign(capacity, 0.0);
  for (int i = 0; i < nlocal; ++i)
    for (int d = 0; d < 3; ++d) { bias_positions[3 * i + d] = coordinates.beads[i][d]; }
  if (path_contraction_flag) prepare_contracted_coordinates(coordinates);

  double plmd_virial[3][3] = {};
  double box[3][3] = {};
  box[0][0] = domain->h[0];
  box[1][1] = domain->h[1];
  box[2][2] = domain->h[2];
  box[2][1] = domain->h[3];
  box[2][0] = domain->h[4];
  box[1][0] = domain->h[5];
  for (double &value : virial) value = 0.0;
  if (update->ntimestep > MAXSMALLINT)
    error->all(FLERR, "Fix plumed can only handle up to 2.1 billion timesteps");
  int step = int(update->ntimestep);
  plumedStopCondition = 0;
  p->cmd("setStep", &step);
  p->cmd("setStopFlag", &plumedStopCondition);
  p->cmd("setPositions",
         path_contraction_flag ? contracted_positions.data() : bias_positions.data());
  p->cmd("setBox", &box[0][0]);
  p->cmd("setForces", path_contraction_flag ? contracted_forces.data() : bias_forces.data());
  p->cmd("setMasses", masses);
  p->cmd("setCharges", charges);
  p->cmd("setVirial", &plmd_virial[0][0]);
  p->cmd("prepareCalc");
  plumedNeedsEnergy = 0;
  p->cmd("isEnergyNeeded", &plumedNeedsEnergy);
  int energy_requests = plumedNeedsEnergy;
  MPI_Allreduce(MPI_IN_PLACE, &energy_requests, 1, MPI_INT, MPI_SUM, universe->uworld);
  if (energy_requests)
    error->universe_all(
        FLERR, "Fix plumed path_integral bead modes do not support energy-dependent actions");

  p->cmd(last_pimd_update_step == update->ntimestep ? "performCalcNoUpdate" : "performCalc");
  last_pimd_update_step = update->ntimestep;
  if (path_contraction_flag) pullback_contracted_forces();
  p->cmd("getBias", &bias);
  MPI_Allreduce(MPI_IN_PLACE, &plumedStopCondition, 1, MPI_INT, MPI_MAX, universe->uworld);

  if (universe->iworld != 0) bias = 0.0;
  const double physical_virial[6] = {-plmd_virial[0][0], -plmd_virial[1][1], -plmd_virial[2][2],
                                     -plmd_virial[0][1], -plmd_virial[0][2], -plmd_virial[1][2]};
  const PIMDBiasSubmission submission{coordinates.generation, nlocal, bias_forces.data(), bias,
                                      physical_virial};
  pimd_registration->owner->submit_bias(*pimd_registration, submission, virial);
  if (plumedStopCondition) timer->force_timeout();
  c_pe->addstep(update->ntimestep + 1);
  c_press->addstep(update->ntimestep + 1);
}

/* ---------------------------------------------------------------------- */

// The PIMD integrator refreshes this lift during post_force before PLUMED.
// Match atoms by global tag, not by their possibly different local ownership.
void FixPlumed::prepare_contracted_coordinates(const PIMDBiasCoordinates &coordinates)
{
  const auto *real = coordinates.unwrapped_beads;
  if (!real && nlocal) error->all(FLERR, "Fix plumed cannot access the lifted PIMD coordinates");
  contraction_mean.assign(3 * natoms, 0.0);
  const int capacity = nlocal > 0 ? 3 * nlocal : 1;
  contracted_positions.resize(capacity);
  contracted_forces.assign(capacity, 0.0);
  int invalid = 0;
  for (int i = 0; i < nlocal; ++i)
    for (int d = 0; d < 3; ++d)
      if (!std::isfinite(real[i][d])) invalid = 1;
  MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, universe->uworld);
  if (invalid) error->all(FLERR, "Non-finite PIMD coordinates for fix plumed path_contraction");
  // The integrator already collected the centroid in global tag order.
  for (int i = 0; i < nlocal; ++i) {
    const int index = atom->tag[i] - 1;
    for (int d = 0; d < 3; ++d) {
      const double centroid = coordinates.centroid_by_tag[3 * index + d];
      contracted_positions[3 * i + d] = centroid + path_contraction * (real[i][d] - centroid);
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixPlumed::pullback_contracted_forces()
{
  std::fill(contraction_mean.begin(), contraction_mean.end(), 0.0);
  int invalid = 0;
  for (int i = 0; i < nlocal; ++i) {
    const int index = atom->tag[i] - 1;
    for (int d = 0; d < 3; ++d) {
      const double value = contracted_forces[3 * i + d];
      if (!std::isfinite(value)) invalid = 1;
      contraction_mean[3 * index + d] = value / universe->nworlds;
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, universe->uworld);
  if (invalid) error->all(FLERR, "Non-finite bias forces for fix plumed path_contraction");
  MPI_Allreduce(MPI_IN_PLACE, contraction_mean.data(), 3 * natoms, MPI_DOUBLE, MPI_SUM,
                universe->uworld);
  for (int i = 0; i < nlocal; ++i) {
    const int index = atom->tag[i] - 1;
    for (int d = 0; d < 3; ++d) {
      const double increment = path_contraction * contracted_forces[3 * i + d] +
          (1.0 - path_contraction) * contraction_mean[3 * index + d];
      bias_forces[3 * i + d] = increment;
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixPlumed::post_force_centroid(const PIMDBiasCoordinates &coordinates)
{
  int invalid_atom_count = natoms != int(atom->natoms);
  MPI_Allreduce(MPI_IN_PLACE, &invalid_atom_count, 1, MPI_INT, MPI_SUM, universe->uworld);
  if (invalid_atom_count)
    error->universe_all(
        FLERR, "Fix plumed path_integral coordinate_mean requires a fixed atom count on each bead");

  for (int i = 0; i < 6; i++) virial[i] = 0.0;
  bias = 0.0;
  plumedStopCondition = 0;
  int needs_energy = 0;
  double plmd_virial[3][3] = {};
  // PLUMED retains the box pointer until performCalc completes.
  double box[3][3] = {};

  if (plumed_active) {
    update_atom_data();
    for (int i = 0; i < nlocal; i++) {
      const int index = atom->tag[i] - 1;
      for (int d = 0; d < 3; d++) {
        centroid_positions[3 * i + d] = coordinates.centroid_by_tag[3 * index + d];
        centroid_forces[3 * i + d] = 0.0;
      }
    }

    box[0][0] = domain->h[0];
    box[1][1] = domain->h[1];
    box[2][2] = domain->h[2];
    box[2][1] = domain->h[3];
    box[2][0] = domain->h[4];
    box[1][0] = domain->h[5];

    if (update->ntimestep > MAXSMALLINT)
      error->all(FLERR, "Fix plumed can only handle up to 2.1 billion timesteps");
    int step = int(update->ntimestep);
    try {
      p->cmd("setStep", &step);
      p->cmd("setStopFlag", &plumedStopCondition);
      p->cmd("setPositions", centroid_positions);
      p->cmd("setBox", &box[0][0]);
      p->cmd("setForces", centroid_forces);
      p->cmd("setMasses", masses);
      p->cmd("setCharges", charges);
      p->cmd("setVirial", &plmd_virial[0][0]);
      p->cmd("prepareCalc");
      p->cmd("isEnergyNeeded", &needs_energy);
    } catch (const std::exception &exception) {
      error->universe_one(FLERR, fmt::format("Could not prepare PLUMED: {}", exception.what()));
    }
  }

  MPI_Bcast(&needs_energy, 1, MPI_INT, 0, universe->uworld);
  if (needs_energy)
    error->universe_all(
        FLERR,
        "Fix plumed path_integral coordinate_mean does not support energy-dependent actions");

  if (plumed_active) {
    try {
      p->cmd(last_pimd_update_step == update->ntimestep ? "performCalcNoUpdate" : "performCalc");
      last_pimd_update_step = update->ntimestep;
      p->cmd("getBias", &bias);
    } catch (const std::exception &exception) {
      error->universe_one(FLERR, fmt::format("Could not execute PLUMED: {}", exception.what()));
    }
    for (int i = 0; i < 3 * natoms; i++) centroid_forces_all[i] = 0.0;
    for (int i = 0; i < nlocal; i++) {
      const int index = atom->tag[i] - 1;
      for (int d = 0; d < 3; d++) centroid_forces_all[3 * index + d] = centroid_forces[3 * i + d];
    }
    MPI_Allreduce(MPI_IN_PLACE, centroid_forces_all, 3 * natoms, MPI_DOUBLE, MPI_SUM, world);
    virial[0] = -plmd_virial[0][0];
    virial[1] = -plmd_virial[1][1];
    virial[2] = -plmd_virial[2][2];
    virial[3] = -plmd_virial[0][1];
    virial[4] = -plmd_virial[0][2];
    virial[5] = -plmd_virial[1][2];
  }

  MPI_Bcast(centroid_forces_all, 3 * natoms, MPI_DOUBLE, 0, universe->uworld);
  bias_forces.assign(coordinates.nlocal > 0 ? 3 * coordinates.nlocal : 1, 0.0);
  for (int i = 0; i < coordinates.nlocal; i++) {
    const int index = coordinates.tags[i] - 1;
    for (int d = 0; d < 3; d++)
      bias_forces[3 * i + d] = centroid_forces_all[3 * index + d] / universe->nworlds;
  }
  const PIMDBiasSubmission submission{coordinates.generation, coordinates.nlocal,
                                      bias_forces.data(), bias, virial};
  pimd_registration->owner->submit_bias(*pimd_registration, submission, virial);

  MPI_Bcast(&plumedStopCondition, 1, MPI_INT, 0, universe->uworld);
  if (plumedStopCondition) timer->force_timeout();
}

void FixPlumed::post_force_respa(int vflag, int ilevel, int /* iloop */)
{
  if (ilevel == nlevels_respa - 1) post_force(vflag);
}

void FixPlumed::min_post_force(int vflag)
{
  post_force(vflag);
}

void FixPlumed::reset_dt()
{
  error->all(FLERR, "Fix plumed is not compatible with changing the timestep");
}

double FixPlumed::compute_scalar()
{
  return bias;
}

void *FixPlumed::extract(const char *name, int &dim)
{
  dim = 0;
  if (strcmp(name, "pimd_physical_bias_energy") == 0 && path_integral_mode != PATH_INTEGRAL_OFF)
    return &bias;
  return nullptr;
}

int FixPlumed::modify_param(int narg, char **arg)
{
  if (path_integral_mode == PATH_INTEGRAL_COORDINATE_MEAN &&
      (strcmp(arg[0], "pe") == 0 || strcmp(arg[0], "press") == 0))
    error->all(
        FLERR,
        "Fix_modify pe and press are not supported with fix plumed path_integral coordinate_mean");

  if (strcmp(arg[0], "pe") == 0) {
    if (narg < 2) error->all(FLERR, "Fix_modify pe requires an argument");
    modify->delete_compute(id_pe);
    delete[] id_pe;
    id_pe = utils::strdup(arg[1]);

    c_pe = modify->get_compute_by_id(id_pe);
    if (!c_pe) error->all(FLERR, "Could not find fix_modify potential energy ID {}", id_pe);

    if (c_pe->peflag == 0)
      error->all(FLERR, "Fix_modify compute pe ID {} does not compute potential energy", id_pe);
    if (c_pe->igroup != 0 && comm->me == 0)
      error->warning(FLERR, "Potential energy compute {} for fix PLUMED is not for group all",
                     id_pe);

    return 2;

  } else if (strcmp(arg[0], "press") == 0) {
    if (narg < 2) error->all(FLERR, "Fix_modify press requires an argument");
    modify->delete_compute(id_press);
    delete[] id_press;
    id_press = utils::strdup(arg[1]);

    c_press = modify->get_compute_by_id(id_press);
    if (!c_press) error->all(FLERR, "Could not find fix_modify compute pressure ID {}", id_press);

    if (c_press->pressflag == 0)
      error->all(FLERR, "Fix_modify compute pressure ID {} does not compute pressure", id_press);
    if (c_press->igroup != 0 && comm->me == 0)
      error->warning(FLERR, "Virial for fix PLUMED is not for group all");

    return 2;
  }
  return 0;
}

double FixPlumed::memory_usage()
{
  double bytes = double((8 + 8 + 4) * atom->nlocal);
  if (path_integral_mode == PATH_INTEGRAL_COORDINATE_MEAN) {
    bytes += double(3 * sizeof(double) * natoms);
    if (plumed_active) bytes += double(6 * sizeof(double) * natoms);
  }
  bytes += sizeof(double) *
      (contracted_positions.capacity() + contracted_forces.capacity() +
       contraction_mean.capacity() + bias_positions.capacity() + bias_forces.capacity());
  return bytes;
}
