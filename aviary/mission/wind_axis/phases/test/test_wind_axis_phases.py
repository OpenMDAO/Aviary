"""Tests for the wind-axis phase builder.

Olympus's version of this test file exercised three distinct phase-builder
classes (``ClimbPhase``, ``CruisePhase``, ``DescentPhase``), each with its own
ODE class (``ClimbODE``, ``WindAxesODE``). Aviary collapses all of that into a
single ``WindAxisPhase`` builder on top of a single ``WindAxisODE`` class.
Climb-like, cruise-like, and descent-like behavior are now obtained purely
through the ``no_descent``/``no_climb`` user_options on ``WindAxisPhase``:

- olympus ``ClimbPhase``   -> ``WindAxisPhase`` with ``no_descent=True``
- olympus ``CruisePhase``  -> ``WindAxisPhase`` with neither flag set
- olympus ``DescentPhase`` -> ``WindAxisPhase`` with ``no_climb=True``

The ``vertical_load_factor`` ExecComp that used to live only in olympus's
``ClimbODE`` now lives unconditionally in ``WindAxisODE`` under the same
subsystem name, so paths like ``traj.climb.rhs_all.vertical_load_factor``
still resolve. Likewise, the ``dynamic_pressure`` timeseries output that used
to be added only by olympus's ``ClimbPhase``/``DescentPhase`` is now added
unconditionally by ``WindAxisPhase.build_phase``.
"""

import os.path
import unittest
from datetime import datetime

import dymos as dm
import numpy as np
import openmdao.api as om
import scipy.constants as _units
from openmdao.utils.testing_utils import require_pyoptsparse, use_tempdirs
from scipy.optimize import root

import aviary.api as av
from aviary.constants import GRAV_EARTH
from aviary.mission.wind_axis.ode.wind_axis_ode import WindAxisODE
from aviary.mission.wind_axis.phases.wind_axis_phase import WindAxisPhase
from aviary.subsystems.propulsion.utils import build_engine_deck
from aviary.utils.aviary_values import AviaryValues
from aviary.utils.preprocessors import preprocess_propulsion
from aviary.utils.process_input_decks import parse_inputs
from aviary.utils.test_utils.default_subsystems import get_default_subsystems
from aviary.variable_info.enums import Verbosity
from aviary.variable_info.functions import setup_model_options, setup_trajectory_params
from aviary.variable_info.variables import Aircraft, Dynamic, Settings

# Numeric gravitational acceleration used by WindAxisEOM by default (Mission.GRAVITY's
# default value, which is GRAV_EARTH), expressed in the units used by the EOM.
_GRAV_ENGLISH = om.convert_units(*GRAV_EARTH, 'ft/s**2')


@use_tempdirs
class TestWindAxisODE(unittest.TestCase):
    """Verify the EOM + kinematics combination reproduces ballistic motion."""

    @staticmethod
    def projectile_oracle(unknowns, u, gamma, h_0):
        h_max, d, t = unknowns
        g = _GRAV_ENGLISH
        ux = u * np.cos(gamma)
        uy = u * np.sin(gamma)
        h_residual = h_0 + uy**2 / (2 * g) - h_max
        d_residual = ux * t - d
        t_residual = (uy + np.sqrt(uy**2 + 2 * g * h_0)) / g - t

        return [h_residual, d_residual, t_residual]

    @require_pyoptsparse(optimizer='IPOPT')
    def test_ballistic(self):
        """A WindAxisODE phase with no aero/propulsion subsystems (hence zero
        lift/drag/thrust) reduces to a textbook ballistic trajectory. Maximizing
        the distance traveled subject to an altitude floor should match the
        closed-form projectile-motion solution.
        """
        prob = om.Problem()
        prob.driver = om.pyOptSparseDriver()
        prob.driver.options['optimizer'] = 'IPOPT'
        prob.driver.opt_settings['max_iter'] = 1000
        prob.driver.opt_settings['tol'] = 1e-6
        prob.driver.opt_settings['print_level'] = 5
        prob.driver.declare_coloring()

        traj = prob.model.add_subsystem('traj', dm.Trajectory())
        transcription = dm.Radau(num_segments=6, order=3, compressed=True)
        ballistic = dm.Phase(
            ode_class=WindAxisODE,
            transcription=transcription,
            ode_init_kwargs={
                'aviary_options': AviaryValues(),
                'subsystem_options': {},
                'subsystems': [],
            },
        )
        ballistic = traj.add_phase('ballistic', ballistic)
        ballistic.add_parameter(Dynamic.Vehicle.MASS, val=1000.0, units='kg', static_target=False)
        ballistic.set_state_options(
            Dynamic.Mission.FLIGHT_PATH_ANGLE,
            fix_initial=False,
            fix_final=False,
            upper=45,
            units='deg',
            rate_source=Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE,
        )
        ballistic.set_state_options(
            Dynamic.Mission.VELOCITY,
            fix_initial=True,
            fix_final=False,
            upper=200,
            units='ft/s',
            rate_source=Dynamic.Mission.VELOCITY_RATE,
        )
        ballistic.set_state_options(
            Dynamic.Mission.ALTITUDE,
            fix_initial=True,
            fix_final=True,
            lower=0.0,
            rate_source=Dynamic.Mission.ALTITUDE_RATE,
        )
        ballistic.set_state_options(
            Dynamic.Mission.DISTANCE,
            fix_initial=True,
            fix_final=False,
            lower=0.0,
            rate_source=Dynamic.Mission.DISTANCE_RATE,
        )
        ballistic.set_time_options(
            fix_initial=True,
            duration_bounds=(1, 100),
            fix_duration=False,
            duration_ref=100,
            units='s',
        )

        ballistic.add_path_constraint(Dynamic.Mission.ALTITUDE, lower=0.0)

        ballistic.add_objective(Dynamic.Mission.DISTANCE, loc='final', scaler=-1.0)

        prob.model.linear_solver = om.DirectSolver()

        prob.setup(force_alloc_complex=True)
        ballistic.set_state_val(Dynamic.Mission.VELOCITY, [100.0, 70.0], units='ft/s')
        ballistic.set_state_val(Dynamic.Mission.DISTANCE, [0.0, 50.0], units='ft')
        ballistic.set_state_val(Dynamic.Mission.FLIGHT_PATH_ANGLE, [20.0, 0.0], units='deg')
        ballistic.set_state_val(Dynamic.Mission.ALTITUDE, [0.0, 0.0], units='ft')
        ballistic.set_time_val(0.0, 10.0)
        dm.run_problem(
            prob,
            simulate=True,
            make_plots=False,
            simulation_record_file=os.path.join('test_ballistic_out', 'dymos_simulation.db'),
        )

        u0 = prob.get_val(f'traj.ballistic.timeseries.{Dynamic.Mission.VELOCITY}', units='ft/s')[0][
            0
        ]
        gamma = prob.get_val(
            f'traj.ballistic.timeseries.{Dynamic.Mission.FLIGHT_PATH_ANGLE}', units='rad'
        )[0][0]
        h0 = prob.get_val(f'traj.ballistic.timeseries.{Dynamic.Mission.ALTITUDE}', units='ft')[0][0]

        displacement = prob.get_val(
            f'traj.ballistic.timeseries.{Dynamic.Mission.DISTANCE}', units='ft'
        )[-1][0]
        travel_time = prob.get_val('traj.ballistic.timeseries.time', units='s')[-1][0]
        max_height = np.amax(
            prob.get_val(f'traj.ballistic.timeseries.{Dynamic.Mission.ALTITUDE}', units='ft')
        )

        sol = root(
            self.projectile_oracle,
            x0=[max_height, displacement, travel_time],
            args=(u0, gamma, h0),
            tol=1e-9,
        )

        expected_max_alt, expected_distance, expected_duration = sol.x

        self.assertAlmostEqual(displacement, expected_distance, delta=10.0)
        self.assertAlmostEqual(travel_time, expected_duration, delta=0.1)
        self.assertAlmostEqual(max_height, expected_max_alt, delta=0.1)


@use_tempdirs
class TestWindAxisPhases(unittest.TestCase):
    """Tests for individual phases using the wind axis force decomposition.

    Climb-like, cruise-like, and descent-like phases are all instances of the
    same ``WindAxisPhase`` builder, differentiated only by their user_options
    (``no_descent``/``no_climb``) -- see module docstring.
    """

    def setUp(self):
        # Boundary Conditions
        self.alt_i_climb = 0 * _units.foot  # m
        self.alt_f_climb = 35_000.0 * _units.foot  # m
        self.mass_i_climb = 175_000 * _units.lb  # kg
        self.mass_f_climb = 172_000 * _units.lb  # kg

        # Phase Constraints
        self.mass_min_climb = 150_000 * _units.lb  # kg
        self.distance_i_climb = 0 * _units.nautical_mile  # m
        self.distance_f_climb = 100.0 * _units.nautical_mile  # m
        self.t_i_climb = 1.0 * _units.minute  # sec
        self.t_f_climb = 35.0 * _units.minute  # sec
        self.t_duration_climb = self.t_f_climb - self.t_i_climb

        self.t_i_cruise = 35.0 * _units.minute  # sec
        self.t_f_cruise = 100.0 * _units.minute  # sec
        self.mass_f_cruise = 170_000 * _units.lb  # kg
        self.t_duration_cruise = self.t_f_cruise - self.t_i_cruise

        prob = self.prob = om.Problem()
        self.time_stamp = datetime.now().strftime('%Y%m%d_%H-%M-%S')
        self.traj = prob.model.add_subsystem('traj', dm.Trajectory())

        # Vehicle setup
        AVIARY_CONFIG = 'models/aircraft/large_single_aisle_1/large_single_aisle_1_GASP.csv'
        filepath = av.get_path(AVIARY_CONFIG)
        self.aviary_options = aviary_options = AviaryValues()
        aviary_options.set_val(Settings.VERBOSITY, Verbosity.QUIET)
        aviary_options, _ = parse_inputs(filepath, aviary_options)
        aviary_options.set_val(Aircraft.Engine.DATA_FILE, 'models/engines/turbofan_28k.csv')

        # Create engine deck / Propulsion+Aerodynamics builders.
        self.engines = engines = [build_engine_deck(aviary_options)]
        preprocess_propulsion(aviary_options, engines)
        core_subsystems = get_default_subsystems('GASP', engines)
        prop = core_subsystems['propulsion']
        aero = core_subsystems['aerodynamics']

        ## Phase Builder
        # Define external subsystems. Note: the modern PhaseBuilder/BaseODE API takes
        # `subsystems` as a *list* of subsystem builder instances (not a dict mapping
        # builder -> None, as olympus did), and a separate `subsystem_options` dict
        # keyed by subsystem *name* for any per-subsystem options (e.g. which
        # aerodynamics method to use).
        self.default_mission_subsystems = [prop, aero]
        self.default_subsystem_options = {
            'aerodynamics': {
                'method': 'tabular_cruise',
                'aero_data': (
                    'models/aircraft/large_single_aisle_1/large_single_aisle_1_aero_free.txt'
                ),
            }
        }

    def execute_driver(self):
        aviary_options = self.aviary_options
        prob = self.prob
        externs = self.externs

        for default_subsys in self.default_mission_subsystems:
            subsystem_options = self.default_subsystem_options.get(default_subsys.name, {})
            params = default_subsys.get_parameters(
                aviary_inputs=aviary_options, subsystem_options=subsystem_options
            )
            for key, val in params.items():
                for phname in externs:
                    externs[phname][key] = val

        self.traj = setup_trajectory_params(
            prob.model, self.traj, aviary_options, external_parameters=externs
        )

        # Optimizer Definition
        driver = self.prob.driver = om.pyOptSparseDriver()
        driver.options['optimizer'] = 'IPOPT'
        driver.opt_settings['max_iter'] = 42
        driver.opt_settings['tol'] = 1e-6
        driver.opt_settings['print_level'] = 5
        driver.opt_settings['mu_strategy'] = 'adaptive'
        driver.opt_settings['nlp_scaling_method'] = 'gradient-based'
        driver.opt_settings['alpha_for_y'] = 'safer-min-dual-infeas'

        # Constraint Definitions
        prob.model.add_constraint(
            'traj.climb.rhs_all.vertical_load_factor', upper=2.5, units='unitless', ref=5.0
        )
        prob.model.add_constraint(
            'traj.climb.timeseries.dynamic_pressure', upper=225.0, units='lbf/ft**2', ref=250.0
        )

        # Problem Setup
        setup_model_options(prob, aviary_options, engine_models=self.engines)
        prob.setup(force_alloc_complex=True)

        # Initialize ODE
        prob.set_val('traj.climb.t_initial', 0.0, units='s')
        prob.set_val('traj.climb.t_duration', self.t_duration_climb, units='s')
        prob.set_val(
            'traj.climb.states:mass',
            self.climb.interp(Dynamic.Vehicle.MASS, ys=[self.mass_i_climb, self.mass_f_climb]),
            units='kg',
        )
        prob.set_val(
            'traj.climb.states:distance',
            self.climb.interp(
                Dynamic.Mission.DISTANCE, ys=[self.distance_i_climb, self.distance_f_climb]
            ),
            units='m',
        )
        prob.set_val(
            'traj.climb.states:altitude',
            self.climb.interp(Dynamic.Mission.ALTITUDE, ys=[self.alt_i_climb, self.alt_f_climb]),
            units='m',
        )
        prob.set_val(
            'traj.climb.states:velocity',
            self.climb.interp(Dynamic.Mission.VELOCITY, ys=[275.0, 450.0]),
            units='knot',
        )
        prob.set_val(
            'traj.climb.states:flight_path_angle',
            self.climb.interp(Dynamic.Mission.FLIGHT_PATH_ANGLE, ys=[5.0, 0.0]),
            units='deg',
        )
        prob.set_val(
            'traj.climb.controls:angle_of_attack',
            self.climb.interp(Dynamic.Vehicle.ANGLE_OF_ATTACK, ys=[8.0, 4.0]),
            units='deg',
        )
        prob.set_val(
            'traj.climb.controls:throttle',
            self.climb.interp(Dynamic.Vehicle.Propulsion.THROTTLE, ys=[1.0, 1.0]),
            units='unitless',
        )

    @require_pyoptsparse(optimizer='IPOPT')
    def test_climb_phase(self):
        """Climb-like phase test (WindAxisPhase with no_descent=True, in place of
        olympus's ClimbPhase).
        """
        # Phase Configuration
        num_segments_climb = 10
        climb_seg_ends, _ = dm.utils.lgl.lgl(num_segments_climb + 1)

        # Create Phase Transcription
        transcription_climb = dm.Radau(
            num_segments=num_segments_climb,
            order=3,
            compressed=True,
            segment_ends=climb_seg_ends,
        )

        # Create phase
        builder_object = WindAxisPhase(
            'test_climb',
            subsystems=self.default_mission_subsystems,
            subsystem_options=self.default_subsystem_options,
            transcription=transcription_climb,
            user_options=(
                {
                    'altitude_ref': (self.alt_f_climb, 'm'),
                    'altitude_initial': (self.alt_i_climb, 'm'),
                    'altitude_final': (self.alt_f_climb, 'm'),
                    'altitude_bounds': ((self.alt_i_climb, self.alt_f_climb), 'm'),
                    'flight_path_angle_bounds': ((-5.0, 25.0), 'deg'),
                    'flight_path_angle_ref': (57.2958, 'deg'),
                    'velocity_ref': (500.0, 'kn'),
                    'velocity_bounds': ((250, 500), 'kn'),
                    'distance_bounds': ((0, 150), 'NM'),
                    'distance_ref': (170, 'NM'),
                    'mass_bounds': ((self.mass_min_climb, self.mass_i_climb), 'kg'),
                    'mass_initial': (self.mass_i_climb, 'kg'),
                    'mass_ref': (self.mass_i_climb, 'kg'),
                    'angle_of_attack_bounds': ((-1, 7), 'deg'),
                    'no_descent': (True, 'unitless'),
                }
            ),
        )

        ## Build Phases
        # Create a dymos phase object from the phasebuilderbase object
        self.climb = climb = builder_object.build_phase(self.aviary_options)

        # Apply boundary constraints
        climb.set_state_options(Dynamic.Vehicle.MASS, fix_initial=True)
        climb.set_state_options(Dynamic.Mission.DISTANCE, fix_initial=True)
        climb.set_state_options(Dynamic.Mission.VELOCITY, fix_initial=False, fix_final=True)

        # Define time options
        climb.set_time_options(
            fix_initial=True,
            fix_duration=False,
            units='s',
            duration_bounds=(self.t_i_climb, self.t_f_climb),
            duration_ref=self.t_duration_climb,
        )

        # Add Phases to trajectory
        self.traj.add_phase('climb', climb)

        # External subsystem setup
        self.climb.add_parameter(
            Aircraft.Wing.AREA,
            val=1370,
            units='ft**2',
        )
        self.externs = {'climb': {}}

        missions_to_test = [
            'traj.climb.timeseries.time',
            # TODO: fix the design of this test for different objectives
        ]

        # Configure problem name
        self.prob.options['work_dir'] = 'test_climb_phase_' + self.time_stamp + '_out'

        for mission in missions_to_test:
            with self.subTest(objective=mission):
                self.opt_definition(mission)

        # Run Optimizer
        dm.run_problem(
            self.prob,
            simulate=True,
            make_plots=False,
            simulation_record_file=os.path.join(
                self.prob.options['work_dir'], 'dymos_simulation.db'
            ),
            simulate_kwargs={'times_per_seg': 100, 'atol': 1e-9, 'rtol': 1e-9},
        )

        self.assertEqual(self.prob.driver.result['exit_status'], 'SUCCESS')

        self.prob.record('final')
        self.prob.cleanup()

        return self.prob

    def opt_definition(self, objfun):
        # Objective Function
        self.prob.model.add_objective(
            objfun,
            index=-1,
            ref=1500,
        )

        self.execute_driver()

    @require_pyoptsparse(optimizer='IPOPT')
    def test_climb_cruise_phases(self):
        """Climb+cruise phases test (WindAxisPhase with no_descent=True for the
        climb-like leg, in place of olympus's ClimbPhase, and a plain
        WindAxisPhase for the cruise-like leg, in place of olympus's
        CruisePhase).
        """

        # Phase Configuration
        num_segments_climb = 5
        num_segments_cruise = 5

        # Create Phase Transcriptions
        transcription_climb = dm.Radau(
            num_segments=num_segments_climb,
            order=3,
            compressed=True,
        )
        transcription_cruise = dm.Radau(num_segments=num_segments_cruise, order=3, compressed=True)

        # Create phase
        climb_builder = WindAxisPhase(
            'test_climb',
            subsystems=self.default_mission_subsystems,
            subsystem_options=self.default_subsystem_options,
            transcription=transcription_climb,
            user_options=(
                {
                    'altitude_ref': (self.alt_f_climb, 'm'),
                    'altitude_bounds': ((0, 50000), 'm'),
                    'flight_path_angle_bounds': ((-90.0, 90.0), 'deg'),
                    'flight_path_angle_ref': (57.2958, 'deg'),
                    'velocity_ref': (500.0, 'kn'),
                    'velocity_bounds': ((0, 1000), 'kn'),
                    'distance_bounds': ((0, 10000), 'NM'),
                    'distance_ref': (100, 'NM'),
                    'mass_bounds': ((0, 100000), 'kg'),
                    'mass_ref': (self.mass_i_climb, 'kg'),
                    'angle_of_attack_bounds': ((-1, 7), 'deg'),
                    'no_descent': (True, 'unitless'),
                }
            ),
        )
        cruise_builder = WindAxisPhase(
            'test_cruise',
            subsystems=self.default_mission_subsystems,
            subsystem_options=self.default_subsystem_options,
            transcription=transcription_cruise,
            user_options=(
                {
                    'altitude_ref': (self.alt_f_climb, 'm'),
                    'altitude_bounds': ((0, 50000), 'm'),
                    'velocity_ref': (500.0, 'kn'),
                    'velocity_bounds': ((0, 1000), 'kn'),
                    'distance_bounds': ((0, 10000), 'NM'),
                    'distance_ref': (100, 'NM'),
                    'mass_ref': (self.mass_i_climb, 'kg'),
                    'mass_bounds': ((0, 100000), 'kg'),
                    'flight_path_angle_bounds': ((-90, 90), 'deg'),
                    'flight_path_angle_ref': (57.2958, 'deg'),
                    'angle_of_attack_bounds': ((-1, 7), 'deg'),
                }
            ),
        )

        ## Build Phases
        # Create a dymos phase object from the phasebuilderbase object
        self.climb = climb = climb_builder.build_phase(self.aviary_options)
        self.cruise = cruise = cruise_builder.build_phase(self.aviary_options)

        # Apply boundary constraints
        climb.set_state_options(Dynamic.Vehicle.MASS, fix_initial=True)
        climb.set_state_options(Dynamic.Mission.DISTANCE, fix_initial=True)
        climb.set_state_options(Dynamic.Mission.ALTITUDE, fix_initial=True)
        cruise.set_state_options('mass', fix_initial=False, input_initial=False)
        cruise.set_state_options('distance', fix_initial=False, input_initial=False)
        cruise.set_state_options(Dynamic.Mission.VELOCITY, fix_initial=False, fix_final=True)
        cruise.set_state_options(Dynamic.Mission.ALTITUDE, fix_initial=False, fix_final=True)
        cruise.set_state_options(
            Dynamic.Mission.FLIGHT_PATH_ANGLE, fix_initial=False, fix_final=True
        )

        # Define time options
        climb.set_time_options(
            fix_initial=True,
            fix_duration=False,
            units='s',
            duration_bounds=(self.t_i_climb, self.t_f_climb),
            duration_ref=self.t_duration_climb,
        )
        cruise.set_time_options(
            fix_initial=False,
            fix_duration=False,
            units='s',
            duration_bounds=(self.t_duration_cruise * 0.15, self.t_duration_cruise),
            duration_ref=self.t_duration_cruise,
            initial_bounds=(self.t_duration_climb * 0.25, self.t_duration_climb * 2),
        )

        # Add Phases to trajectory
        self.traj.add_phase('climb', climb)
        self.traj.add_phase('cruise', cruise)

        # Link Phases
        strong_couple = True
        phases = ['climb', 'cruise']
        self.traj.link_phases(
            phases,
            [
                'time',
                av.Dynamic.Vehicle.MASS,
                av.Dynamic.Mission.DISTANCE,
                Dynamic.Mission.ALTITUDE,
                Dynamic.Mission.FLIGHT_PATH_ANGLE,
                Dynamic.Mission.VELOCITY,
            ],
            connected=strong_couple,
        )
        self.traj.link_phases(
            phases, [av.Dynamic.Vehicle.ANGLE_OF_ATTACK, av.Dynamic.Vehicle.Propulsion.THROTTLE]
        )
        self.climb.set_control_options(av.Dynamic.Vehicle.ANGLE_OF_ATTACK, rate_continuity=False)
        self.climb.set_control_options(
            av.Dynamic.Vehicle.Propulsion.THROTTLE, rate_continuity=False
        )
        self.cruise.set_control_options(av.Dynamic.Vehicle.ANGLE_OF_ATTACK, rate_continuity=False)
        self.cruise.set_control_options(
            av.Dynamic.Vehicle.Propulsion.THROTTLE, rate_continuity=False
        )

        self.climb.add_parameter(
            Aircraft.Wing.AREA,
            val=1370,
            units='ft**2',
        )

        self.cruise.add_parameter(
            Aircraft.Wing.AREA,
            val=1370,
            units='ft**2',
        )
        self.externs = {'climb': {}, 'cruise': {}}

        # Objective Function
        self.prob.model.add_objective(
            f'traj.cruise.states:{Dynamic.Vehicle.MASS}',
            index=-1,
            ref=-2e5,
        )

        aviary_options = self.aviary_options
        prob = self.prob
        # Configure problem name
        prob.options['work_dir'] = 'test_climb_cruise_phase_' + self.time_stamp + '_out'
        externs = self.externs

        for default_subsys in self.default_mission_subsystems:
            subsystem_options = self.default_subsystem_options.get(default_subsys.name, {})
            params = default_subsys.get_parameters(
                aviary_inputs=aviary_options, subsystem_options=subsystem_options
            )
            for key, val in params.items():
                for phname in externs:
                    externs[phname][key] = val

        self.traj = setup_trajectory_params(
            prob.model, self.traj, aviary_options, external_parameters=externs
        )

        # Optimizer Definition
        driver = self.prob.driver = om.pyOptSparseDriver()
        driver.options['optimizer'] = 'IPOPT'
        driver.opt_settings['max_iter'] = 30000
        driver.opt_settings['tol'] = 1e-6
        driver.opt_settings['print_level'] = 5
        driver.opt_settings['mu_strategy'] = 'adaptive'

        # Constraint Definitions
        prob.model.add_constraint(
            'traj.climb.timeseries.dynamic_pressure', upper=225.0, units='lbf/ft**2', ref=250.0
        )
        climb.add_path_constraint(
            Dynamic.Mission.ALTITUDE,
            lower=self.alt_i_climb - 5,
            upper=self.alt_f_climb * 1.1,
            units='m',
        )
        climb.add_boundary_constraint(Dynamic.Mission.DISTANCE, loc='final', upper=150, units='NM')
        climb.add_path_constraint(
            Dynamic.Mission.FLIGHT_PATH_ANGLE, lower=-5.0, upper=25.0, units='deg'
        )
        climb.add_path_constraint(Dynamic.Mission.VELOCITY, lower=250, upper=500, units='kn')
        cruise.add_path_constraint(
            Dynamic.Mission.ALTITUDE,
            lower=self.alt_f_climb * 0.9,
            upper=self.alt_f_climb * 1.1,
            units='m',
        )
        cruise.add_boundary_constraint(Dynamic.Mission.DISTANCE, loc='final', lower=250, units='NM')
        cruise.add_path_constraint(
            Dynamic.Mission.FLIGHT_PATH_ANGLE, lower=-5.0, upper=25.0, units='deg'
        )
        cruise.add_path_constraint(Dynamic.Mission.VELOCITY, lower=400, upper=500, units='kn')

        # Problem Setup
        setup_model_options(prob, aviary_options, engine_models=self.engines)
        prob.setup(force_alloc_complex=True)

        # Initialize ODE
        prob.set_val('traj.climb.t_initial', 0.0, units='s')
        prob.set_val('traj.climb.t_duration', self.t_duration_climb, units='s')
        prob.set_val(
            'traj.climb.states:mass',
            self.climb.interp(Dynamic.Vehicle.MASS, ys=[self.mass_i_climb, self.mass_f_climb]),
            units='kg',
        )
        prob.set_val(
            'traj.climb.states:distance',
            self.climb.interp(
                Dynamic.Mission.DISTANCE, ys=[self.distance_i_climb, self.distance_f_climb]
            ),
            units='m',
        )
        prob.set_val(
            'traj.climb.states:altitude',
            self.climb.interp(Dynamic.Mission.ALTITUDE, ys=[self.alt_i_climb, self.alt_f_climb]),
            units='m',
        )
        prob.set_val(
            'traj.climb.states:velocity',
            self.climb.interp(Dynamic.Mission.VELOCITY, ys=[275.0, 450.0]),
            units='knot',
        )
        prob.set_val(
            'traj.climb.states:flight_path_angle',
            self.climb.interp(Dynamic.Mission.FLIGHT_PATH_ANGLE, ys=[5.0, 0.0]),
            units='deg',
        )
        prob.set_val(
            'traj.climb.controls:angle_of_attack',
            self.climb.interp(Dynamic.Vehicle.ANGLE_OF_ATTACK, ys=[8.0, 4.0]),
            units='deg',
        )
        prob.set_val(
            'traj.climb.controls:throttle',
            self.climb.interp(Dynamic.Vehicle.Propulsion.THROTTLE, ys=[1.0, 1.0]),
            units='unitless',
        )
        # Initialize Cruise ODE
        prob.set_val('traj.cruise.t_initial', self.t_duration_climb, units='s')
        prob.set_val('traj.cruise.t_duration', self.t_duration_cruise, units='s')
        prob.set_val(
            'traj.cruise.states:mass',
            self.cruise.interp(Dynamic.Vehicle.MASS, ys=[self.mass_f_climb, self.mass_f_cruise]),
            units='kg',
        )
        prob.set_val(
            'traj.cruise.states:distance',
            self.cruise.interp(
                Dynamic.Mission.DISTANCE, ys=[self.distance_f_climb, self.distance_f_climb * 2]
            ),
            units='m',
        )
        prob.set_val(
            'traj.cruise.states:altitude',
            self.cruise.interp(Dynamic.Mission.ALTITUDE, ys=[self.alt_f_climb, self.alt_f_climb]),
            units='m',
        )
        prob.set_val(
            'traj.cruise.states:velocity',
            self.cruise.interp(Dynamic.Mission.VELOCITY, ys=[450.0, 450.0]),
            units='knot',
        )
        prob.set_val(
            'traj.cruise.states:flight_path_angle',
            self.cruise.interp(Dynamic.Mission.FLIGHT_PATH_ANGLE, ys=[0, 0]),
            units='deg',
        )
        prob.set_val(
            'traj.cruise.controls:angle_of_attack',
            self.cruise.interp(Dynamic.Vehicle.ANGLE_OF_ATTACK, ys=[1.0, 1.0]),
            units='deg',
        )
        prob.set_val(
            'traj.cruise.controls:throttle',
            self.cruise.interp(Dynamic.Vehicle.Propulsion.THROTTLE, ys=[1.0, 1.0]),
            units='unitless',
        )

        # Run Optimizer
        dm.run_problem(
            prob,
            simulate=True,
            make_plots=False,
            simulation_record_file=os.path.join(prob.options['work_dir'], 'dymos_simulation.db'),
            simulate_kwargs={'times_per_seg': 100, 'atol': 1e-9, 'rtol': 1e-9},
        )

        prob.record('final')
        prob.cleanup()
        self.assertEqual(prob.driver.result['exit_status'], 'SUCCESS')
        print(prob.get_val('traj.cruise.timeseries.mass', 'lbm')[-1])
        return prob

    @require_pyoptsparse(optimizer='IPOPT')
    def test_descent(self):
        """Descent-like phase test (WindAxisPhase with no_climb=True, in place of
        olympus's DescentPhase).
        """
        # Phase Configuration
        num_segments_descent = 10
        descent_seg_ends, _ = dm.utils.lgl.lgl(num_segments_descent + 1)

        # Create Phase Transcriptions

        transcription_descent = dm.Radau(
            num_segments=num_segments_descent,
            order=3,
            compressed=True,
            segment_ends=descent_seg_ends,
        )

        # Create phase

        descent_builder = WindAxisPhase(
            'test_descent',
            subsystems=self.default_mission_subsystems,
            subsystem_options=self.default_subsystem_options,
            transcription=transcription_descent,
            user_options=(
                {
                    'altitude_ref': (self.alt_f_climb, 'm'),
                    'altitude_initial': (self.alt_f_climb, 'm'),
                    'altitude_final': (1, 'm'),
                    'altitude_bounds': ((1, self.alt_f_climb), 'm'),
                    'velocity_ref': (500.0, 'kn'),
                    'velocity_initial': (450.0, 'kn'),
                    'velocity_bounds': ((0, 1000), 'kn'),
                    'distance_bounds': ((1, 250), 'NM'),
                    'distance_ref': (50, 'NM'),
                    'mass_ref': (self.mass_i_climb, 'kg'),
                    'mass_initial': (self.mass_f_climb, 'kg'),
                    'mass_bounds': ((self.mass_f_climb / 2, self.mass_f_climb), 'kg'),
                    'flight_path_angle_bounds': ((-15.0, 10.0), 'deg'),
                    'angle_of_attack_bounds': ((-1.0, 7.0), 'deg'),
                    'flight_path_angle_ref': (57.2958, 'deg'),
                    'no_climb': (True, 'unitless'),
                }
            ),
        )

        ## Build Phase
        # Create a dymos phase object from the phasebuilderbase object
        self.descent = descent = descent_builder.build_phase(self.aviary_options)

        # Apply boundary constraints
        descent.set_state_options(Dynamic.Mission.DISTANCE, fix_initial=True)

        # Define time options
        descent.set_time_options(
            fix_initial=True,
            fix_duration=False,
            units='s',
            duration_bounds=(self.t_i_climb, self.t_f_climb),
            duration_ref=self.t_duration_climb,
        )

        # Add Phases to trajectory
        self.traj.add_phase('descent', descent)

        self.descent.add_parameter(
            Aircraft.Wing.AREA,
            val=1370,
            units='ft**2',
        )
        self.externs = {'descent': {}}

        # Objective Function
        self.prob.model.add_objective(
            f'traj.descent.states:{Dynamic.Vehicle.MASS}',
            index=-1,
            ref=-2e5,
        )

        aviary_options = self.aviary_options
        prob = self.prob
        # Configure problem name
        prob.options['work_dir'] = 'test_descent_phase_' + self.time_stamp + '_out'
        externs = self.externs

        for default_subsys in self.default_mission_subsystems:
            subsystem_options = self.default_subsystem_options.get(default_subsys.name, {})
            params = default_subsys.get_parameters(
                aviary_inputs=aviary_options, subsystem_options=subsystem_options
            )
            for key, val in params.items():
                for phname in externs:
                    externs[phname][key] = val

        self.traj = setup_trajectory_params(
            prob.model, self.traj, aviary_options, external_parameters=externs
        )

        # Optimizer Definition
        driver = self.prob.driver = om.pyOptSparseDriver()
        driver.options['optimizer'] = 'IPOPT'
        driver.opt_settings['max_iter'] = 100
        driver.opt_settings['tol'] = 1e-3
        driver.opt_settings['print_level'] = 5
        driver.opt_settings['mu_strategy'] = 'adaptive'

        # Problem Setup
        setup_model_options(prob, aviary_options, engine_models=self.engines)
        prob.setup(force_alloc_complex=True)

        # Initialize Descent ODE
        prob.set_val('traj.descent.t_initial', 0.0, units='s')
        prob.set_val('traj.descent.t_duration', self.t_duration_cruise, units='s')
        prob.set_val(
            'traj.descent.states:mass',
            self.descent.interp(Dynamic.Vehicle.MASS, ys=[self.mass_f_climb, self.mass_f_climb]),
            units='kg',
        )
        prob.set_val(
            'traj.descent.states:distance',
            self.descent.interp(Dynamic.Mission.DISTANCE, ys=[0, self.distance_f_climb * 4]),
            units='m',
        )
        prob.set_val(
            'traj.descent.states:altitude',
            self.descent.interp(Dynamic.Mission.ALTITUDE, ys=[self.alt_f_climb, 1.0]),
            units='m',
        )
        prob.set_val(
            'traj.descent.states:velocity',
            self.descent.interp(Dynamic.Mission.VELOCITY, ys=[450.0, 450.0]),
            units='knot',
        )
        prob.set_val(
            'traj.descent.states:flight_path_angle',
            self.descent.interp(Dynamic.Mission.FLIGHT_PATH_ANGLE, ys=[0.0, -1.0]),
            units='deg',
        )
        prob.set_val(
            'traj.descent.controls:angle_of_attack',
            self.descent.interp(Dynamic.Vehicle.ANGLE_OF_ATTACK, ys=[0.0, 0.0]),
            units='deg',
        )
        prob.set_val(
            'traj.descent.controls:throttle',
            self.descent.interp(Dynamic.Vehicle.Propulsion.THROTTLE, ys=[0.00, 0.0]),
            units='unitless',
        )

        # Run Optimizer
        dm.run_problem(
            prob,
            simulate=True,
            make_plots=False,
            simulation_record_file=os.path.join(prob.options['work_dir'], 'dymos_simulation.db'),
            simulate_kwargs={'times_per_seg': 100, 'atol': 1e-9, 'rtol': 1e-9},
        )

        prob.record('final')
        prob.cleanup()
        self.assertEqual(prob.driver.result['exit_status'], 'SUCCESS')
        print(prob.get_val('traj.descent.timeseries.mass', 'lbm')[-1])

        return prob

    @require_pyoptsparse(optimizer='IPOPT')
    def test_mission(self):
        """Climb+Cruise+Descent test, using three WindAxisPhase instances (with
        no_descent=True, no flags, and no_climb=True respectively) in place of
        olympus's ClimbPhase+CruisePhase+DescentPhase.
        """
        # Phase Configuration
        num_segments_climb = 5
        num_segments_cruise = 3
        num_segments_descent = 5
        climb_seg_ends, _ = dm.utils.lgl.lgl(num_segments_climb + 1)
        descent_seg_ends, _ = dm.utils.lgl.lgl(num_segments_descent + 1)

        # Create Phase Transcriptions
        transcription_climb = dm.Radau(
            num_segments=num_segments_climb,
            order=3,
            compressed=True,
            segment_ends=climb_seg_ends,
        )
        transcription_cruise = dm.Radau(num_segments=num_segments_cruise, order=3, compressed=True)
        transcription_descent = dm.Radau(
            num_segments=num_segments_descent,
            order=3,
            compressed=True,
            segment_ends=descent_seg_ends,
        )

        # Create phase
        climb_builder = WindAxisPhase(
            'test_climb',
            subsystems=self.default_mission_subsystems,
            subsystem_options=self.default_subsystem_options,
            transcription=transcription_climb,
            user_options=(
                {
                    'altitude_ref': (self.alt_f_climb, 'm'),
                    'altitude_initial': (self.alt_i_climb, 'm'),
                    'altitude_final': (self.alt_f_climb, 'm'),
                    'altitude_bounds': ((self.alt_i_climb, self.alt_f_climb), 'm'),
                    'flight_path_angle_bounds': ((-5.0, 25.0), 'deg'),
                    'flight_path_angle_ref': (57.2958, 'deg'),
                    'velocity_ref': (500.0, 'kn'),
                    'velocity_final': (450.0, 'kn'),
                    'velocity_bounds': ((250, 500), 'kn'),
                    'distance_bounds': ((0, 150), 'NM'),
                    'distance_ref': (170, 'NM'),
                    'mass_bounds': ((self.mass_min_climb, self.mass_i_climb), 'kg'),
                    'mass_initial': (self.mass_i_climb, 'kg'),
                    'mass_ref': (self.mass_i_climb, 'kg'),
                    'angle_of_attack_bounds': ((-1.0, 7.0), 'deg'),
                    'no_descent': (True, 'unitless'),
                }
            ),
        )
        cruise_builder = WindAxisPhase(
            'test_cruise',
            subsystems=self.default_mission_subsystems,
            subsystem_options=self.default_subsystem_options,
            transcription=transcription_cruise,
            user_options=(
                {
                    'altitude_ref': (self.alt_f_climb, 'm'),
                    'altitude_initial': (self.alt_f_climb, 'm'),
                    'velocity_ref': (500.0, 'kn'),
                    'velocity_final': (450.0, 'kn'),
                    'altitude_bounds': ((self.alt_f_climb * 0.9, self.alt_f_climb * 1.10), 'm'),
                    'altitude_final': (self.alt_f_climb, 'm'),
                    'velocity_bounds': ((400, 475), 'kn'),
                    'distance_bounds': ((90, 600), 'NM'),
                    'distance_ref': (600, 'NM'),
                    'mass_ref': (self.mass_i_climb, 'kg'),
                    'mass_bounds': ((self.mass_min_climb / 3, self.mass_i_climb), 'kg'),
                    'flight_path_angle_bounds': ((-5.0, 25.0), 'deg'),
                    'flight_path_angle_ref': (57.2958, 'deg'),
                    'angle_of_attack_bounds': ((-1.0, 7.0), 'deg'),
                }
            ),
        )
        descent_builder = WindAxisPhase(
            'test_descent',
            subsystems=self.default_mission_subsystems,
            subsystem_options=self.default_subsystem_options,
            transcription=transcription_descent,
            user_options=(
                {
                    'altitude_ref': (self.alt_f_climb, 'm'),
                    'altitude_initial': (self.alt_f_climb, 'm'),
                    'altitude_final': (1, 'm'),
                    'altitude_bounds': ((1, self.alt_f_climb), 'm'),
                    'altitude_constraint_ref': (self.alt_f_climb, 'm'),
                    'velocity_ref': (500.0, 'kn'),
                    'velocity_bounds': ((0, 1000), 'kn'),
                    'distance_bounds': ((500, 700), 'NM'),
                    'distance_ref': (700, 'NM'),
                    'mass_ref': (self.mass_i_climb, 'kg'),
                    'flight_path_angle_bounds': ((-15.0, 10.0), 'deg'),
                    'flight_path_angle_ref': (57.2958, 'deg'),
                    'angle_of_attack_bounds': ((-1.0, 7.0), 'deg'),
                    'no_climb': (True, 'unitless'),
                }
            ),
        )

        ## Build Phases
        # Create a dymos phase object from the phasebuilderbase object
        self.climb = climb = climb_builder.build_phase(self.aviary_options)
        self.cruise = cruise = cruise_builder.build_phase(self.aviary_options)
        self.descent = descent = descent_builder.build_phase(self.aviary_options)

        # Apply boundary constraints
        climb.set_state_options(Dynamic.Vehicle.MASS, fix_initial=True)
        climb.set_state_options(Dynamic.Mission.DISTANCE, fix_initial=True)

        # Define time options
        climb.set_time_options(
            fix_initial=True,
            fix_duration=False,
            units='s',
            duration_bounds=(self.t_i_climb, self.t_f_climb),
            duration_ref=self.t_duration_climb,
        )
        cruise.set_time_options(
            fix_initial=False,
            fix_duration=False,
            units='s',
            duration_bounds=(self.t_duration_cruise * 0.15, self.t_duration_cruise),
            duration_ref=self.t_duration_cruise,
            initial_bounds=(self.t_duration_climb * 0.25, self.t_duration_climb * 2),
        )
        descent.set_time_options(
            fix_initial=False,
            fix_duration=False,
            units='s',
            duration_bounds=(self.t_duration_cruise * 0.15, self.t_duration_cruise),
            duration_ref=self.t_duration_cruise,
            initial_bounds=(self.t_duration_climb * 2, self.t_duration_climb * 3),
        )

        # Add Phases to trajectory
        self.traj.add_phase('climb', climb)
        self.traj.add_phase('cruise', cruise)
        self.traj.add_phase('descent', descent)

        # Link Phases
        strong_couple = True
        phases = ['climb', 'cruise', 'descent']
        self.traj.link_phases(
            phases,
            [
                'time',
                av.Dynamic.Vehicle.MASS,
                av.Dynamic.Mission.DISTANCE,
                Dynamic.Mission.ALTITUDE,
                Dynamic.Mission.FLIGHT_PATH_ANGLE,
                Dynamic.Mission.VELOCITY,
            ],
            connected=strong_couple,
        )

        self.climb.add_parameter(
            Aircraft.Wing.AREA,
            val=1370,
            units='ft**2',
        )

        self.cruise.add_parameter(
            Aircraft.Wing.AREA,
            val=1370,
            units='ft**2',
        )

        self.descent.add_parameter(
            Aircraft.Wing.AREA,
            val=1370,
            units='ft**2',
        )
        self.externs = {'climb': {}, 'cruise': {}, 'descent': {}}

        # Objective Function
        self.prob.model.add_objective(
            f'traj.descent.states:{Dynamic.Vehicle.MASS}',
            index=-1,
            ref=-2e5,
        )

        aviary_options = self.aviary_options
        prob = self.prob
        # Configure problem name
        prob.options['work_dir'] = 'test_mission_phase_' + self.time_stamp + '_out'
        externs = self.externs

        for default_subsys in self.default_mission_subsystems:
            subsystem_options = self.default_subsystem_options.get(default_subsys.name, {})
            params = default_subsys.get_parameters(
                aviary_inputs=aviary_options, subsystem_options=subsystem_options
            )
            for key, val in params.items():
                for phname in externs:
                    externs[phname][key] = val

        self.traj = setup_trajectory_params(
            prob.model, self.traj, aviary_options, external_parameters=externs
        )

        # Optimizer Definition
        driver = self.prob.driver = om.pyOptSparseDriver()
        driver.options['optimizer'] = 'IPOPT'
        driver.opt_settings['max_iter'] = 500
        driver.opt_settings['tol'] = 1e-4
        driver.opt_settings['print_level'] = 5
        driver.opt_settings['mu_strategy'] = 'adaptive'

        # Constraint Definitions
        prob.model.add_constraint(
            'traj.climb.timeseries.dynamic_pressure', upper=225.0, units='lbf/ft**2', ref=250.0
        )
        prob.model.add_constraint(
            'traj.descent.timeseries.dynamic_pressure', upper=225.0, units='lbf/ft**2', ref=250.0
        )

        # Problem Setup
        setup_model_options(prob, aviary_options, engine_models=self.engines)
        prob.setup(force_alloc_complex=True)

        # Initialize ODE
        prob.set_val('traj.climb.t_initial', 0.0, units='s')
        prob.set_val('traj.climb.t_duration', self.t_duration_climb, units='s')
        prob.set_val(
            'traj.climb.states:mass',
            self.climb.interp(Dynamic.Vehicle.MASS, ys=[self.mass_i_climb, self.mass_f_climb]),
            units='kg',
        )
        prob.set_val(
            'traj.climb.states:distance',
            self.climb.interp(
                Dynamic.Mission.DISTANCE, ys=[self.distance_i_climb, self.distance_f_climb]
            ),
            units='m',
        )
        prob.set_val(
            'traj.climb.states:altitude',
            self.climb.interp(Dynamic.Mission.ALTITUDE, ys=[self.alt_i_climb, self.alt_f_climb]),
            units='m',
        )
        prob.set_val(
            'traj.climb.states:velocity',
            self.climb.interp(Dynamic.Mission.VELOCITY, ys=[275.0, 450.0]),
            units='knot',
        )
        prob.set_val(
            'traj.climb.states:flight_path_angle',
            self.climb.interp(Dynamic.Mission.FLIGHT_PATH_ANGLE, ys=[5.0, 0.0]),
            units='deg',
        )
        prob.set_val(
            'traj.climb.controls:angle_of_attack',
            self.climb.interp(Dynamic.Vehicle.ANGLE_OF_ATTACK, ys=[8.0, 4.0]),
            units='deg',
        )
        prob.set_val(
            'traj.climb.controls:throttle',
            self.climb.interp(Dynamic.Vehicle.Propulsion.THROTTLE, ys=[1.0, 1.0]),
            units='unitless',
        )
        # Initialize Cruise ODE
        prob.set_val('traj.cruise.t_initial', self.t_duration_climb, units='s')
        prob.set_val('traj.cruise.t_duration', self.t_duration_cruise, units='s')
        prob.set_val(
            'traj.cruise.states:mass',
            self.cruise.interp(Dynamic.Vehicle.MASS, ys=[self.mass_f_climb, self.mass_f_cruise]),
            units='kg',
        )
        prob.set_val(
            'traj.cruise.states:distance',
            self.cruise.interp(
                Dynamic.Mission.DISTANCE, ys=[self.distance_f_climb, self.distance_f_climb * 2]
            ),
            units='m',
        )
        prob.set_val(
            'traj.cruise.states:altitude',
            self.cruise.interp(Dynamic.Mission.ALTITUDE, ys=[self.alt_f_climb, self.alt_f_climb]),
            units='m',
        )
        prob.set_val(
            'traj.cruise.states:velocity',
            self.cruise.interp(Dynamic.Mission.VELOCITY, ys=[450.0, 450.0]),
            units='knot',
        )
        prob.set_val(
            'traj.cruise.states:flight_path_angle',
            self.cruise.interp(Dynamic.Mission.FLIGHT_PATH_ANGLE, ys=[1.0, 1.0]),
            units='deg',
        )
        prob.set_val(
            'traj.cruise.controls:angle_of_attack',
            self.cruise.interp(Dynamic.Vehicle.ANGLE_OF_ATTACK, ys=[1.0, 1.0]),
            units='deg',
        )
        prob.set_val(
            'traj.cruise.controls:throttle',
            self.cruise.interp(Dynamic.Vehicle.Propulsion.THROTTLE, ys=[1.0, 1.0]),
            units='unitless',
        )
        # Initialize Descent ODE
        prob.set_val('traj.descent.t_initial', self.t_duration_climb, units='s')
        prob.set_val('traj.descent.t_duration', self.t_duration_cruise, units='s')
        prob.set_val(
            'traj.descent.states:mass',
            self.descent.interp(Dynamic.Vehicle.MASS, ys=[self.mass_f_climb, self.mass_f_climb]),
            units='kg',
        )
        prob.set_val(
            'traj.descent.states:distance',
            self.descent.interp(
                Dynamic.Mission.DISTANCE, ys=[self.distance_f_climb * 2, self.distance_f_climb * 4]
            ),
            units='m',
        )
        prob.set_val(
            'traj.descent.states:altitude',
            self.descent.interp(Dynamic.Mission.ALTITUDE, ys=[self.alt_f_climb, 1.0]),
            units='m',
        )
        prob.set_val(
            'traj.descent.states:velocity',
            self.descent.interp(Dynamic.Mission.VELOCITY, ys=[450.0, 450.0]),
            units='knot',
        )
        prob.set_val(
            'traj.descent.states:flight_path_angle',
            self.descent.interp(Dynamic.Mission.FLIGHT_PATH_ANGLE, ys=[0.0, -1.0]),
            units='deg',
        )
        prob.set_val(
            'traj.descent.controls:angle_of_attack',
            self.descent.interp(Dynamic.Vehicle.ANGLE_OF_ATTACK, ys=[0.0, 0.0]),
            units='deg',
        )
        prob.set_val(
            'traj.descent.controls:throttle',
            self.descent.interp(Dynamic.Vehicle.Propulsion.THROTTLE, ys=[0.00, 0.0]),
            units='unitless',
        )

        # Run Optimizer
        dm.run_problem(
            prob,
            simulate=True,
            make_plots=False,
            simulation_record_file=os.path.join(prob.options['work_dir'], 'dymos_simulation.db'),
            simulate_kwargs={'times_per_seg': 100, 'atol': 1e-9, 'rtol': 1e-9},
        )

        prob.record('final')
        prob.cleanup()
        self.assertEqual(prob.driver.result['exit_status'], 'SUCCESS')
        print(prob.get_val('traj.descent.timeseries.mass', 'lbm')[-1])

        return prob


if __name__ == '__main__':
    unittest.main()
