import unittest

import dymos as dm
import os.path
import numpy as np
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials
from openmdao.utils.testing_utils import use_tempdirs, require_pyoptsparse

from aviary.mission.wind_axis.ode.wind_axis_ode import WindAxisODE
from aviary.subsystems.propulsion.utils import build_engine_deck
from aviary.utils.aviary_values import AviaryValues
from aviary.utils.functions import get_path
from aviary.utils.test_utils.default_subsystems import get_default_subsystems
from aviary.variable_info.enums import Verbosity
from aviary.variable_info.functions import setup_model_options
from aviary.variable_info.variables import Aircraft, Dynamic, Settings
from aviary.constants import GRAV_EARTH
from aviary.mission.wind_axis.ode.wind_axis_ode import WindAxisODE
from scipy.optimize import root

@use_tempdirs
class WindAxisODETestCase(unittest.TestCase):
    """Test the wind-axis ODE."""

    def setUp(self):
        self.prob = om.Problem()

        aviary_options = AviaryValues()
        aviary_options.set_val(
            Aircraft.Engine.DATA_FILE, get_path('models/engines/turbofan_23k_1.csv')
        )
        aviary_options.set_val(Aircraft.Engine.REFERENCE_SLS_THRUST, 28690.0, units='lbf')
        aviary_options.set_val(Aircraft.Engine.NUM_ENGINES, np.array([2]))
        aviary_options.set_val(Aircraft.Engine.GLOBAL_THROTTLE, True)
        aviary_options.set_val(Settings.VERBOSITY, Verbosity.QUIET)

        default_mission_subsystems = [
            get_default_subsystems('GASP', [build_engine_deck(aviary_options)])[k]
            for k in ['propulsion', 'aerodynamics']
        ]

        subsystem_options = {
            'aerodynamics': {
                'method': 'tabular_cruise',
                'aero_data': (
                    'models/aircraft/large_single_aisle_1/large_single_aisle_1_aero_free.txt'
                ),
            }
        }

        self.sys = self.prob.model = WindAxisODE(
            num_nodes=2,
            aviary_options=aviary_options,
            subsystems=default_mission_subsystems,
            subsystem_options=subsystem_options,
        )

        setup_model_options(self.prob, aviary_options)

    def test_wind_axis_ode(self):
        self.prob.setup(check=False, force_alloc_complex=True)

        nn = 2
        self.prob.set_val(
            Dynamic.Vehicle.Propulsion.THROTTLE, np.full(nn, 0.8), units='unitless'
        )
        self.prob.set_val(Dynamic.Mission.ALTITUDE, np.array([15000.0, 25000.0]), units='ft')
        self.prob.set_val(Dynamic.Mission.VELOCITY, np.array([450.0, 480.0]), units='kn')
        self.prob.set_val(Dynamic.Vehicle.MASS, np.array([160000.0, 155000.0]), units='lbm')
        self.prob.set_val(Dynamic.Vehicle.ANGLE_OF_ATTACK, np.array([1.0, 2.0]), units='deg')
        self.prob.set_val(
            Dynamic.Mission.FLIGHT_PATH_ANGLE, np.array([0.01, 0.02]), units='rad'
        )

        self.prob.run_model()

        partial_data = self.prob.check_partials(
            out_stream=None, method='cs', excludes=['*params*', '*aero*']
        )
        assert_check_partials(partial_data, atol=1e-8, rtol=1e-8)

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

    @require_pyoptsparse(optimizer='SNOPT')
    def test_ballistic(self):
        """A WindAxisODE phase with no aero/propulsion subsystems (hence zero
        lift/drag/thrust) reduces to a textbook ballistic trajectory. Maximizing
        the distance traveled subject to an altitude floor should match the
        closed-form projectile-motion solution.
        """
        prob = om.Problem()
        prob.driver = om.pyOptSparseDriver()
        prob.driver.options['optimizer'] = 'SNOPT'
        # prob.driver.opt_settings['max_iter'] = 1000
        # prob.driver.opt_settings['tol'] = 1e-6
        # prob.driver.opt_settings['print_level'] = 5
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

if __name__ == '__main__':
    unittest.main()
