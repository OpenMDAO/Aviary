"""Test the accuracy of the TwoDOFWindEOM on prescribed trajectories.

This uses a suite of artificial, analytically derived trajectories which
provide so-called "oracles" for comparison against.

"""

import unittest
import warnings

import numpy as np
import openmdao.api as om
from openmdao.utils import assert_utils

from aviary.mission.two_dof_wind.ode.two_dof_wind_eom import TwoDOFWindEOM
from aviary.utils.test_utils.IO_test_util import check_prob_outputs
from aviary.variable_info.functions import add_aviary_input, add_aviary_output
from aviary.variable_info.variables import Dynamic, Mission
# from aviary.utils.test_utils.two_dof_wind_eom_traj_plotter import _plot_trajectory

# TwoDOFWindEOM sources gravity via the standard Aviary option mechanism
# (Mission.GRAVITY) rather than a hardcoded constant, so pull the default
# value directly from the component to guarantee the oracles below use
# exactly the same gravitational acceleration as the component under test.
grav_english = TwoDOFWindEOM(num_nodes=1).options[Mission.GRAVITY][0]

# Parameters used to shape the "oracle" test trajectories.
_VL = 82.3  # ft/s
_VH0 = 5 * grav_english  # ft/s
_MASS = 0.137  # slug
_T = np.arange(0, 11)  # s
_NODES = len(_T)
_CD = 0.05


# Helper functions to streamline setup methods for test components.
def _setup_position_outputs(component: om.ExplicitComponent):
    """Declare position state outputs."""
    add_aviary_output(
        component, Dynamic.Mission.ALTITUDE, shape=_NODES, units='ft', desc='Vertical position'
    )
    add_aviary_output(
        component, Dynamic.Mission.DISTANCE, shape=_NODES, units='ft', desc='Horizontal position'
    )


def _setup_velocity_outputs(component: om.ExplicitComponent):
    """Declare general dynamic outputs."""
    add_aviary_output(component, Dynamic.Mission.ALTITUDE_RATE, shape=_NODES, units='ft/s')
    add_aviary_output(component, Dynamic.Mission.DISTANCE_RATE, shape=_NODES, units='ft/s')
    add_aviary_output(component, Dynamic.Mission.VELOCITY, shape=_NODES, units='ft/s')
    add_aviary_output(component, Dynamic.Mission.FLIGHT_PATH_ANGLE, shape=_NODES)


def _setup_acceleration_outputs(component: om.ExplicitComponent):
    """Declare general acceleration outputs."""
    add_aviary_output(
        component,
        Dynamic.Mission.VELOCITY_RATE,
        shape=_NODES,
        units='ft/s**2',
        desc='Tangential wind-axis acceleration',
    )
    add_aviary_output(component, Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE, shape=_NODES)


def _setup_load_outputs(component: om.ExplicitComponent):
    """Declare the generic force variables."""
    component.add_output(
        Dynamic.Vehicle.F_X_WIND,
        shape=_NODES,
        units='lbf',
        desc='Non-gravitational applied force in the direction of velocity',
    )
    component.add_output(
        Dynamic.Vehicle.F_Z_WIND,
        shape=_NODES,
        units='lbf',
        desc='Non-gravitational applied force perpendicular to velocity',
    )


class TestTwoDOFWindEOM(unittest.TestCase):
    class _Trajectory(om.ExplicitComponent):
        """Define common parameters for an oracle trajectory."""

        def setup(self):
            self.add_input('g', val=grav_english, units='ft/s**2')
            self.add_input('v_h0', shape=1, units='ft/s', desc='Initial vertical speed')
            self.add_input('v_l0', shape=1, units='ft/s', desc='Horizontal speed')
            self.add_input('t', shape=_NODES, units='s', desc='Time from start of trajectory')

    class _1dDragTrajectory(_Trajectory):
        def setup(self):
            """Add general trajectory parameters and drag."""
            super().setup()
            self.add_input('c_d', shape=1, units='slug/s')
            add_aviary_input(self, Dynamic.Vehicle.MASS, units='slug', shape_by_conn=True)

    class _NullPosition(om.IndepVarComp):
        def setup(self):
            add_aviary_output(self, Dynamic.Mission.ALTITUDE, shape=_NODES, units='ft')
            add_aviary_output(self, Dynamic.Mission.DISTANCE, shape=_NODES, units='ft')
            super().setup()

    class _NullVelocity(om.IndepVarComp):
        def setup(self):
            add_aviary_output(self, Dynamic.Mission.VELOCITY, shape=_NODES, units='ft/s')
            add_aviary_output(self, Dynamic.Mission.FLIGHT_PATH_ANGLE, shape=_NODES)
            add_aviary_output(self, Dynamic.Mission.ALTITUDE_RATE, shape=_NODES, units='ft/s')
            add_aviary_output(self, Dynamic.Mission.DISTANCE_RATE, shape=_NODES, units='ft/s')
            super().setup()

    class _NullAcceleration(om.IndepVarComp):
        def setup(self):
            self.add_output(Dynamic.Mission.VELOCITY_RATE, 0, shape=_NODES, units='ft/s**2')

            # Declare angular velocity as infinite, because there
            # doesn't seem to be a way to determine from a discretized
            # timeseries whether the angle is actually changing at any
            # given instant or not. If the velocity is passing through
            # zero (the system is not constantly at rest), it makes
            # sense for flight path angle rate of change to be infinite
            # instantaneously.
            self.add_output(
                Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE, np.nan, shape=_NODES, units='rad/s'
            )
            super().setup()

    class _NullLoads(om.ExplicitComponent):
        def setup(self):
            _setup_load_outputs(self)
            add_aviary_input(self, Dynamic.Vehicle.MASS, units='slug', shape_by_conn=True)

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            outputs[Dynamic.Vehicle.F_X_WIND] = 0
            outputs[Dynamic.Vehicle.F_Z_WIND] = -grav_english * inputs[Dynamic.Vehicle.MASS]

    class _ParabolicPosition(_Trajectory):
        """Compute a parabolic trajectory's position."""

        def setup(self):
            super().setup()
            _setup_position_outputs(self)

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            outputs[Dynamic.Mission.ALTITUDE] = (
                -inputs['g'] * inputs['t'] ** 2 / 2 + inputs['v_h0'] * inputs['t']
            )
            outputs[Dynamic.Mission.DISTANCE] = inputs['v_l0'] * inputs['t']

    @staticmethod
    def _constant_mass():
        """Mass is constant as input."""
        return om.IndepVarComp(Dynamic.Vehicle.MASS, shape=_NODES, units='slug')

    class _ParabolicVelocity(_Trajectory):
        """Compute a parabola's velocity magnitude and direction."""

        def setup(self):
            super().setup()
            _setup_velocity_outputs(self)

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            outputs[Dynamic.Mission.ALTITUDE_RATE] = inputs['v_h0'] - inputs['g'] * inputs['t']
            outputs[Dynamic.Mission.DISTANCE_RATE] = inputs['v_l0']
            outputs[Dynamic.Mission.VELOCITY] = (
                inputs['v_l0'] ** 2 + (inputs['v_h0'] - inputs['g'] * inputs['t']) ** 2
            ) ** 0.5
            outputs[Dynamic.Mission.FLIGHT_PATH_ANGLE] = np.arctan2(
                (inputs['v_h0'] - inputs['g'] * inputs['t']), inputs['v_l0']
            )

    class _ParabolicAcceleration(_Trajectory):
        """Compute state rates for a parabolic trajectory."""

        def setup(self):
            super().setup()
            _setup_acceleration_outputs(self)

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            outputs[Dynamic.Mission.VELOCITY_RATE] = (
                -inputs['g']
                * (inputs['v_h0'] - inputs['g'] * inputs['t'])
                / (inputs['v_l0'] ** 2 + (inputs['v_h0'] - inputs['g'] * inputs['t']) ** 2) ** 0.5
            )
            outputs[Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE] = (
                -inputs['g']
                * inputs['v_l0']
                / (inputs['v_l0'] ** 2 + (inputs['v_h0'] - inputs['g'] * inputs['t']) ** 2)
            )

    class _ParabolicLoads(_Trajectory):
        def setup(self):
            super().setup()
            _setup_load_outputs(self)

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            outputs[Dynamic.Vehicle.F_X_WIND] = 0
            outputs[Dynamic.Vehicle.F_Z_WIND] = 0

    class _UnacceleratedPosition(_Trajectory):
        def setup(self):
            super().setup()
            _setup_position_outputs(self)

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            outputs[Dynamic.Mission.ALTITUDE] = inputs['v_h0'] * inputs['t']
            outputs[Dynamic.Mission.DISTANCE] = inputs['v_l0'] * inputs['t']

    class _UnacceleratedVelocity(_Trajectory):
        def setup(self):
            super().setup()
            _setup_velocity_outputs(self)

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            outputs[Dynamic.Mission.VELOCITY] = np.linalg.norm([inputs['v_h0'], inputs['v_l0']])
            outputs[Dynamic.Mission.FLIGHT_PATH_ANGLE] = np.arctan2(inputs['v_h0'], inputs['v_l0'])
            outputs[Dynamic.Mission.ALTITUDE_RATE] = inputs['v_h0']
            outputs[Dynamic.Mission.DISTANCE_RATE] = inputs['v_l0']

    class _UnacceleratedAcceleration(om.IndepVarComp):
        def setup(self):
            self.add_output(Dynamic.Mission.VELOCITY_RATE, 0, shape=_NODES, units='ft/s**2')
            self.add_output(Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE, 0, shape=_NODES, units='rad/s')

    class _UnacceleratedLoads(_Trajectory):
        def setup(self):
            super().setup()
            self.add_output(Dynamic.Vehicle.F_X_WIND, shape=_NODES, units='lbf')
            self.add_output(Dynamic.Vehicle.F_Z_WIND, shape=_NODES, units='lbf')
            self.add_input(Dynamic.Vehicle.MASS, units='slug', shape_by_conn=True)
            self.add_input(Dynamic.Mission.FLIGHT_PATH_ANGLE, units='rad', shape_by_conn=True)

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            sin_gamma = np.sin(inputs[Dynamic.Mission.FLIGHT_PATH_ANGLE])
            outputs[Dynamic.Vehicle.F_X_WIND] = (
                inputs[Dynamic.Vehicle.MASS] * grav_english * sin_gamma
            )
            cos_gamma = np.cos(inputs[Dynamic.Mission.FLIGHT_PATH_ANGLE])
            outputs[Dynamic.Vehicle.F_Z_WIND] = (
                -inputs[Dynamic.Vehicle.MASS] * grav_english * cos_gamma
            )

    class _1dDragPosition(_ParabolicPosition):
        """Compute position for a trajectory with horizontal force."""

        def setup(self):
            super().setup()
            self.add_input('c_d', units='slug/s', shape_by_conn=True)
            self.add_input(Dynamic.Vehicle.MASS, units='slug', shape_by_conn=True)

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            outputs[Dynamic.Mission.ALTITUDE] = (
                -inputs['g'] * inputs['t'] ** 2 / 2 + inputs['v_h0'] * inputs['t']
            )
            outputs[Dynamic.Mission.DISTANCE] = (
                -inputs['v_l0']
                * inputs[Dynamic.Vehicle.MASS]
                * (np.exp(-inputs['t'] * inputs['c_d'] / inputs[Dynamic.Vehicle.MASS]) + 1)
                / (inputs['c_d'])
            )

    class _1dDragVelocity(_1dDragTrajectory):
        """Compute a horizontal-force trajectory's velocity."""

        def setup(self):
            super().setup()
            _setup_velocity_outputs(self)

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            m = inputs[Dynamic.Vehicle.MASS]
            v_l = inputs['v_l0'] * np.exp(-inputs['c_d'] * inputs['t'] / m)
            v_h = inputs['v_h0'] - inputs['g'] * inputs['t']
            outputs[Dynamic.Mission.DISTANCE_RATE] = v_l
            outputs[Dynamic.Mission.ALTITUDE_RATE] = v_h
            outputs[Dynamic.Mission.VELOCITY] = np.sqrt(v_l**2 + v_h**2)
            outputs[Dynamic.Mission.FLIGHT_PATH_ANGLE] = np.arctan2(v_h, v_l)

    class _1dDragAcceleration(_1dDragTrajectory):
        """Compute state rates for a horizontal-force trajectory."""

        def setup(self):
            super().setup()
            _setup_acceleration_outputs(self)

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            g = inputs['g']
            m = inputs[Dynamic.Vehicle.MASS]
            c_d = inputs['c_d']
            v_l0 = inputs['v_l0']
            v_h0 = inputs['v_h0']
            t = inputs['t']

            outputs[Dynamic.Mission.VELOCITY_RATE] = (
                -1.0 * c_d * v_l0**2 * np.exp(-2 * c_d * t / m) / m - 1.0 * g * (-g * t + v_h0)
            ) / (v_l0**2 * np.exp(-2 * c_d * t / m) + (-g * t + v_h0) ** 2) ** 0.5
            outputs[Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE] = -c_d * v_l0 * (g * t - v_h0) * np.exp(
                -c_d * t / m
            ) / (
                m * (v_l0**2 * np.exp(-2 * c_d * t / m) + (-g * t + v_h0) ** 2)
            ) - g * v_l0 * np.exp(-c_d * t / m) / (
                v_l0**2 * np.exp(-2 * c_d * t / m) + (-g * t + v_h0) ** 2
            )

    class _1dDragLoads(_1dDragTrajectory):
        """Compute a load proportional to horizontal velocity."""

        def setup(self):
            super().setup()
            _setup_load_outputs(self)
            self.add_input(Dynamic.Mission.FLIGHT_PATH_ANGLE, shape_by_conn=True, units='rad')

        def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
            m = inputs[Dynamic.Vehicle.MASS]
            force_horizontal = (
                -inputs['c_d'] * inputs['v_l0'] * np.exp(-inputs['c_d'] * inputs['t'] / m)
            )
            cos_gamma = np.cos(inputs[Dynamic.Mission.FLIGHT_PATH_ANGLE])
            sin_gamma = np.sin(inputs[Dynamic.Mission.FLIGHT_PATH_ANGLE])
            outputs[Dynamic.Vehicle.F_X_WIND] = force_horizontal * cos_gamma
            outputs[Dynamic.Vehicle.F_Z_WIND] = force_horizontal * sin_gamma

    class _RealisticPosition(om.IndepVarComp):
        """These are from test_climb_cruise_phases at 5030d7438."""

        _ALTITUDE = [
            0,
            3854.53545262,
            8704.1231965,
            10074.90501454,
            10074.90501454,
            15523.42128344,
            21038.08073609,
            22455.59410682,
            22455.59410682,
            25663.02085383,
            28974.24617834,
        ]
        _DISTANCE = [
            0.0,
            23632.94876759,
            58582.22610914,
            70214.92495177,
            70214.92495177,
            127883.02395859,
            215199.628627,
            244411.47522008,
            244411.47522008,
            327392.43501308,
            448850.50616381,
        ]

        def setup(self):
            self.add_output(Dynamic.Mission.ALTITUDE, val=np.array(self._ALTITUDE), units='ft')
            self.add_output(Dynamic.Mission.DISTANCE, val=np.array(self._DISTANCE), units='ft')

    class _RealisticVelocity(om.IndepVarComp):
        """These are from test_climb_cruise_phases at 5030d7438."""

        _ALTITUDE_RATE = [
            73.7537538,
            70.01080043,
            60.65615043,
            57.00844371,
            57.00844371,
            43.4294224,
            30.99506869,
            28.01516077,
            28.01516077,
            21.69107718,
            15.83582647,
        ]
        _DISTANCE_RATE = [
            428.81339886,
            455.29253726,
            492.31552015,
            503.66038342,
            503.66038342,
            551.4163887,
            605.40023729,
            620.50369465,
            620.50369465,
            656.92993086,
            697.32626251,
        ]
        _VELOCITY = [
            257.79551454,
            272.92405152,
            293.89450522,
            300.3160911,
            300.3160911,
            327.71700426,
            359.159625,
            368.01290098,
            368.01290098,
            389.4324576,
            413.26103593,
        ]
        _GAMMA = [
            0.17032846,
            0.15257594,
            0.12258806,
            0.11270857,
            0.11270857,
            0.07859751,
            0.05115299,
            0.04511842,
            0.04511842,
            0.03300687,
            0.02270545,
        ]

        def setup(self):
            self.add_output(
                Dynamic.Mission.ALTITUDE_RATE, val=np.array(self._ALTITUDE_RATE), units='ft/s'
            )
            self.add_output(
                Dynamic.Mission.DISTANCE_RATE, val=np.array(self._DISTANCE_RATE), units='ft/s'
            )
            self.add_output(Dynamic.Mission.VELOCITY, val=np.array(self._VELOCITY), units='kn')
            self.add_output(
                Dynamic.Mission.FLIGHT_PATH_ANGLE, val=np.array(self._GAMMA), units='rad'
            )

    class _RealisticAcceleration(om.IndepVarComp):
        """These are from test_climb_cruise_phases at 5030d7438."""

        _VELOCITY_RATE = [
            0.46864321,
            0.48316989,
            0.46997775,
            0.46073587,
            0.46073587,
            0.38938483,
            0.32088492,
            0.30702107,
            0.30702107,
            0.25241548,
            0.20133652,
        ]
        _GAMMA_RATE = [
            -2.82076912e-04,
            -3.74186318e-04,
            -4.23854348e-04,
            -3.87486788e-04,
            -3.87486788e-04,
            -2.45863733e-04,
            -1.34766384e-04,
            -1.17574355e-04,
            -1.17574355e-04,
            -7.29042615e-05,
            -4.95086074e-05,
        ]

        def setup(self):
            self.add_output(
                Dynamic.Mission.VELOCITY_RATE, val=np.array(self._VELOCITY_RATE), units='ft/s**2'
            )
            self.add_output(
                Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE,
                val=np.array(self._GAMMA_RATE),
                units='rad/s',
            )

    class _RealisticLoads(om.IndepVarComp):
        """These are from test_climb_cruise_phases at 5030d7438."""

        _F_X_WIND = [
            32212.5951492,
            29179.66211815,
            23870.72019242,
            22097.16079379,
            22097.16079379,
            15756.08131986,
            10596.32679791,
            9469.27619844,
            9469.27619844,
            7064.95519951,
            4997.95373034,
        ]
        _F_Z_WIND = [
            -171800.02588846,
            -171760.48073575,
            -171932.42394986,
            -172111.55270891,
            -172111.55270891,
            -172599.85838129,
            -172747.1582107,
            -172715.4403628,
            -172715.4403628,
            -172612.98021953,
            -172344.18733391,
        ]

        def setup(self):
            self.add_output(Dynamic.Vehicle.F_X_WIND, val=np.array(self._F_X_WIND), units='lbf')
            self.add_output(Dynamic.Vehicle.F_Z_WIND, val=np.array(self._F_Z_WIND), units='lbf')

    class _RealisticMass(om.IndepVarComp):
        """These are from test_climb_cruise_phases at 5030d7438."""

        _MASS = [
            175000.0,
            174726.36896646,
            174380.59255646,
            174281.25785779,
            174281.25785779,
            173871.55458605,
            173414.31338238,
            173285.11486112,
            173285.11486112,
            172964.79941368,
            172573.89425344,
        ]

        def setup(self):
            self.add_output(Dynamic.Vehicle.MASS, val=np.array(self._MASS), units='lbm')

    _ORACLE_COMPONENTS = {
        'null': {
            'position': _NullPosition(),
            'velocity': _NullVelocity(),
            'acceleration': _NullAcceleration(),
            'loads': _NullLoads(),
            'inertia': _constant_mass(),
        },
        'parabola': {
            'position': _ParabolicPosition(),
            'inertia': _constant_mass(),
            'velocity': _ParabolicVelocity(),
            'acceleration': _ParabolicAcceleration(),
            'loads': _ParabolicLoads(),
        },
        'cruise': {
            'position': _UnacceleratedPosition(),
            'inertia': _constant_mass(),
            'velocity': _UnacceleratedVelocity(),
            'acceleration': _UnacceleratedAcceleration(),
            'loads': _UnacceleratedLoads(),
        },
        'descent': {
            'position': _UnacceleratedPosition(),
            'inertia': _constant_mass(),
            'velocity': _UnacceleratedVelocity(),
            'acceleration': _UnacceleratedAcceleration(),
            'loads': _UnacceleratedLoads(),
        },
        'one_d_drag': {
            'position': _1dDragPosition(),
            'inertia': _constant_mass(),
            'velocity': _1dDragVelocity(),
            'acceleration': _1dDragAcceleration(),
            'loads': _1dDragLoads(),
        },
        'realistic': {
            'position': _RealisticPosition(),
            'inertia': _RealisticMass(),
            'velocity': _RealisticVelocity(),
            'acceleration': _RealisticAcceleration(),
            'loads': _RealisticLoads(),
        },
    }

    _ORACLE_PARAMS = {
        'null': [dict(name='mass', val=_MASS, units='slug')],
        'parabola': [
            dict(name='v_l0', val=_VL, units='ft/s'),
            dict(name='v_h0', val=_VH0, units='ft/s'),
            dict(name='g', val=grav_english, units='ft/s**2'),
            dict(name='t', val=_T, units='s'),
            dict(name='mass', val=_MASS, units='slug'),
        ],
        'cruise': [
            dict(name='v_l0', val=328.08, units='ft/s'),
            dict(name='v_h0', val=0, units='ft/s'),
            dict(name='t', val=_T, units='s'),
            dict(name='mass', val=_MASS, units='slug'),
        ],
        'descent': [
            dict(name='v_l0', val=98.425, units='ft/s'),
            dict(name='v_h0', val=-6.56, units='ft/s'),
            dict(name='t', val=_T, units='s'),
            dict(name='mass', val=_MASS, units='slug'),
        ],
        'one_d_drag': [
            dict(name='v_l0', val=_VL, units='ft/s'),
            dict(name='v_h0', val=_VH0, units='ft/s'),
            dict(name='g', val=grav_english, units='ft/s**2'),
            dict(name='t', val=_T, units='s'),
            dict(name='mass', val=_MASS, units='slug'),
            dict(name='c_d', val=_CD, units=None),
        ],
        'realistic': [],
    }

    @classmethod
    def setUpClass(cls) -> None:
        # Suppress expected warnings for zero-velocity case.
        warnings.filterwarnings(
            'ignore',
            'invalid value encountered in divide',
            RuntimeWarning,
            'aviary.mission.two_dof_wind.ode.two_dof_wind_eom',
            178,
        )
        warnings.filterwarnings(
            'ignore',
            'All-NaN',
            om.OpenMDAOWarning,
            'openmdao.visualization.n2_viewer.n2_viewer',
            115,
        )

    def setUp(self) -> None:
        self._fixture_problem = om.Problem(reports=False)
        self._fixture_problem.model.add_subsystem(
            'eom', TwoDOFWindEOM(num_nodes=_NODES), promotes=['*']
        )

        self._fixture_problem.setup(force_alloc_complex=True)
        self._fixture_problem.final_setup()

        self._oracle_problem = om.Problem(reports=False)

        # Add predefined trajectory oracle components to a Group.
        self._oracles = {}
        for name, components in self._ORACLE_COMPONENTS.items():
            group = om.Group()
            self._oracle_problem.model.add_subsystem(name, group)
            for component_name, component in components.items():
                group.add_subsystem(component_name, component, promotes=['*'])
            self._oracles[name] = group
        self._oracle_problem.setup()

        self._fixture_input_list = self._fixture_problem.model.list_inputs(
            includes='*eom*', out_stream=None, units=True, shape=True, prom_name=True
        )

    def _evaluate_models(self, oracle: om.Group, params):
        for parameter_data in params:
            oracle.set_val(**parameter_data)
        self._oracle_problem.run_model()

        for var_name, fixture_meta in self._fixture_input_list:
            val = oracle.get_val(fixture_meta['prom_name'], fixture_meta['units'])
            self._fixture_problem.set_val(name=var_name, val=val, units=fixture_meta['units'])
        self._fixture_problem.run_model()

    def test_compute(self):
        for traj_name, oracle in self._oracles.items():
            with self.subTest(test_trajectory=traj_name):
                self._evaluate_models(oracle, self._ORACLE_PARAMS[traj_name])

                if traj_name == 'realistic':
                    tol = 5e-4
                else:
                    tol = 1e-5

                check_prob_outputs(
                    self._fixture_problem,
                    {
                        output: oracle.get_val(output)
                        for output in [
                            Dynamic.Mission.ALTITUDE_RATE,
                            Dynamic.Mission.DISTANCE_RATE,
                            Dynamic.Mission.VELOCITY_RATE,
                        ]
                    },
                    rtol=tol,
                )
                if np.all(np.abs(oracle.get_val(Dynamic.Mission.VELOCITY) > 0)):
                    assert_utils.assert_near_equal(
                        self._fixture_problem.get_val(
                            Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE, 'rad/s'
                        ),
                        oracle.get_val(Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE, 'rad/s'),
                        tol,
                    )

                # _plot_trajectory(oracle)

    def test_compute_partials(self) -> None:
        for oracle_name, oracle in self._oracles.items():
            if np.all(np.abs(oracle.get_val(Dynamic.Mission.VELOCITY)) > 0):
                self._evaluate_models(oracle, self._ORACLE_PARAMS[oracle_name])
                tolerance = 1.7e-5 if 'realistic' in oracle_name else 1e-6
                partials_data = self._fixture_problem.check_partials(
                    method='cs',
                    compact_print=True,
                    show_only_incorrect=True,
                    rel_err_tol=tolerance,
                )
                assert_utils.assert_check_partials(partials_data, atol=1e-6, rtol=tolerance)


if __name__ == '__main__':
    unittest.main()
