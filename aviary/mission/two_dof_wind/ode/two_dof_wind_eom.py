"""Define equations of motion for generalized forces formulation."""

import numpy as np
import openmdao.api as om

from aviary.variable_info.functions import add_aviary_option
from aviary.variable_info.variables import Dynamic, Mission


class TwoDOFWindEOM(om.ExplicitComponent):
    """Provide relations between states and state rates for 3DOF flight.

    This `ExplicitComponent` provides the core of ODEs used for mission
    analysis involving aeropropulsive coupling, e.g. for novel concepts
    with unconventional propulsion-airframe integration architectures. It
    takes a subset of the defined states, the forces in the general wind
    axis system, and outputs state rates for all kinematic states.

    To use this equations of motion component, you'd typically include a
    subsystem in your ODE which interfaces between the raw forces output
    from your aeropropulsive analysis (e.g., thrust from an engine deck
    and lift/drag from an aerodynamics model) and the generic, resultant
    f_x and f_z force components used here, unless you're using an
    aeropropulsive analysis which provides these forces directly.

    Inputs:
    velocity (state) [ft/s]
    mass (state) [slug]
    Force in wind axis perpendicular to velocity, positive down [lbf]
    flight_path_angle (state) [rad]
    Force in wind axis parallel to velocity [lbf]

    Outputs:
    altitude_rate (state rate) [ft/s]
    distance_rate (state rate) [ft/s]
    velocity_rate (state rate) [ft/s**2]
    flight_path_angle_rate (state rate) [rad/s]

    Parameters
    ----------
    num_nodes : int
        Option for number of timeseries nodes to vectorize over

    Notes
    -----
    See reference [1]_ for more info on these equations of motion.

    The equations assume a fixed gravitational acceleration to
    compute the effect of weight, given the mass input.

    References
    ----------
    .. [1] Harrison, E., Moore, S., Dorca, B.-P., D'Cruz, R., Ahuja, J.,
       Perron, C., and Mavris, D., "Development and Testing of a Kinetic
       Formulation for Aircraft Mission Analysis," AIAA AVIATION FORUM
       AND ASCEND 2025, American Institute of Aeronautics and
       Astronautics, Reston, Virginia, 2025.
       https://doi.org/10.2514/6.2025-3572.
    """

    def initialize(self):
        self.options.declare('num_nodes', types=int)
        add_aviary_option(self, Mission.GRAVITY, units='ft/s**2')

    def setup(self):
        nn = self.options['num_nodes']
        arange = np.arange(nn)

        self.add_input(
            Dynamic.Mission.VELOCITY,
            val=np.zeros(nn),
            units='ft/s',
            desc='true air speed',
        )
        self.add_input(
            Dynamic.Vehicle.MASS,
            val=np.zeros(nn),
            units='slug',
            desc='mass of aircraft',
        )
        self.add_input(
            Dynamic.Vehicle.F_Z_WIND,
            val=np.zeros(nn),
            units='lbf',
            desc='Wind Axis z-force',
        )
        self.add_input(
            Dynamic.Mission.FLIGHT_PATH_ANGLE,
            val=np.zeros(nn),
            units='rad',
            desc='Flight Path Angle',
        )
        self.add_input(
            Dynamic.Vehicle.F_X_WIND,
            val=np.zeros(nn),
            units='lbf',
            desc='Wind Axis x-force',
        )

        self.add_output(
            Dynamic.Mission.ALTITUDE_RATE,
            val=np.zeros(nn),
            units='ft/s',
            desc='rate of change of altitude',
        )
        self.add_output(
            Dynamic.Mission.DISTANCE_RATE,
            val=np.zeros(nn),
            units='ft/s',
            desc='rate of change of horizontal distance covered',
        )
        self.add_output(
            Dynamic.Mission.VELOCITY_RATE,
            val=np.zeros(nn),
            units='ft/s/s',
            desc='rate of change of TAS',
        )
        self.add_output(
            Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE,
            val=np.zeros(nn),
            units='rad/s',
            desc='rate of change of flight path angle',
        )

        self.declare_partials(
            Dynamic.Mission.VELOCITY_RATE,
            [
                Dynamic.Vehicle.F_X_WIND,
                Dynamic.Mission.FLIGHT_PATH_ANGLE,
                Dynamic.Vehicle.MASS,
            ],
            rows=arange,
            cols=arange,
        )
        self.declare_partials(
            Dynamic.Mission.ALTITUDE_RATE,
            [
                Dynamic.Mission.VELOCITY,
                Dynamic.Mission.FLIGHT_PATH_ANGLE,
            ],
            rows=arange,
            cols=arange,
        )
        self.declare_partials(
            Dynamic.Mission.DISTANCE_RATE,
            [
                Dynamic.Mission.VELOCITY,
                Dynamic.Mission.FLIGHT_PATH_ANGLE,
            ],
            rows=arange,
            cols=arange,
        )
        self.declare_partials(
            Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE,
            [
                Dynamic.Vehicle.F_Z_WIND,
                Dynamic.Vehicle.MASS,
                Dynamic.Mission.FLIGHT_PATH_ANGLE,
                Dynamic.Mission.VELOCITY,
            ],
            rows=arange,
            cols=arange,
        )

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        # Constants
        g = self.options[Mission.GRAVITY][0]

        # Inputs
        f_x = inputs[Dynamic.Vehicle.F_X_WIND]
        f_z = inputs[Dynamic.Vehicle.F_Z_WIND]
        gamma = inputs[Dynamic.Mission.FLIGHT_PATH_ANGLE]
        m = inputs[Dynamic.Vehicle.MASS]
        v = inputs[Dynamic.Mission.VELOCITY]

        # Rates
        v_dot = (1 / m) * f_x - g * np.sin(gamma)
        gamma_dot = -((1 / m) * f_z + g * np.cos(gamma)) / v
        h_dot = v * np.sin(gamma)
        s_dot = v * np.cos(gamma)

        # Outputs
        outputs[Dynamic.Mission.VELOCITY_RATE] = v_dot
        outputs[Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE] = gamma_dot
        outputs[Dynamic.Mission.DISTANCE_RATE] = s_dot
        outputs[Dynamic.Mission.ALTITUDE_RATE] = h_dot

    def compute_partials(self, inputs, partials, discrete_inputs=None, discrete_outputs=None):
        # Constants
        g = self.options[Mission.GRAVITY][0]

        # Inputs
        v = inputs[Dynamic.Mission.VELOCITY]
        gamma = inputs[Dynamic.Mission.FLIGHT_PATH_ANGLE]
        m = inputs[Dynamic.Vehicle.MASS]
        f_x = inputs[Dynamic.Vehicle.F_X_WIND]
        f_z = inputs[Dynamic.Vehicle.F_Z_WIND]

        j = partials
        j[Dynamic.Mission.ALTITUDE_RATE, Dynamic.Mission.VELOCITY] = np.sin(gamma)
        j[Dynamic.Mission.ALTITUDE_RATE, Dynamic.Mission.FLIGHT_PATH_ANGLE] = v * np.cos(gamma)

        j[Dynamic.Mission.DISTANCE_RATE, Dynamic.Mission.VELOCITY] = np.cos(gamma)
        j[Dynamic.Mission.DISTANCE_RATE, Dynamic.Mission.FLIGHT_PATH_ANGLE] = -v * np.sin(gamma)

        j[Dynamic.Mission.VELOCITY_RATE, Dynamic.Vehicle.F_X_WIND] = 1 / m
        j[Dynamic.Mission.VELOCITY_RATE, Dynamic.Vehicle.MASS] = -f_x * m ** (-2)
        j[Dynamic.Mission.VELOCITY_RATE, Dynamic.Mission.FLIGHT_PATH_ANGLE] = -g * np.cos(gamma)

        j[Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE, Dynamic.Vehicle.F_Z_WIND] = -1 / (v * m)
        j[Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE, Dynamic.Vehicle.MASS] = f_z / (v * m**2)
        j[
            Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE,
            Dynamic.Mission.FLIGHT_PATH_ANGLE,
        ] = g * np.sin(gamma) / v
        j[Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE, Dynamic.Mission.VELOCITY] = (
            f_z / m + g * np.cos(gamma)
        ) / v**2
