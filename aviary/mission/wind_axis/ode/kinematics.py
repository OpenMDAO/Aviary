import numpy as np
import openmdao.api as om

from aviary.variable_info.variables import Dynamic


class BodyToWindAxes(om.ExplicitComponent):
    """Convert external loads from the Body Reference Frame to the Wind Reference Frame."""

    def initialize(self):
        self.options.declare('num_nodes', types=int)

    def setup(self):
        nn = self.options['num_nodes']
        arange = np.arange(nn)
        # Inputs are in the body-fixed frame
        self.add_input(
            Dynamic.Vehicle.DRAG,
            val=np.zeros(nn),
            units='lbf',
            desc='Aerodynamic drag force',
        )
        self.add_input(
            Dynamic.Vehicle.LIFT,
            val=np.zeros(nn),
            units='lbf',
            desc='Aerodynamic lift force',
        )
        self.add_input(
            Dynamic.Vehicle.Propulsion.THRUST_TOTAL,
            val=np.zeros(nn),
            units='lbf',
            desc='Net propulsive thrust force',
        )
        self.add_input(
            Dynamic.Vehicle.ANGLE_OF_ATTACK,
            val=np.zeros(nn),
            units='rad',
            desc='Flight path angle',
        )

        # outputs are in the wind-fixed frame
        self.add_output(
            Dynamic.Vehicle.F_X_WIND,
            units='lbf',
            val=np.zeros(self.options['num_nodes']),
        )
        self.add_output(
            Dynamic.Vehicle.F_Z_WIND,
            units='lbf',
            val=np.zeros(self.options['num_nodes']),
        )
        self.declare_partials(
            Dynamic.Vehicle.F_X_WIND,
            [
                Dynamic.Vehicle.DRAG,
                Dynamic.Vehicle.LIFT,
                Dynamic.Vehicle.ANGLE_OF_ATTACK,
                Dynamic.Vehicle.Propulsion.THRUST_TOTAL,
            ],
            rows=arange,
            cols=arange,
        )
        self.declare_partials(
            Dynamic.Vehicle.F_Z_WIND,
            [
                Dynamic.Vehicle.DRAG,
                Dynamic.Vehicle.LIFT,
                Dynamic.Vehicle.ANGLE_OF_ATTACK,
                Dynamic.Vehicle.Propulsion.THRUST_TOTAL,
            ],
            rows=arange,
            cols=arange,
        )

    def compute(self, inputs, outputs):
        drag = inputs[Dynamic.Vehicle.DRAG]
        lift = inputs[Dynamic.Vehicle.LIFT]
        alpha = inputs[Dynamic.Vehicle.ANGLE_OF_ATTACK]
        thrust = inputs[Dynamic.Vehicle.Propulsion.THRUST_TOTAL]

        outputs[Dynamic.Vehicle.F_X_WIND] = -drag + thrust * np.cos(alpha)
        outputs[Dynamic.Vehicle.F_Z_WIND] = -lift - thrust * np.sin(alpha)

    def compute_partials(self, inputs, J):
        alpha = inputs[Dynamic.Vehicle.ANGLE_OF_ATTACK]
        thrust = inputs[Dynamic.Vehicle.Propulsion.THRUST_TOTAL]

        J[Dynamic.Vehicle.F_X_WIND, Dynamic.Vehicle.DRAG] = -1
        J[Dynamic.Vehicle.F_X_WIND, Dynamic.Vehicle.LIFT] = 0
        J[Dynamic.Vehicle.F_X_WIND, Dynamic.Vehicle.ANGLE_OF_ATTACK] = -thrust * np.sin(alpha)
        J[Dynamic.Vehicle.F_X_WIND, Dynamic.Vehicle.Propulsion.THRUST_TOTAL] = np.cos(alpha)

        J[Dynamic.Vehicle.F_Z_WIND, Dynamic.Vehicle.DRAG] = 0
        J[Dynamic.Vehicle.F_Z_WIND, Dynamic.Vehicle.LIFT] = -1
        J[Dynamic.Vehicle.F_Z_WIND, Dynamic.Vehicle.ANGLE_OF_ATTACK] = -thrust * np.cos(alpha)
        J[Dynamic.Vehicle.F_Z_WIND, Dynamic.Vehicle.Propulsion.THRUST_TOTAL] = -np.sin(alpha)
