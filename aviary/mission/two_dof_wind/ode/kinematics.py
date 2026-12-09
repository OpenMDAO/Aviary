import numpy as np
import openmdao.api as om

from aviary.variable_info.variables import Dynamic


class BodyToWindAxes(om.ExplicitComponent):
    """Convert external loads from the Body Reference Frame to the Wind Reference Frame.

    Lift, drag, and thrust (resolved through angle of attack) are combined into the
    two generalized wind-axis forces consumed by `TwoDOFWindEOM`:

        F_X_WIND = -drag + thrust * cos(alpha)
        F_Z_WIND = -lift - thrust * sin(alpha)

    `x_w` points forward along the velocity vector, so `F_X_WIND` is positive forward
    (thrust along velocity is positive, drag is negative). `z_w` points down,
    perpendicular to velocity in the vertical plane, so `F_Z_WIND` is positive down
    and lift enters negatively. As a sanity check, at level trim (lift = weight),
    `F_Z_WIND = -weight`.
    """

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
            desc='Angle of attack',
        )

        # outputs are in the wind-fixed frame
        self.add_output(
            Dynamic.Vehicle.F_X_WIND,
            units='lbf',
            val=np.zeros(self.options['num_nodes']),
            desc='Force along the wind X axis (forward-positive); see class docstring.',
        )
        self.add_output(
            Dynamic.Vehicle.F_Z_WIND,
            units='lbf',
            val=np.zeros(self.options['num_nodes']),
            desc='Force along the wind Z axis (down-positive); see class docstring.',
        )
        self.declare_partials(
            Dynamic.Vehicle.F_X_WIND,
            [
                Dynamic.Vehicle.ANGLE_OF_ATTACK,
                Dynamic.Vehicle.Propulsion.THRUST_TOTAL,
            ],
            rows=arange,
            cols=arange,
        )

        self.declare_partials(
            Dynamic.Vehicle.F_X_WIND, Dynamic.Vehicle.DRAG, rows=arange, cols=arange, val=-1.0
        )

        self.declare_partials(
            Dynamic.Vehicle.F_Z_WIND,
            [
                Dynamic.Vehicle.ANGLE_OF_ATTACK,
                Dynamic.Vehicle.Propulsion.THRUST_TOTAL,
            ],
            rows=arange,
            cols=arange,
        )

        self.declare_partials(
            Dynamic.Vehicle.F_Z_WIND, Dynamic.Vehicle.LIFT, rows=arange, cols=arange, val=-1.0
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

        J[Dynamic.Vehicle.F_X_WIND, Dynamic.Vehicle.ANGLE_OF_ATTACK] = -thrust * np.sin(alpha)
        J[Dynamic.Vehicle.F_X_WIND, Dynamic.Vehicle.Propulsion.THRUST_TOTAL] = np.cos(alpha)

        J[Dynamic.Vehicle.F_Z_WIND, Dynamic.Vehicle.ANGLE_OF_ATTACK] = -thrust * np.cos(alpha)
        J[Dynamic.Vehicle.F_Z_WIND, Dynamic.Vehicle.Propulsion.THRUST_TOTAL] = -np.sin(alpha)
