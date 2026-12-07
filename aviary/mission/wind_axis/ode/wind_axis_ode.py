import numpy as np
import openmdao.api as om

from aviary.mission.base_ode import BaseODE as _BaseODE
from aviary.mission.wind_axis.ode.kinematics import BodyToWindAxes
from aviary.mission.wind_axis.ode.wind_axis_eom import WindAxisEOM
from aviary.variable_info.variables import Dynamic
from aviary.subsystems.aeroprop.aeroprop_builder import AeroPropBuilder

class WindAxisODE(_BaseODE):
    """Provide an ODE for the wind-axis formulation."""

    def setup(self):
        nn = self.options['num_nodes']
        subsystem_options = self.options['subsystem_options']

        self.add_atmosphere()  # defaults to SpeedType.TAS

        ode_sub = self.add_subsystems_and_solver()

        # If forces from propulsion and Aero are described in the wind axis, 
        # we don't need to perform a coordinate system transformation.
        # If forces are provided as Lift / Drag / Thrust, we do need to rotate.
        wind_axis_forces_provided = False 
        
        for subsystem in subsystem_options:
            if isinstance(subsystem, AeroPropBuilder):
                wind_axis_forces_provided = True
                break

        if wind_axis_forces_provided is False:
            # we need to rotate the coordinate system into wind-axis
            ode_sub.add_subsystem(
                'kinematics',
                BodyToWindAxes(num_nodes=nn),
                promotes_inputs=[
                    Dynamic.Vehicle.DRAG,
                    Dynamic.Vehicle.LIFT,
                    Dynamic.Vehicle.ANGLE_OF_ATTACK,
                    Dynamic.Vehicle.Propulsion.THRUST_TOTAL,
                ],
                promotes_outputs=[Dynamic.Vehicle.F_X_WIND, Dynamic.Vehicle.F_Z_WIND],
            )

        # lift [lbf] / weight [lbm] is numerically correct here: both inputs are promoted
        # as their raw numeric values in these English units, with weight using the
        # aircraft mass magnitude in lbm, so the ratio directly gives load factor.
        ode_sub.add_subsystem(
            'vertical_load_factor',
            om.ExecComp(
                'vertical_load_factor = lift/weight',
                lift={
                    'val': np.zeros(nn),
                    'units': 'lbf',
                },
                weight={'val': np.ones(nn), 'units': 'lbm'},
                vertical_load_factor={'val': np.ones(nn), 'units': 'unitless'},
                has_diag_partials=True,
            ),
            promotes_inputs=[('lift', Dynamic.Vehicle.LIFT), ('weight', Dynamic.Vehicle.MASS)],
            promotes_outputs=['vertical_load_factor'],
        )

        ode_sub.add_subsystem(
            'wind_eom',
            WindAxisEOM(num_nodes=nn),
            promotes_inputs=[
                Dynamic.Vehicle.F_X_WIND,
                Dynamic.Vehicle.F_Z_WIND,
                Dynamic.Mission.FLIGHT_PATH_ANGLE,
                Dynamic.Vehicle.MASS,
                Dynamic.Mission.VELOCITY,
            ],
            promotes_outputs=[
                Dynamic.Mission.VELOCITY_RATE,
                Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE,
                Dynamic.Mission.DISTANCE_RATE,
                Dynamic.Mission.ALTITUDE_RATE,
            ],
        )

        self.set_input_defaults(Dynamic.Mission.ALTITUDE, val=np.ones(nn), units='ft')
        self.set_input_defaults(Dynamic.Mission.VELOCITY, val=np.ones(nn), units='ft/s')
        self.set_input_defaults(Dynamic.Vehicle.MASS, val=np.ones(nn), units='slug')
        self.set_input_defaults(Dynamic.Vehicle.ANGLE_OF_ATTACK, val=np.zeros(nn), units='rad')
