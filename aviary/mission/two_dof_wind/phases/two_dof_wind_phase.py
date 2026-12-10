import dymos as dm
import numpy as np

from aviary.mission.initial_guess_builders import (
    InitialGuessControl,
    InitialGuessIntegrationVariable,
    InitialGuessState,
)
from aviary.mission.phase_builder import PhaseBuilder, register
from aviary.mission.two_dof_wind.ode.two_dof_wind_ode import TwoDOFWindODE
from aviary.utils.aviary_options_dict import AviaryOptionsDictionary
from aviary.utils.aviary_values import AviaryValues
from aviary.variable_info.variables import Dynamic


class TwoDOFWindPhaseOptions(AviaryOptionsDictionary):
    """Define options for states, controls, and others.

    Default bounds for states and controls represent wide bands around
    what is physically attainable. The user may specify tighter bounds
    or use nonlinear path or boundary constraints on the states/controls
    to define the mission profile, rather than relying on state or
    control bounds.
    """

    def declare_options(self):
        self.declare(
            name='num_segments',
            types=int,
            default=5,
            desc='The number of segments in transcription creation in Dymos. '
            'The default value is 5.',
        )

        self.declare(
            name='order',
            types=int,
            default=3,
            desc='The order of polynomials for interpolation in the transcription '
            'created in Dymos.',
        )

        defaults = {
            'mass_ref': 100_000.0,
            'mass_defect_ref': 1.0e2,
            'mass_bounds': (0.0, 999_000.0),
        }
        self.add_state_options('mass', units='lbm', defaults=defaults)

        defaults = {
            'distance_ref': 3000.0,
            'distance_bounds': (0.0, 5e10),
        }
        self.add_state_options('distance', units='ft', defaults=defaults)

        defaults = {
            'velocity_ref': 1.0e2,
            'velocity_bounds': (0.0, 5e3),
        }
        self.add_state_options('velocity', units='kn', defaults=defaults)

        defaults = {
            'altitude_ref': 100.0,
            'altitude_bounds': (0.0, 2e5),
            'altitude_constraint_ref': 100.0,
        }
        self.add_state_options('altitude', units='ft', defaults=defaults)

        defaults = {
            'flight_path_angle_ref': np.deg2rad(1),
            'flight_path_angle_bounds': (-np.pi / 2, np.pi / 2),
        }
        self.add_state_options('flight_path_angle', units='rad', defaults=defaults)

        defaults = {
            'angle_of_attack_ref': 15,
            'angle_of_attack_bounds': (-90, 90),
            'angle_of_attack_optimize': True,
        }
        self.add_control_options('angle_of_attack', units='deg', defaults=defaults)

        defaults = {
            'throttle_ref': 1,
            'throttle_bounds': (0, 1),
            'throttle_optimize': True,
        }
        self.add_control_options('throttle', units='unitless', defaults=defaults)

        self.add_time_options(units='s')

        self.declare(
            name='constraints',
            types=dict,
            default={},
            desc="Add in custom constraints i.e. 'flight_path_angle': {'equals': -3., "
            "'loc': 'initial', 'units': 'deg', 'type': 'boundary',}. For more details see "
            '_add_user_defined_constraints().',
        )

        self.declare(
            name='no_descent',
            types=bool,
            default=False,
            desc='Set to True to prevent the aircraft from descending during the phase. This '
            'can be used to prevent unexpected descent during a climb phase.',
        )

        self.declare(
            name='no_climb',
            types=bool,
            default=False,
            desc='Set to True to prevent the aircraft from climbing during the phase. This '
            'can be used to prevent unexpected climb during a descent phase.',
        )

        self.declare(
            'reserve',
            types=bool,
            default=False,
            desc='Designate this phase as a reserve phase and contributes its fuel burn '
            'towards the reserve mission fuel requirements. Reserve phases should be '
            'be placed after all non-reserve phases in the phase_info.',
        )

        self.declare(
            name='target_distance',
            default=None,
            units='ft',
            desc='The total distance traveled by the aircraft from takeoff to landing '
            'for the primary mission, not including reserve missions. This value must '
            'be positive.',
        )

        self.declare(
            name='required_available_climb_rate',
            default=None,
            units='ft/min',
            desc='Adds a constraint requiring Dynamic.Mission.ALTITUDE_RATE_MAX to be no '
            'smaller than required_available_climb_rate. This helps to ensure that the '
            'propulsion system is large enough to handle emergency maneuvers at all points '
            'throughout the flight envelope. Default value is None for no constraint.',
        )


@register
class TwoDOFWindPhase(PhaseBuilder):
    """Provide a single, collapsed phase builder for the two-degrees-of-freedom, wind-axis formulation.

    This builder serves the role of what would otherwise be separate climb, cruise,
    and descent phase builders. Which behavior is active (allowing climb, descent,
    both, or neither) is controlled entirely through the ``no_climb``/``no_descent``
    user options rather than through distinct phase classes.
    """

    default_name = 'two_dof_wind_phase'
    default_ode_class = TwoDOFWindODE
    default_options_class = TwoDOFWindPhaseOptions

    _initial_guesses_meta_data_ = {}

    def build_phase(self, aviary_options: AviaryValues = None) -> dm.Phase:
        """Return a phase object with states and outputs for the phase interface."""
        phase = self.phase = super().build_phase(aviary_options)

        user_options = self.user_options
        constraints = user_options['constraints']

        # States
        self.add_state(
            name=Dynamic.Mission.ALTITUDE,
            target=Dynamic.Mission.ALTITUDE,
            rate_source=Dynamic.Mission.ALTITUDE_RATE,
        )
        self.add_state(
            name=Dynamic.Vehicle.MASS,
            target=Dynamic.Vehicle.MASS,
            rate_source=Dynamic.Vehicle.Propulsion.FUEL_MASS_FLOW_RATE_NEGATIVE_TOTAL,
        )
        self.add_state(
            name=Dynamic.Mission.DISTANCE,
            target=Dynamic.Mission.DISTANCE,
            rate_source=Dynamic.Mission.DISTANCE_RATE,
        )
        self.add_state(
            name=Dynamic.Mission.FLIGHT_PATH_ANGLE,
            target=Dynamic.Mission.FLIGHT_PATH_ANGLE,
            rate_source=Dynamic.Mission.FLIGHT_PATH_ANGLE_RATE,
        )
        self.add_state(
            name=Dynamic.Mission.VELOCITY,
            target=Dynamic.Mission.VELOCITY,
            rate_source=Dynamic.Mission.VELOCITY_RATE,
        )

        phase = self.add_subsystem_variables_to_phase(phase, aviary_options)

        self._add_user_defined_constraints(phase, constraints)

        # Add controls
        self.add_control('angle_of_attack', Dynamic.Vehicle.ANGLE_OF_ATTACK)
        self.add_control('throttle', Dynamic.Vehicle.Propulsion.THROTTLE)

        # Constraints
        no_descent = user_options['no_descent']
        if no_descent:
            phase.add_path_constraint(
                Dynamic.Mission.ALTITUDE_RATE, lower=0.0, units='ft/s', ref=300.0
            )

        no_climb = user_options['no_climb']
        if no_climb:
            phase.add_path_constraint(
                Dynamic.Mission.ALTITUDE_RATE, upper=0.0, units='ft/s', ref=300.0
            )

        # Additional Timeseries Outputs
        phase.add_timeseries_output(
            Dynamic.Atmosphere.MACH,
            output_name=Dynamic.Atmosphere.MACH,
            units='unitless',
        )
        phase.add_timeseries_output(
            Dynamic.Vehicle.ANGLE_OF_ATTACK,
            output_name=Dynamic.Vehicle.ANGLE_OF_ATTACK,
            units='deg',
        )
        phase.add_timeseries_output(
            Dynamic.Vehicle.Propulsion.FUEL_MASS_FLOW_RATE_NEGATIVE_TOTAL,
            output_name=Dynamic.Vehicle.Propulsion.FUEL_MASS_FLOW_RATE_NEGATIVE_TOTAL,
            units='lbm/h',
        )
        phase.add_timeseries_output(
            Dynamic.Mission.FLIGHT_PATH_ANGLE,
            output_name=Dynamic.Mission.FLIGHT_PATH_ANGLE,
            units='deg',
        )
        phase.add_timeseries_output(
            Dynamic.Mission.VELOCITY,
            output_name=Dynamic.Mission.VELOCITY,
            units='kn',
        )
        phase.add_timeseries_output(
            Dynamic.Atmosphere.DYNAMIC_PRESSURE,
            output_name=Dynamic.Atmosphere.DYNAMIC_PRESSURE,
            units='lbf/ft**2',
        )

        required_available_climb_rate = user_options.get_val(
            'required_available_climb_rate', units='ft/min'
        )
        if required_available_climb_rate is not None:
            # TODO: this should be altitude rate max
            phase.add_boundary_constraint(
                Dynamic.Mission.ALTITUDE_RATE,
                loc='final',
                lower=required_available_climb_rate,
                units='ft/min',
                ref=1,
            )

        return phase

    def _extra_ode_init_kwargs(self):
        """Return extra kwargs required for initializing the ODE."""
        return {
            'meta_data': self.meta_data,
            'user_options': self.user_options_dict,
        }

    def get_linked_variables(self, aviary_inputs=None, user_options=None, subsystem_options=None):
        return [
            Dynamic.Mission.ALTITUDE,
            Dynamic.Mission.DISTANCE,
            Dynamic.Vehicle.MASS,
            Dynamic.Mission.VELOCITY,
            Dynamic.Mission.FLIGHT_PATH_ANGLE,
            Dynamic.Mission.TIME,
        ]


# Adding initial guess metadata
TwoDOFWindPhase._add_initial_guess_meta_data(
    InitialGuessIntegrationVariable(), desc='initial guess for time options'
)
TwoDOFWindPhase._add_initial_guess_meta_data(
    InitialGuessState('altitude'), desc='initial guess for altitude state'
)
TwoDOFWindPhase._add_initial_guess_meta_data(
    InitialGuessState('mass'), desc='initial guess for mass state'
)
TwoDOFWindPhase._add_initial_guess_meta_data(
    InitialGuessState('distance'), desc='initial guess for distance state'
)
TwoDOFWindPhase._add_initial_guess_meta_data(
    InitialGuessState('velocity'), desc='initial guess for velocity state'
)
TwoDOFWindPhase._add_initial_guess_meta_data(
    InitialGuessState('flight_path_angle'), desc='initial guess for flight path angle state'
)
TwoDOFWindPhase._add_initial_guess_meta_data(
    InitialGuessControl('angle_of_attack'), desc='initial guess for angle of attack control'
)
TwoDOFWindPhase._add_initial_guess_meta_data(
    InitialGuessControl('throttle'), desc='initial guess for throttle control'
)
