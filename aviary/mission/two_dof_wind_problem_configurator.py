from copy import deepcopy

import numpy as np
import openmdao.api as om

from aviary.mission.energy_state.phases.build_landing import Landing
from aviary.mission.energy_state.phases.build_takeoff import Takeoff
from aviary.mission.problem_configurator import ProblemConfiguratorBase
from aviary.mission.utils import process_guess_var
from aviary.mission.two_dof_wind.phases.two_dof_wind_phase import TwoDOFWindPhase
from aviary.utils.utils import wrapped_convert_units
from aviary.variable_info.enums import LegacyCode
from aviary.variable_info.variables import Aircraft, Dynamic, Mission


class TwoDOFWindProblemConfigurator(ProblemConfiguratorBase):
    """
    A wind-axis (generalized forces) specific builder that customizes AviaryProblem()
    for use with wind-axis phases.
    """

    def initial_guesses(self, aviary_group):
        """
        Set any initial guesses for variables in the aviary problem.

        This is called at the end of AivaryProblem.load_inputs.

        Parameters
        ----------
        aviary_group : AviaryGroup
            Aviary model that owns this configurator.
        """
        aviary_inputs = aviary_group.aviary_inputs

        aviary_inputs.set_val(
            Mission.GROSS_MASS,
            val=aviary_group.initialization_guesses['actual_takeoff_mass'],
            units='lbm',
        )

        # Deal with missing defaults in phase info:
        aviary_group.pre_mission_info.setdefault('include_takeoff', False)

        aviary_group.post_mission_info.setdefault('include_landing', False)

        # Commonly referenced values
        aviary_group.cruise_alt = aviary_inputs.get_val(Aircraft.Design.CRUISE_ALTITUDE, units='ft')

    def get_default_phase_info(self, aviary_group):
        """
        Return a default phase_info for this type or problem.

        The default phase_info is used in the level 1 and 2 interfaces when no
        phase_info is specified.

        This is called during load_inputs.

        Parameters
        ----------
        aviary_group : AviaryGroup
            Aviary model that owns this configurator.

        Returns
        -------
        AviaryValues
            General default phase_info.
        """
        from aviary.models.missions.two_dof_wind_default import phase_info

        return phase_info

    def get_code_origin(self):
        """
        Return the legacy of this problem configurator.

        Returns
        -------
        LegacyCode
            Code origin enum.
        """
        return LegacyCode.FLOPS

    def add_takeoff_systems(self, aviary_group):
        """
        Adds takeoff systems to the model in aviary_group.

        Parameters
        ----------
        aviary_group : AviaryGroup
            Aviary model that owns this configurator.
        """
        takeoff_options = Takeoff(
            airport_altitude=0.0,  # ft
        )

        # Build and add takeoff subsystem
        takeoff = takeoff_options.build_phase(False)
        aviary_group.add_subsystem(
            'takeoff',
            takeoff,
            promotes_inputs=['aircraft:*', 'mission:*'],
            promotes_outputs=['mission:*'],
        )

    def get_phase_builder(self, aviary_group, phase_name, phase_options):
        """
        Return a phase_builder for the requested phase.

        This is called from _get_phase in AviaryProblem.add_phases

        Parameters
        ----------
        aviary_group : AviaryGroup
            Aviary model that owns this configurator.
        phase_name : str
            Name of the requested phase.
        phase_options : dict
            Phase options for the requested phase.

        Returns
        -------
        PhaseBuilder
            Phase builder for requested phase.
        """
        return TwoDOFWindPhase

    def set_phase_options(self, aviary_group, phase_name, phase_idx, phase, user_options, comm):
        """
        Set any necessary problem-related options on the phase.

        This is called from _get_phase in AviaryProblem.add_phases

        Parameters
        ----------
        aviary_group : AviaryGroup
            Aviary model that owns this configurator.
        phase_name : str
            Name of the requested phase.
        phase_idx : int
            Phase position in aviary_group.phases. Can be used to identify first phase.
        phase : Phase
            Instantiated phase object.
        user_options : dict
            Subdictionary "user_options" from the phase_info.
        comm : MPI.Comm or <FakeComm>
            MPI Communicator from OpenMDAO problem.
        """
        time_units = 's'
        initial = wrapped_convert_units(user_options['time_initial'], time_units)
        duration = wrapped_convert_units(user_options['time_duration'], time_units)
        initial_bounds = wrapped_convert_units(user_options['time_initial_bounds'], time_units)
        duration_bounds = wrapped_convert_units(user_options['time_duration_bounds'], time_units)
        initial_ref = wrapped_convert_units(user_options['time_initial_ref'], time_units)
        duration_ref = wrapped_convert_units(user_options['time_duration_ref'], time_units)

        fix_initial = initial is not None
        fix_duration = duration is not None

        # All follow-on phases.
        input_initial = phase_idx > 0

        # Figure out reasonable refs if they aren't given.
        if initial_ref == 1.0:
            if initial_bounds[1]:
                initial_ref = initial_bounds[1]
            else:
                initial_ref = 600.0

        if duration_ref == 1.0:
            # We have been using the average of the bounds if they exist.
            lower, upper = duration_bounds
            if lower is not None or upper is not None:
                if lower is None:
                    lower = 0.0
                if upper is None:
                    upper = 0.0
                duration_ref = 0.5 * (lower + upper)

        if (fix_initial or input_initial) and comm.size == 1:
            # Redundant on a fixed input (unless MPI); raises a warning if specified.
            extra_options = {}
        else:
            extra_options = {
                'initial_ref': initial_ref,
                'initial_bounds': initial_bounds,
            }

        if not fix_duration:
            extra_options['duration_bounds'] = duration_bounds
            extra_options['duration_ref'] = duration_ref

        phase.set_time_options(
            fix_initial=fix_initial,
            fix_duration=fix_duration,
            units=time_units,
            **extra_options,
        )

    def configure_trajectory(self, aviary_group, phases):
        """
        Link or configure phase connections to other upstream or downstream components.

        This is called from AviaryProblem.link_phases

        Parameters
        ----------
        aviary_group : AviaryGroup
            Aviary model that owns this configurator.
        phases : list[Phase]
            List of all phases in the trajectory.
        """
        # Boundary conditions for the first phase.
        phase = aviary_group.traj._phases[phases[0]]

        # Currently expects Distance to be an input.
        phase.set_state_options(Dynamic.Mission.DISTANCE, input_initial=True, fix_initial=False)

        if aviary_group.pre_mission_info['include_takeoff']:
            # Allow these to connect to outputs in the pre-mission takeoff system.
            phase.set_state_options(Dynamic.Mission.ALTITUDE, input_initial=True, fix_initial=False)
            phase.set_state_options(Dynamic.Mission.VELOCITY, input_initial=True, fix_initial=False)
            phase.set_state_options(Dynamic.Vehicle.MASS, input_initial=True, fix_initial=False)

    def check_trajectory(self, aviary_group):
        """
        Checks the phase_info user options for any inconsistency.

        Parameters
        ----------
        aviary_group : AviaryGroup
            Aviary model that owns this configurator.
        """

    def add_post_mission_systems(self, aviary_group):
        """
        Add any post mission systems.

        These may include any post-mission take off and landing systems.

        This is called from AviaryProblem.add_post_mission_systems

        Parameters
        ----------
        aviary_group : AviaryGroup
            Aviary model that owns this configurator.
        """
        if aviary_group.pre_mission_info['include_takeoff']:
            self._add_post_mission_takeoff_systems(aviary_group)
        else:
            # Since there is no takeoff subsystem, we need Mission.Takeoff.FINAL_MASS to
            # source the mass at the beginning of the first flight phase. It is more robust
            # to use a constraint rather than connecting it directly.
            first_flight_phase_name = list(aviary_group.mission_info.keys())[0]
            first_flight_phase = aviary_group.traj._phases[first_flight_phase_name]
            first_flight_phase.set_state_options(
                Dynamic.Vehicle.MASS, fix_initial=False, input_initial=False
            )

            # Calculate how much fuel is burned in taxi and takeoff
            aviary_group.add_subsystem(
                'takeoff_mass_comp',
                om.ExecComp(
                    'takeoff_mass = gross_mass - taxi_out_fuel_burn - takeoff_fuel_burn',
                    takeoff_mass={'units': 'lbm'},
                    gross_mass={'units': 'lbm'},
                    taxi_out_fuel_burn={'units': 'lbm'},
                    takeoff_fuel_burn={'units': 'lbm'},
                ),
                promotes_inputs=[
                    ('gross_mass', Mission.GROSS_MASS),
                    ('taxi_out_fuel_burn', Mission.Taxi.FUEL_MASS_TAXI_OUT),
                    ('takeoff_fuel_burn', Mission.Takeoff.FUEL_MASS),
                ],
                promotes_outputs=[('takeoff_mass', Mission.Takeoff.FINAL_MASS)],
            )

            # connect summary mass to the initial guess of mass in the first phase
            eq = aviary_group.add_subsystem(
                f'link_{first_flight_phase_name}_mass',
                om.EQConstraintComp(),
                promotes_inputs=[('rhs:mass', Mission.Takeoff.FINAL_MASS)],
            )

            eq.add_eq_output(
                'mass', eq_units='lbm', normalize=False, ref=100000.0, add_constraint=True
            )

            aviary_group.connect(
                f'traj.{first_flight_phase_name}.states:mass',
                f'link_{first_flight_phase_name}_mass.lhs:mass',
                src_indices=[0],
                flat_src_indices=True,
            )

        if aviary_group.post_mission_info['include_landing']:
            self._add_landing_systems(aviary_group)

    def add_objective(self, aviary_group):
        """
        Add any additional components related to objectives.

        Parameters
        ----------
        aviary_group : AviaryGroup
            Aviary model that owns this configurator.
        """

    def _add_post_mission_takeoff_systems(self, aviary_group):
        """
        Adds residual and constraint components for the mach and alpha connections from takeoff
        to the first flight phase.
        """
        first_flight_phase_name = list(aviary_group.mission_info.keys())[0]
        phase_options = aviary_group.mission_info[first_flight_phase_name]['user_options']

        aviary_group.connect(
            Mission.Takeoff.FINAL_MASS, f'traj.{first_flight_phase_name}.initial_states:mass'
        )
        aviary_group.connect(
            Mission.Takeoff.GROUND_DISTANCE,
            f'traj.{first_flight_phase_name}.initial_states:distance',
        )
        aviary_group.connect(
            Mission.Takeoff.FINAL_ALTITUDE,
            f'traj.{first_flight_phase_name}.initial_states:altitude',
        )
        aviary_group.connect(
            Mission.Takeoff.FINAL_VELOCITY,
            f'traj.{first_flight_phase_name}.initial_states:velocity',
        )

    def _add_landing_systems(self, aviary_group):
        landing_options = Landing()

        landing = landing_options.build_phase(use_detailed=False)

        aviary_group.add_subsystem(
            'landing',
            landing,
            promotes_inputs=['aircraft:*', 'mission:*'],
            promotes_outputs=['mission:*'],
        )

        last_regular_phase = aviary_group.main_phases[-1]
        aviary_group.connect(
            f'traj.{last_regular_phase}.states:altitude',
            Mission.Landing.INITIAL_ALTITUDE,
            src_indices=[-1],
        )

    def set_phase_initial_guesses(
        self, aviary_group, phase_name, phase_idx, phase, guesses, target_prob, parent_prefix
    ):
        """
        Adds the initial guesses for each variable of a given phase to the problem.

        Parameters
        ----------
        aviary_group : AviaryGroup
            Aviary model that owns this configurator.
        phase_name : str
            The name of the phase for which the guesses are being added.
        phase_idx : int
            Phase position in aviary_group.phases. Can be used to identify first phase.
        phase : Phase
            The phase object for which the guesses are being added.
        guesses : dict
            A dictionary containing the initial guesses for the phase.
        target_prob : Problem
            Problem instance to apply the guesses.
        parent_prefix : str
            Location of this trajectory in the hierarchy.
        """
        options = aviary_group.mission_info[phase_name]['user_options']

        # Let's preserve the original user-specified initial conditions.
        guess_dict = deepcopy(guesses)

        if 'mass' not in guess_dict:
            mass_guess = aviary_group.aviary_inputs.get_val(Aircraft.Design.GROSS_MASS, units='lbm')

            guess_dict['mass'] = (mass_guess, 'lbm')

        if 'altitude' not in guess_dict:
            altitude_initial = wrapped_convert_units(options['altitude_initial'], 'ft')
            altitude_final = wrapped_convert_units(options['altitude_final'], 'ft')

            if altitude_initial is None:
                altitude_initial = wrapped_convert_units(options['altitude_bounds'], 'ft')[0]

            if altitude_initial is None and altitude_final is None:
                altitude_initial = 0.0
                altitude_final = 0.0
            elif altitude_initial is None:
                altitude_initial = altitude_final
            elif altitude_final is None:
                altitude_final = altitude_initial

            guess_dict['altitude'] = ([altitude_initial, altitude_final], 'ft')

        if 'velocity' not in guess_dict:
            velocity_initial = wrapped_convert_units(options['velocity_initial'], 'kn')
            velocity_final = wrapped_convert_units(options['velocity_final'], 'kn')

            if velocity_initial is None:
                velocity_initial = wrapped_convert_units(options['velocity_bounds'], 'kn')[0]

            if velocity_initial is None and velocity_final is None:
                velocity_initial = 250.0
                velocity_final = 250.0
            elif velocity_initial is None:
                velocity_initial = velocity_final
            elif velocity_final is None:
                velocity_final = velocity_initial

            guess_dict['velocity'] = ([velocity_initial, velocity_final], 'kn')

        if 'flight_path_angle' not in guess_dict:
            fpa_initial = wrapped_convert_units(options['flight_path_angle_initial'], 'rad')
            fpa_final = wrapped_convert_units(options['flight_path_angle_final'], 'rad')

            if fpa_initial is None:
                fpa_initial = wrapped_convert_units(options['flight_path_angle_bounds'], 'rad')[0]

            if fpa_initial is None and fpa_final is None:
                fpa_initial = 0.0
                fpa_final = 0.0
            elif fpa_initial is None:
                fpa_initial = fpa_final
            elif fpa_final is None:
                fpa_final = fpa_initial

            guess_dict['flight_path_angle'] = ([fpa_initial, fpa_final], 'rad')

        if 'time' not in guess_dict:
            # if time not in initial guesses, use the midpoints of any declared bounds.
            initial = wrapped_convert_units(options['time_initial'], 's')
            if initial is None:
                initial_bounds = wrapped_convert_units(options['time_initial_bounds'], 's')
                initial = np.mean(initial_bounds)
            duration = wrapped_convert_units(options['time_duration'], 's')
            if duration is None:
                duration_bounds = wrapped_convert_units(options['time_duration_bounds'], 's')
                duration = np.mean(duration_bounds)

            guess_dict['time'] = ([initial, duration], 's')

        for guess_key, guess_data in guess_dict.items():
            val, units = guess_data

            if guess_key == phase.time_options['name']:
                phase.set_time_val(initial=val[0], duration=val[1], units=units)

            elif guess_key in phase.control_options:
                phase.set_control_val(guess_key, val, units=units)

            elif guess_key in phase.state_options:
                phase.set_state_val(guess_key, val, units=units)

            elif ':' in guess_key:
                # These may come from external subsystems.
                target_prob.set_val(
                    parent_prefix + f'traj.{phase_name}.{guess_key}',
                    process_guess_var(val, guess_key, phase),
                    units=units,
                )
            else:
                # raise error if the guess key is not recognized
                raise ValueError(
                    f'Initial guess key {guess_key} in {phase_name} is not recognized.'
                )
