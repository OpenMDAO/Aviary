from abc import ABC
from collections import namedtuple

import numpy as np

import dymos as dm
import openmdao.api as om

from aviary.mission.energy_state.phases.balanced_field_phases import BalancedFieldPhaseBuilder
from aviary.models.aircraft.advanced_single_aisle.balanced_field_phase_info import phase_info
from aviary.utils.aviary_values import AviaryValues
from aviary.variable_info.variable_meta_data import _MetaData
from aviary.variable_info.variables import Aircraft, Dynamic, Mission
from aviary.variable_info.functions import setup_trajectory_params

from aviary.mission.phase_builder import PhaseBuilder


_require_new_initial_guesses_meta_data_class_attr_ = namedtuple(
    '_require_new_initial_guesses_meta_data_class_attr_', ()
)


# First phase: Brake release to engine failure
# Second Phase: Engine Failure to Decision Speed
# Third Phase: Decision Speed to Rejected Takeoff Stop
# Fourth Phase: Decision Speed to Rotation Speed
# Fifth Phase: Rotate to liftoff
# Sixth Phase: Liftoff to Climb Gradient
# Seventh Phase: Climb Gradient to Obstacle
#
class BalancedFieldTrajectoryBuilder(ABC):
    """
    Define the interface for a balanced field trajectory builder.

    Attributes
    ----------
    subsystems : (None)
        list of SubsystemBuilderBase objects that will be added to the phase ODE

    mission_info : dict (None)
        a mission_info nested dictionary containing default values for each phase

    subsystem_options : dict (None)
        dictionary of parameters to be passed to the subsystem builders

    default_name : str
        class attribute: derived type customization point; the default value
        for name

    Methods
    -------
    build_phase
    """

    __slots__ = (
        'name',
        'subsystems',
        'subsystem_options',
        'mission_info',
        'meta_data',
        '_traj',
        '_phases',
    )

    MappedPhase = namedtuple('MappedPhase', ('phase', 'phase_builder'))

    _initial_guesses_meta_data_ = _require_new_initial_guesses_meta_data_class_attr_()

    default_meta_data = _MetaData
    # endregion : derived type customization points

    def __init__(
        self,
        subsystems=None,
        mission_info=None,
        subsystem_options=None,
        meta_data=None,
    ):
        if subsystems is None:
            subsystems = []
        self.subsystems = subsystems

        if subsystem_options is None:
            subsystem_options = {}
        self.subsystem_options = subsystem_options

        if mission_info is None:
            mission_info = phase_info
        self.mission_info = mission_info

        if meta_data is None:
            meta_data = self.default_meta_data
        self.meta_data = meta_data

        self._traj = None
        self._phases = {}

    def build_trajectory(
        self, *, aviary_options: AviaryValues, model: om.Group = None,
    ) -> dm.Trajectory:
        """
        Return a new trajectory for detailed takeoff analysis.

        Call only after assigning phase builders for required phases.

        Parameters
        ----------
        aviary_options : AviaryValues
            collection of Aircraft/Mission specific options

        model : openmdao.api.Group (None)
            the model handling trajectory parameter setup; if `None`, trajectory
            parameter setup will not be handled

        Returns
        -------
        the new trajectory containing the balanced field phases

        Notes
        -----
        Do not modify this object or any of its referenced data between the call to
        `build_trajectory()` and the call to `apply_initial_guesses()`, or the behavior
        is undefined, no diagnostic required.
        """
        self._traj = traj = dm.Trajectory(parallel_phases=False)
        model.add_subsystem('traj', self._traj)

        # We're adding a balance comp, so use auto-ordering to put
        # systems in best order.
        self._traj.options['auto_order'] = True

        gross_mass_units = 'lbm'
        gross_mass = aviary_options.get_val(Aircraft.Design.GROSS_MASS, gross_mass_units)

        # Add all phases using the given mission info.
        for name, phase_info in self.mission_info.items():
            user_options = phase_info['user_options']
            initial_guesses = phase_info['initial_guesses']

            tobl_nl_solver = om.NewtonSolver(
                solve_subsystems=True, maxiter=50, iprint=2, atol=1.0e-10, rtol=1.0e-10
            )
            tobl_nl_solver.linesearch = om.BoundsEnforceLS()

            user_options['nonlinear_solver'] = tobl_nl_solver
            # Presently, a single Newton solver at the top seems to work best.
            #user_options['nonlinear_solver'] = om.NonlinearRunOnce()
            user_options['linear_solver'] = om.DirectSolver()
            initial_guesses['mass'] = (gross_mass, gross_mass_units)

            phase = BalancedFieldPhaseBuilder(
                name,
                subsystems=self.subsystems,
                subsystem_options=self.subsystem_options,
                user_options=user_options,
                initial_guesses=AviaryValues(initial_guesses),
            )
            self._add_phase(phase, aviary_options)

        # Add a trajectory-level balance to satisfy inter-phase relationships
        bal_comp = self._traj.add_subsystem('balance_comp', om.BalanceComp())

        # The first balance sets dVEF such that the elapsed time from engine failure to V1 is one second.
        bal_comp.add_balance('dVEF', lhs_name='t_react', rhs_val=1.0, eq_units='s', units='kn')
        self._traj.connect(
            'balance_comp.dVEF', 'takeoff_brake_release_to_engine_failure.parameters:dVEF'
        )
        self._traj.connect('takeoff_engine_failure_to_v1.t_duration', 'balance_comp.t_react')

        # The second balance sets dV1 such that the distance at the end of the abort roll and the distance at obstacle clearance are the same
        bal_comp.add_balance(
            'dV1',
            lhs_name='distance_abort',
            rhs_name='distance_obstacle',
            eq_units='ft',
            units='kn',
        )
        self._traj.connect(
            'balance_comp.dV1',
            [
                'takeoff_brake_release_to_engine_failure.parameters:dV1',
                'takeoff_engine_failure_to_v1.parameters:dV1',
            ],
        )
        self._traj.connect(
            'takeoff_climb_gradient_to_obstacle.final_states:distance',
            'balance_comp.distance_obstacle',
        )
        self._traj.connect(
            'takeoff_v1_to_roll_stop.final_states:distance', 'balance_comp.distance_abort'
        )

        # The third balance sets the trigger ratio of V/V_stall for rotation such that
        # the climb gradient is achieved with V/V_stall = 1.2 (V2)

        bal_comp.add_balance(
            'VR_trigger_ratio',
            lhs_name='v_over_v_stall_at_climb_gradient',
            rhs_val=1.2,
            eq_units='unitless',
            units='unitless',
        )

        self._traj.connect(
            'balance_comp.VR_trigger_ratio',
            [
                'takeoff_brake_release_to_engine_failure.parameters:VR_ratio',
                'takeoff_engine_failure_to_v1.parameters:VR_ratio',
                'takeoff_v1_to_vr.parameters:VR_ratio',
            ],
        )

        self._traj.connect(
            'takeoff_liftoff_to_climb_gradient.timeseries.v_over_v_stall',
            'balance_comp.v_over_v_stall_at_climb_gradient',
            src_indices=om.slicer[-1, ...],
        )

        # Add a newton solver to the balanced field trajectory.
        # This is the top-most solver.
        self._traj.nonlinear_solver = om.NewtonSolver(
            solve_subsystems=True, maxiter=100, iprint=2, atol=1.0e-10, rtol=1.0e-10,
        )
        self._traj.nonlinear_solver.linesearch = om.BoundsEnforceLS(print_bound_enforce=True)
        self._traj.linear_solver = om.DirectSolver()

        # Press to Takeoff Sequence
        self._traj.link_phases(
            [
                'takeoff_brake_release_to_engine_failure',
                'takeoff_engine_failure_to_v1',
                'takeoff_v1_to_vr',
                'takeoff_vr_to_liftoff',
                'takeoff_liftoff_to_climb_gradient',
                'takeoff_climb_gradient_to_obstacle',
            ],
            vars=['time', 'distance', 'velocity', 'mass'],
            connected=True,
        )

        self._traj.link_phases(
            ['takeoff_v1_to_vr', 'takeoff_vr_to_liftoff', 'takeoff_liftoff_to_climb_gradient'],
            vars=[Dynamic.Vehicle.ANGLE_OF_ATTACK],
            connected=True,
        )

        self._traj.link_phases(
            ['takeoff_liftoff_to_climb_gradient', 'takeoff_climb_gradient_to_obstacle'],
            vars=[Dynamic.Mission.ALTITUDE, Dynamic.Mission.FLIGHT_PATH_ANGLE],
            connected=True,
        )

        # Abort Sequence
        self._traj.link_phases(
            ['takeoff_engine_failure_to_v1', 'takeoff_v1_to_roll_stop'],
            vars=['time', 'distance', 'velocity', 'mass'],
            connected=True,
        )

        if model is not None:
            phase_names = list(self._phases.keys())

            # This is a level 3 method that uses the default subsystems.
            # We need to create parameters for just the inputs we have.
            # They mostly come from the low-speed aero subsystem.

            subsystem_options = {'method': 'low_speed'}

            # TODO: Why is get_parameters different for different subsystems?
            # Do without blindly indexing.
            aero_builder = self.subsystems[0]

            params = aero_builder.get_parameters(
                aviary_options,
                subsystem_options=subsystem_options,
            )

            # takeoff introduces this one.
            params[Mission.Takeoff.LIFT_COEFFICIENT_MAX] = {
                'shape': (1,),
                'static_target': True,
            }

            ext_params = {}
            for phase in self._phases.keys():
                ext_params[phase] = params

            setup_trajectory_params(
                model, self._traj, aviary_options, phase_names, external_parameters=ext_params
            )

        return self._traj

    def apply_initial_guesses(self, prob: om.Problem, traj_name):
        """Apply any stored initial guesses; return a list of guesses not applied."""
        not_applied = {}
        phase_builder: PhaseBuilder = None

        for phase, phase_builder in self._phases.values():
            tmp = phase_builder.apply_initial_guesses(prob, traj_name, phase)

            if tmp:
                not_applied[phase_builder.name] = tmp

        return not_applied

    def _add_phase(self, phase_builder: PhaseBuilder, aviary_options: AviaryValues):
        name = phase_builder.name
        phase = phase_builder.build_phase(aviary_options)

        # Presently, a single Newton solver at the top seems to work best.
        #phase.nonlinear_solver = om.NonlinearRunOnce()
        nl_solver = om.NewtonSolver(
            solve_subsystems=True, maxiter=10, iprint=2, atol=1.0e-6, rtol=1.0e-6
        )
        nl_solver.linesearch = om.BoundsEnforceLS()
        phase.nonlinear_solver = nl_solver

        self._traj.add_phase(name, phase)

        self._phases[name] = self.MappedPhase(phase, phase_builder)
