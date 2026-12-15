"""
Group containing a submodel component with detailed landing.
"""

import warnings

import dymos as dm
import openmdao.api as om

import aviary.api as av
from aviary.mission.balanced_field_traj_builder import BalancedFieldTrajectoryBuilder
from aviary.subsystems.aerodynamics.aerodynamics_builder import CoreAerodynamicsBuilder
from aviary.subsystems.propulsion.propulsion_builder import CorePropulsionBuilder
from aviary.subsystems.propulsion.utils import build_engine_deck
from aviary.utils.functions import set_aviary_initial_values
from aviary.variable_info.enums import LegacyCode
from aviary.variable_info.functions import setup_model_options
from aviary.variable_info.variables import Aircraft, Mission


def create_balance_field_subprob(aviary_inputs, subsystems=None, mission_info=None):
    subprob = create_prob(
        aviary_inputs,
        subsystems=subsystems,
        mission_info=mission_info,
    )

    comp = AviarySubmodelComp(
        problem=subprob,
        inputs=[
            Aircraft.Wing.AREA,
            Aircraft.Wing.ASPECT_RATIO,
            Aircraft.Wing.HEIGHT,
            Aircraft.Wing.SPAN,
            Mission.Takeoff.DRAG_COEFFICIENT_MIN,
            Mission.Takeoff.LIFT_COEFFICIENT_MAX,
            (
                'traj.takeoff_brake_release_to_engine_failure.initial_states:mass',
                Mission.GROSS_MASS,
            ),
        ],
        outputs=[
            ('traj.takeoff_climb_gradient_to_obstacle.final_states:distance', 'distance_obstacle'),
        ],
    )

    return comp


def create_prob(aviary_inputs, subsystems=None, mission_info=None):
    """
    Return a problem containing a balanced field trajectory.
    """
    if subsystems is None:
        subsystems = []

    dto_build = BalancedFieldTrajectoryBuilder(
        subsystems=subsystems,
        mission_info=mission_info,
    )

    subprob = om.Problem()

    # Instantiate the trajectory and add the phases
    traj = dto_build.build_trajectory(aviary_options=aviary_inputs, model=subprob.model)

    setup_model_options(subprob, aviary_inputs)

    # This is kind of janky, but we need these after the subproblem sets it up.
    subprob.aviary_inputs = aviary_inputs
    subprob.dto_build = dto_build

    return subprob


class AviarySubmodelComp(om.SubmodelComp):
    """
    We need to subclass so that we can set the initial conditions, and so that we can run the
    subproblem using dymos to get plots.
    """

    def setup(self):
        # suppress warnings:
        # "input variable '...' promoted using '*' was already promoted using 'aircraft:*'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', om.PromotionWarning)
            super().setup()

        sub = self._subprob
        set_aviary_initial_values(sub, sub.aviary_inputs)
        sub.dto_build.apply_initial_guesses(sub, 'traj')

        sub.final_setup()

    def compute(self, inputs, outputs):
        """
        Perform the subproblem system computation at run time.

        Parameters
        ----------
        inputs : Vector
            Unscaled, dimensional input variables read via inputs[key].
        outputs : Vector
            Unscaled, dimensional output variables read via outputs[key].
        """
        p = self._subprob

        p.model._outputs.set_val(inputs.asarray()[self._ins_idxs()], idxs=self._ins2sub_outs_idxs())

        # This differs from the om SubmodelComp.
        self.result = dm.run_problem(
            p,
            run_driver=True,
            simulate=False,
            make_plots=True,
        )

        self._outputs.set_val(0.0)
        self._outputs.set_val(p.model._outputs.asarray()[self._sub_outs_idxs()],
                              idxs=self._outs_idxs())

        if self.comm.size > 1:
            self._outputs.set_val(self.comm.allreduce(self._outputs.asarray(), op=MPI.SUM))
