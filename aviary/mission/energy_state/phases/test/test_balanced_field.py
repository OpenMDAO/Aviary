import unittest
import warnings

import dymos as dm
import openmdao.api as om
from openmdao.utils.assert_utils import assert_near_equal
from openmdao.utils.testing_utils import use_tempdirs

from aviary.api import Aircraft, Mission
from aviary.mission.balanced_field_traj_builder import BalancedFieldTrajectoryBuilder
from aviary.subsystems.aerodynamics.aerodynamics_builder import CoreAerodynamicsBuilder
from aviary.subsystems.premission import CorePreMission
from aviary.subsystems.propulsion.propulsion_builder import CorePropulsionBuilder
from aviary.subsystems.propulsion.utils import build_engine_deck
from aviary.utils.functions import set_aviary_initial_values, set_aviary_input_defaults
from aviary.utils.preprocessors import preprocess_options
from aviary.utils.test_utils.default_subsystems import get_default_subsystems
from aviary.validation_cases.validation_data.test_data.advanced_single_aisle_data import inputs
from aviary.variable_info.enums import LegacyCode
from aviary.variable_info.functions import setup_model_options


@use_tempdirs
class TestBalancedFieldPhases(unittest.TestCase):
    """Test the balanced field phase builder."""

    def test_balanced_field_trajectory_builder(self):
        aviary_options = inputs.deepcopy()

        # This builder can be used for both takeoff and landing phases
        aero_builder = CoreAerodynamicsBuilder(code_origin=LegacyCode.FLOPS)

        # when using spoilers, add a few more options
        takeoff_spoiler_subsystem_options = {
            'low_speed_aero': {
                'use_spoilers': True,
                'spoiler_drag_coefficient': inputs.get_val(
                    Mission.Takeoff.SPOILER_DRAG_COEFFICIENT
                ),
                'spoiler_lift_coefficient': inputs.get_val(
                    Mission.Takeoff.SPOILER_LIFT_COEFFICIENT
                ),
            }
        }

        # We also need propulsion analysis for takeoff and landing. No additional configuration
        # is needed for this builder
        engines = [build_engine_deck(aviary_options)]
        preprocess_options(aviary_options, engine_models=engines)
        prop_builder = CorePropulsionBuilder(engine_models=engines)

        takeoff_trajectory_builder = BalancedFieldTrajectoryBuilder(
            subsystems=[aero_builder, prop_builder],
        )

        test_problem = om.Problem()

        # default subsystems
        default_premission_subsystems = get_default_subsystems('FLOPS', engines)

        # Upstream pre-mission analysis for aero
        test_problem.model.add_subsystem(
            'core_subsystems',
            CorePreMission(
                aviary_options=aviary_options,
                subsystems=default_premission_subsystems.values(),
                subsystem_options={},
                process_overrides=False,
            ),
            promotes_inputs=['*'],
            promotes_outputs=['*'],
        )

        # Instantiate the trajectory and add the phases
        traj = takeoff_trajectory_builder.build_trajectory(
            aviary_options=aviary_options,
            model=test_problem.model,
        )

        varnames = [
            Aircraft.Design.GROSS_MASS,
            Aircraft.Fuel.DENSITY,
            Aircraft.Wing.AREA,
            Aircraft.Wing.ASPECT_RATIO,
            Aircraft.Wing.SPAN,
            Mission.Takeoff.LIFT_COEFFICIENT_MAX,
        ]
        set_aviary_input_defaults(test_problem.model, varnames, aviary_options)

        setup_model_options(test_problem, aviary_options)

        # suppress warnings:
        # "input variable '...' promoted using '*' was already promoted using 'aircraft:*'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', om.PromotionWarning)
            test_problem.setup(check=False)

        set_aviary_initial_values(test_problem, aviary_options)

        takeoff_trajectory_builder.apply_initial_guesses(test_problem, 'traj')

        test_problem.final_setup()
        dm.run_problem(test_problem, run_driver=False, make_plots=True)

        distance1 = test_problem.get_val(
            'traj.takeoff_climb_gradient_to_obstacle.timeseries.distance', units='ft'
        )[0]
        assert_near_equal(distance1, 5498.25767039, 1e-3)

        distance1 = test_problem.get_val(
            'traj.takeoff_v1_to_roll_stop.timeseries.distance', units='ft'
        )[0]
        assert_near_equal(distance1, 3893.18691014, 1e-3)


if __name__ == '__main__':
    unittest.main()
