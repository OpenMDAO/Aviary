from copy import deepcopy
import numpy as np
import unittest

import openmdao.api as om
from openmdao.utils.assert_utils import assert_near_equal
from openmdao.utils.testing_utils import require_pyoptsparse, use_tempdirs

from aviary.core.aviary_problem import AviaryProblem
from aviary.subsystems.balanced_field.balanced_field_builder import BalancedFieldBuilder
from aviary.variable_info.variables import Aircraft, Mission


@use_tempdirs
class TestBalancedFieldBuilder(unittest.TestCase):
    """Test the balanced field subsystem builder in an Aviary problem."""

    @require_pyoptsparse(optimizer='SNOPT')
    def test_balanced_field_trajectory_builder_aircraft1(self):
        from aviary.models.aircraft.advanced_single_aisle.phase_info import phase_info

        local_phase_info = deepcopy(phase_info)

        prob = AviaryProblem()

        prob.load_inputs(
            'models/aircraft/advanced_single_aisle/advanced_single_aisle_FLOPS.csv',
            local_phase_info,
        )

        prob.load_external_subsystems([BalancedFieldBuilder()])

        # A few values that aren't in the csv file.
        prob.aviary_inputs.set_val(Mission.Takeoff.LIFT_OVER_DRAG, 17.35, units='unitless')
        #prob.aviary_inputs.set_val(
        #    Aircraft.Propulsion.TOTAL_SCALED_SLS_THRUST, 24555.5 * 2, units='lbf'
        #)

        # initial guess for mass
        prob.aviary_inputs.set_val(Aircraft.Design.GROSS_MASS, 115000.0, units='lbm')

        prob.check_and_preprocess_inputs()

        prob.build_model()
        prob.add_driver('SNOPT', max_iter=50, verbosity=1)

        prob.add_design_variables()

        prob.add_objective()

        prob.setup()

        prob.run_aviary_problem()

        distance = prob.model.get_val('balanced_field_length.distance_obstacle', units='ft')[0]
        assert_near_equal(distance, 6555.69353381, 1e-4)

    @require_pyoptsparse(optimizer='SNOPT')
    def test_balanced_field_trajectory_builder_aircraft2(self):
        from aviary.models.missions.energy_state_default import phase_info

        local_phase_info = deepcopy(phase_info)

        prob = AviaryProblem()

        prob.load_inputs(
            'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv',
            local_phase_info,
        )

        from aviary.validation_cases.validation_data.test_models.aircraft_FwFm_balanced_field_phase_info import (
            phase_info as mission_info,
        )

        prob.load_external_subsystems(
            [
                BalancedFieldBuilder(
                    phase_info=mission_info,
                )
            ]
        )

        # A few values that aren't in the csv file.
        prob.aviary_inputs.set_val(Mission.Takeoff.AIRPORT_ALTITUDE, 0.0, 'ft')
        prob.aviary_inputs.set_val(Mission.Takeoff.DRAG_COEFFICIENT_MIN, 0.05, 'unitless')
        prob.aviary_inputs.set_val(Mission.Takeoff.LIFT_COEFFICIENT_MAX, 3.0, 'unitless')
        prob.aviary_inputs.set_val(Mission.Takeoff.OBSTACLE_HEIGHT, 35.0, 'ft')
        prob.aviary_inputs.set_val(Mission.Takeoff.ANGLE_OF_ATTACK_RUNWAY, 0.0, 'deg')
        prob.aviary_inputs.set_val(Mission.Takeoff.ROLLING_FRICTION_COEFFICIENT, 0.0175)
        prob.aviary_inputs.set_val(Mission.Takeoff.BRAKING_FRICTION_COEFFICIENT, 0.35)
        prob.aviary_inputs.set_val(Mission.Takeoff.SPOILER_DRAG_COEFFICIENT, 0.085000)
        prob.aviary_inputs.set_val(Mission.Takeoff.SPOILER_LIFT_COEFFICIENT, -0.810000)
        prob.aviary_inputs.set_val(Mission.Takeoff.THRUST_INCIDENCE, 0.0, 'deg')
        prob.aviary_inputs.set_val(Mission.Takeoff.FUEL_MASS, 577.0, 'lbm')
        prob.aviary_inputs.set_val(Aircraft.Wing.HEIGHT, 8.6, 'ft')

        prob.check_and_preprocess_inputs()

        prob.build_model()
        prob.add_driver('SNOPT', max_iter=50, verbosity=1)

        prob.add_design_variables()

        prob.add_objective()

        prob.setup()

        prob.run_aviary_problem()

        distance = prob.model.get_val('balanced_field_length.distance_obstacle', units='ft')[0]
        assert_near_equal(distance, 4291.28693075, 1e-4)


if __name__ == '__main__':
    # unittest.main()

    z = TestBalancedFieldBuilder()
    z.test_balanced_field_trajectory_builder_aircraft1()
