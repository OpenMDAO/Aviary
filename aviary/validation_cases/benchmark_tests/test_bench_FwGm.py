import unittest
from copy import deepcopy

from openmdao.core.problem import _clear_problem_names
from openmdao.utils.assert_utils import assert_near_equal
from openmdao.utils.testing_utils import require_pyoptsparse, use_tempdirs

from aviary.interface.run_aviary import run_aviary
from aviary.models.missions.two_dof_default import phase_info
from aviary.validation_cases.benchmark_utils import print_benchmark_results
from aviary.variable_info.variables import Aircraft, Mission


@use_tempdirs
class ProblemPhaseTestCase(unittest.TestCase):
    """
    Test the setup and run of a large single aisle commercial transport aircraft using
    FLOPS mass method, GASP aero method, and TWO_DEGREES_OF_FREEDOM mission method.
    Expected outputs based on 'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv' model.
    """

    def setUp(self):
        _clear_problem_names()  # need to reset these to simulate separate runs

    @require_pyoptsparse(optimizer='IPOPT')
    def bench_test_swap_3_FwGm_IPOPT(self):
        local_phase_info = deepcopy(phase_info)
        prob = run_aviary(
            'validation_cases/validation_data/test_models/aircraft_for_bench_FwGm.csv',
            local_phase_info,
            max_iter=50,
            verbosity=0,
            optimizer='IPOPT',
        )

        print_benchmark_results(prob)
        # TODO: This problem does not always converge?
        self.assertTrue(prob.result.success)

        rtol = 1e-4

        # There are no truth values for these.
        expected_values = {
            Aircraft.Design.GROSS_MASS: 176830.97,
            Mission.OPERATING_MASS: 100615.72,
            Mission.TOTAL_FUEL_MASS: 38359.25,
            Mission.Landing.GROUND_DISTANCE: 2610.90,
            'traj.desc2.timeseries.distance': 3675.0,
        }

        for var_name, expected_val in expected_values.items():
            with self.subTest(var=var_name):
                if var_name == 'traj.desc2.timeseries.distance':
                    assert_near_equal(prob.get_val(var_name)[-1], expected_val, tolerance=rtol)
                else:
                    assert_near_equal(prob.get_val(var_name), expected_val, tolerance=rtol)

    @require_pyoptsparse(optimizer='SNOPT')
    def bench_test_swap_3_FwGm_SNOPT(self):
        local_phase_info = deepcopy(phase_info)
        prob = run_aviary(
            'validation_cases/validation_data/test_models/aircraft_for_bench_FwGm.csv',
            local_phase_info,
            verbosity=0,
            optimizer='SNOPT',
            max_iter=60,
        )

        print_benchmark_results(prob)
        self.assertTrue(prob.result.success)

        rtol = 1e-4

        # There are no truth values for these.
        expected_values = {
            Aircraft.Design.GROSS_MASS: 176830.97,
            Mission.OPERATING_MASS: 100615.72,
            Mission.TOTAL_FUEL_MASS: 38359.25,
            Mission.Landing.GROUND_DISTANCE: 2610.90,
            'traj.desc2.timeseries.distance': 3675.0,
        }

        for var_name, expected_val in expected_values.items():
            with self.subTest(var=var_name):
                if var_name == 'traj.desc2.timeseries.distance':
                    assert_near_equal(prob.get_val(var_name)[-1], expected_val, tolerance=rtol)
                else:
                    assert_near_equal(prob.get_val(var_name), expected_val, tolerance=rtol)


if __name__ == '__main__':
    unittest.main()
    test = ProblemPhaseTestCase()
    test.setUp()
    # test.bench_test_swap_3_FwGm_SNOPT()
    # test.bench_test_swap_3_FwGm_IPOPT()
