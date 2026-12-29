"""
Test the conversion between phase info and phase builder to ensure
consistency and correctness.
"""

import unittest
from copy import deepcopy

from openmdao.utils.assert_utils import assert_near_equal, assert_warning
from openmdao.utils.testing_utils import use_tempdirs

from aviary.core.aviary_problem import AviaryProblem
from aviary.models.missions.energy_state_default import phase_info as ph_in_energy_state
from aviary.models.missions.energy_state_default import (
    phase_info_parameterization as phase_info_parameterization_energy_state,
)
from aviary.models.missions.two_dof_default import phase_info as ph_in_two_dof
from aviary.models.missions.two_dof_default import (
    phase_info_parameterization as phase_info_parameterization_two_dof,
)
from aviary.variable_info.enums import ProblemType
from aviary.variable_info.variables import Aircraft, Dynamic, Mission, Settings


@use_tempdirs
class TestParameterizePhaseInfo(unittest.TestCase):
    def test_phase_info_parameterization_two_dof(self):
        phase_info = deepcopy(ph_in_two_dof)

        prob = AviaryProblem()

        csv_path = 'models/aircraft/small_single_aisle/small_single_aisle_GASP.csv'

        prob.load_inputs(
            csv_path, phase_info, phase_info_modifier=phase_info_parameterization_two_dof
        )

        # We can set some crazy vals, since we aren't going to optimize.
        prob.aviary_inputs.set_val(Aircraft.Design.RANGE, 5000, 'km')
        prob.aviary_inputs.set_val(Aircraft.Design.CRUISE_ALTITUDE, 31000, units='ft')
        prob.aviary_inputs.set_val(Aircraft.Design.GROSS_MASS, 120000, 'lbm')
        prob.aviary_inputs.set_val(Aircraft.Design.MACH, 0.6, 'unitless')

        prob.check_and_preprocess_inputs()

        prob.add_pre_mission_systems()
        prob.add_phases()
        prob.add_post_mission_systems()

        prob.link_phases()

        prob.setup()

        prob.run_model()

        assert_near_equal(
            prob.get_val('traj.desc2.timeseries.input_values:distance', units='km')[-1], 5000.0
        )
        assert_near_equal(
            prob.get_val('traj.climb2.timeseries.input_values:altitude', units='ft')[-1], 31000.0
        )
        assert_near_equal(
            prob.get_val('traj.groundroll.timeseries.input_values:mass', units='lbm')[0], 120000.0
        )
        assert_near_equal(prob.get_val('traj.cruise.timeseries.mach')[0], 0.6)

    def test_phase_info_parameterization_energy_state(self):
        phase_info = deepcopy(ph_in_energy_state)

        prob = AviaryProblem()

        csv_path = 'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv'

        prob.load_inputs(
            csv_path, phase_info, phase_info_modifier=phase_info_parameterization_energy_state
        )

        # We can set some crazy vals, since we aren't going to optimize.
        prob.aviary_inputs.set_val(Aircraft.Design.RANGE, 5000.0, 'km')
        prob.aviary_inputs.set_val(Aircraft.Design.CRUISE_ALTITUDE, 31000.0, units='ft')
        prob.aviary_inputs.set_val(Aircraft.Design.GROSS_MASS, 195000.0, 'lbm')
        prob.aviary_inputs.set_val(Aircraft.Design.CRUISE_MACH, 0.6, 'unitless')

        prob.check_and_preprocess_inputs()

        prob.build_model()
        prob.add_design_variables()

        prob.setup()

        prob.run_model()

        con_range = prob.driver._cons[Mission.RANGE]['equals']
        design_range = prob.aviary_inputs.get_val(Aircraft.Design.RANGE, units='nmi')
        assert_near_equal(con_range, design_range, tolerance=1e-3)
        assert_near_equal(prob.get_val('traj.cruise.timeseries.altitude', units='ft')[0], 31000.0)
        assert_near_equal(prob.get_val('traj.cruise.timeseries.mach')[0], 0.6)


@use_tempdirs
class TestPhaseInfoAPI(unittest.TestCase):
    def test_time_duration(self):
        phase_info = {
            'pre_mission': {'include_takeoff': False, 'optimize_mass': False},
            'only_cruise': {
                'user_options': {
                    'num_segments': 5,
                    'order': 3,
                    'mach_initial': (0.72, 'unitless'),
                    'mach_final': (0.72, 'unitless'),
                    'altitude_initial': (32000.0, 'ft'),
                    'altitude_final': (32000.0, 'ft'),
                    'time_duration': (77, 's'),
                },
            },
        }
        prob = AviaryProblem()

        csv_path = 'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv'

        prob.load_inputs(csv_path, phase_info)

        prob.check_and_preprocess_inputs()

        prob.build_model()

        prob.setup()

        prob.run_aviary_problem()

        time = prob.get_val('traj.only_cruise.timeseries.time', units='s')[-1]
        assert_near_equal(time, 77.0, 1e-5)

    def test_control_path_constraint(self):
        phase_info = {
            'pre_mission': {'include_takeoff': False, 'optimize_mass': False},
            'only_cruise': {
                'user_options': {
                    'num_segments': 5,
                    'order': 3,
                    'mach_initial': (0.72, 'unitless'),
                    'mach_optimize': True,
                    'mach_final': (0.72, 'unitless'),
                    'altitude_initial': (32000.0, 'ft'),
                    'altitude_final': (32000.0, 'ft'),
                    'time_duration': (77, 's'),
                    'constraints': {
                        'mach': {
                            'lower': 0.1,
                            'upper': 0.86,
                            'type': 'path',  # enforced at ALL nodes, not just endpoints
                            'units': 'unitless',
                        },
                    },
                },
            },
        }
        prob = AviaryProblem()

        csv_path = 'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv'

        prob.load_inputs(csv_path, phase_info)

        prob.check_and_preprocess_inputs()

        prob.build_model()

        prob.setup()

        prob.run_aviary_problem()

        cons = prob.driver.get_constraint_values()
        self.assertTrue('traj.only_cruise.mach[initial]' in cons)

    def test_control_path_constraint_2dof_phases(self):
        phase_info = deepcopy(ph_in_two_dof)

        phase_info['accel']['user_options']['constraints'] = {
            Dynamic.Vehicle.ANGLE_OF_ATTACK: {
                'lower': 0.1,
                'upper': 15.0,
                'type': 'path',
                'units': 'deg',
            },
        }
        phase_info['groundroll']['user_options']['constraints'] = {
            'fuselage_pitch': {
                'lower': -1.0,
                'upper': 1.0,
                'type': 'path',
                'units': 'deg',
            },
        }
        phase_info['cruise']['user_options']['constraints'] = {
            Dynamic.Vehicle.LIFT: {
                'lower': 1000.0,
                'type': 'path',
                'units': 'lbf',
            },
        }

        prob = AviaryProblem()

        csv_path = 'validation_cases/validation_data/test_models/aircraft_for_bench_GwGm.csv'

        prob.load_inputs(csv_path, phase_info)

        prob.check_and_preprocess_inputs()

        prob.build_model()

        prob.setup()
        prob.run_model()

        cons = prob.driver.get_constraint_values()
        self.assertTrue('traj.accel.angle_of_attack[path]' in cons)
        self.assertTrue('traj.groundroll.fuselage_pitch[path]' in cons)
        self.assertTrue('traj.cruise.lift[path]' in cons)

    def test_target_range(self):
        # Tests warning messages for different usecases of target_range.
        csv_path = 'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv'

        phase_info = deepcopy(ph_in_energy_state)
        phase_info['post_mission']['target_range'] = (99.0, 'nmi')

        prob = AviaryProblem(verbosity=1)
        prob.load_inputs(csv_path, phase_info)
        prob.check_and_preprocess_inputs()
        prob.build_model()

        msg = 'Design range 3500.0 differs from target_range 99.0 (NM).'
        with assert_warning(UserWarning, msg):
            prob.add_design_variables()

        prob = AviaryProblem(verbosity=1)
        prob.load_inputs(csv_path, phase_info)
        prob.aviary_inputs.set_val(Settings.PROBLEM_TYPE, ProblemType.OFF_DESIGN_MAX_RANGE)
        prob.problem_type = ProblemType.OFF_DESIGN_MAX_RANGE

        prob.check_and_preprocess_inputs()
        prob.build_model()

        msg = 'Disabling range constraint for max range mission.'
        with assert_warning(UserWarning, msg):
            prob.add_design_variables()

        del phase_info['post_mission']['target_range']

        prob = AviaryProblem(verbosity=1)
        prob.load_inputs(csv_path, phase_info)
        prob.check_and_preprocess_inputs()
        prob.build_model()

        msg = 'Sizing mission does not include a target range.'
        with assert_warning(UserWarning, msg):
            prob.add_design_variables()

        print('done')

    def test_set_initial_solver_var_in_phase_info(self):
        # This tests that we can set initial conditions for solver variables in the phase_info.
        # The throttle variable in energy state is the main usecase.
        csv_path = 'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv'

        phase_info = deepcopy(ph_in_energy_state)
        phase_info['climb']['initial_guesses'] = {'throttle': ((0.345, 0.456), 'unitless')}

        prob = AviaryProblem(verbosity=1)
        prob.load_inputs(csv_path, phase_info)
        prob.check_and_preprocess_inputs()
        prob.build_model()

        prob.setup()
        prob.final_setup()

        throttle = prob.get_val('traj.climb.rhs_all.throttle')
        assert_near_equal(throttle[0], 0.345)
        assert_near_equal(throttle[-1], 0.456)


# To run the tests
if __name__ == '__main__':
    # unittest.main()
    test = TestPhaseInfoAPI()
    test.test_set_initial_solver_var_in_phase_info()
