from copy import deepcopy
import unittest

import aviary.api as av
from aviary.core.aviary_problem import AviaryProblem
from aviary.variable_info.enums import EquationsOfMotion, LegacyCode
from aviary.variable_info.variables import Aircraft, Settings
from aviary.models.missions.two_dof_wind_default import phase_info

from openmdao.utils.testing_utils import use_tempdirs

@use_tempdirs
class TwoDOFWindConfiguratorTest(unittest.TestCase):
    """Smoke test: run the wind-axis (generalized forces) EOM through the full pipeline."""

    # def test_2dof_wind_configurator(self):
    #     local_phase_info = deepcopy(phase_info)
    #     prob = AviaryProblem(verbosity=0)

    #     # FwFm is a pure-FLOPS deck (it has FLOPS geometry inputs like fuselage length
    #     # set directly). Since every wind-axis phase uses tabular_cruise aero, geometry
    #     # falls back to FLOPS even though aero is GASP (see AviaryGroup.add_pre_mission_systems
    #     # "all_tabular" branch), so FLOPS geometry inputs are required. GASP aero
    #     # preprocessing also needs a few GASP-only wing options that this FLOPS deck
    #     # doesn't define, so fill in reasonable (strut-free, fold-free) defaults.
    #     aviary_inputs, _ = av.create_vehicle(
    #         'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv'
    #     )
    #     aviary_inputs.set_val(Settings.EQUATIONS_OF_MOTION, EquationsOfMotion.TWO_DOF_WIND)
    #     aviary_inputs.set_val(Settings.AERODYNAMICS_METHOD, LegacyCode.GASP)
    #     aviary_inputs.set_val(Aircraft.Wing.HAS_STRUT, False)
    #     aviary_inputs.set_val(Aircraft.Wing.HAS_FOLD, False)
    #     aviary_inputs.set_val(Aircraft.Wing.CHOOSE_FOLD_LOCATION, True)

    #     prob.load_inputs(aviary_inputs, local_phase_info)

    #     prob.check_and_preprocess_inputs()

    #     prob.build_model()

    #     prob.add_driver('SNOPT', max_iter=100)
    #     prob.add_design_variables()
    #     prob.add_objective()

    #     prob.setup()

    #     prob.run_aviary_problem()

    #     self.assertEqual(prob.driver.result['exit_status'], 'SUCCESS')

    # def test_2dof_wind_configurator_with_takeoff(self):
    #     local_phase_info = deepcopy(phase_info)
    #     local_phase_info['pre_mission']['include_takeoff'] = True

    #     prob = AviaryProblem(verbosity=0)

    #     # FwFm is a pure-FLOPS deck (it has FLOPS geometry inputs like fuselage length
    #     # set directly). Since every wind-axis phase uses tabular_cruise aero, geometry
    #     # falls back to FLOPS even though aero is GASP (see AviaryGroup.add_pre_mission_systems
    #     # "all_tabular" branch), so FLOPS geometry inputs are required. GASP aero
    #     # preprocessing also needs a few GASP-only wing options that this FLOPS deck
    #     # doesn't define, so fill in reasonable (strut-free, fold-free) defaults.
    #     aviary_inputs, _ = av.create_vehicle(
    #         'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv'
    #     )
    #     aviary_inputs.set_val(Settings.EQUATIONS_OF_MOTION, EquationsOfMotion.TWO_DOF_WIND)
    #     aviary_inputs.set_val(Settings.AERODYNAMICS_METHOD, LegacyCode.GASP)
    #     aviary_inputs.set_val(Aircraft.Wing.HAS_STRUT, False)
    #     aviary_inputs.set_val(Aircraft.Wing.HAS_FOLD, False)
    #     aviary_inputs.set_val(Aircraft.Wing.CHOOSE_FOLD_LOCATION, True)

    #     prob.load_inputs(aviary_inputs, local_phase_info)

    #     prob.check_and_preprocess_inputs()

    #     prob.build_model()

    #     prob.add_driver('SNOPT', max_iter=100)
    #     prob.add_design_variables()
    #     prob.add_objective()

    #     prob.setup()

    #     prob.run_aviary_problem()
    #     # prob.model.list_vars(units=True, print_arrays=True)

    #     self.assertEqual(prob.driver.result['exit_status'], 'SUCCESS')

    def test_2dof_wind_configurator_with_aeropropsurrogate(self):
        local_phase_info = deepcopy(phase_info)
        local_phase_info['pre_mission']['include_takeoff'] = False

        # FwFm is a pure-FLOPS deck (it has FLOPS geometry inputs like fuselage length
        # set directly). Since every wind-axis phase uses tabular_cruise aero, geometry
        # falls back to FLOPS even though aero is GASP (see AviaryGroup.add_pre_mission_systems
        # "all_tabular" branch), so FLOPS geometry inputs are required. GASP aero
        # preprocessing also needs a few GASP-only wing options that this FLOPS deck
        # doesn't define, so fill in reasonable (strut-free, fold-free) defaults.
        aviary_inputs, _ = av.create_vehicle(
            'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv',
        )
        aviary_inputs.set_val(Settings.EQUATIONS_OF_MOTION, EquationsOfMotion.TWO_DOF_WIND)
        aviary_inputs.set_val(Settings.AERODYNAMICS_METHOD, LegacyCode.GASP)
        aviary_inputs.set_val(Aircraft.Wing.HAS_STRUT, False)
        aviary_inputs.set_val(Aircraft.Wing.HAS_FOLD, False)
        aviary_inputs.set_val(Aircraft.Wing.CHOOSE_FOLD_LOCATION, True)
        aviary_inputs.set_val(Aircraft.Engine.DATA_FILE, 'SROR_27k.csv')

        prob = AviaryProblem(verbosity=2)

        prob.load_inputs(aviary_inputs, local_phase_info)

        prob.check_and_preprocess_inputs()

        prob.build_model()

        prob.add_driver('SNOPT', max_iter=100)
        prob.add_design_variables()
        prob.add_objective()

        prob.setup()

        prob.run_aviary_problem()
        # prob.model.list_vars(units=True, print_arrays=True)

        self.assertEqual(prob.driver.result['exit_status'], 'SUCCESS')


if __name__ == '__main__':
    unittest.main()
