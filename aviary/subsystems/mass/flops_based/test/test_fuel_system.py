import unittest

import openmdao.api as om
from openmdao.utils.testing_utils import use_tempdirs
from parameterized import parameterized

from aviary.subsystems.mass.flops_based.fuel_system import (
    AltFuelSystemMass,
    TransportFuelSystemMass,
)
from aviary.utils.test_utils.variable_test import assert_match_varnames
from aviary.validation_cases.validation_tests import (
    Version,
    flops_validation_test,
    get_flops_case_names,
    get_flops_inputs,
    get_flops_options,
    print_case,
)
from aviary.variable_info.enums import FuelType
from aviary.variable_info.variables import Aircraft


@use_tempdirs
class AltFuelSystemTest(unittest.TestCase):
    def setUp(self):
        self.prob = om.Problem()

    @parameterized.expand(get_flops_case_names(), name_func=print_case)
    def test_case(self, case_name):
        prob = self.prob

        inputs = get_flops_inputs(case_name, preprocess=True)

        options = {
            Aircraft.Fuel.NUM_TANKS: inputs.get_val(Aircraft.Fuel.NUM_TANKS),
        }

        prob.model.add_subsystem(
            'alt_fuel_sys_test',
            AltFuelSystemMass(**options),
            promotes_outputs=['*'],
            promotes_inputs=['*'],
        )

        prob.model_options['*'] = get_flops_options(case_name, preprocess=True)
        prob.model_options['*'][Aircraft.Fuel.TYPE] = [FuelType.JET_A]

        prob.setup(check=False, force_alloc_complex=True)

        flops_validation_test(
            self,
            prob,
            case_name,
            input_keys=[Aircraft.Fuel.FUEL_SYSTEM_MASS_SCALER, Aircraft.Fuel.MAX_CAPACITY_MASS],
            output_keys=Aircraft.Fuel.FUEL_SYSTEM_MASS,
            version=Version.ALTERNATE,
        )

    def test_IO(self):
        assert_match_varnames(self.prob.model)


@use_tempdirs
class TransportFuelSystemTest(unittest.TestCase):
    def setUp(self):
        self.prob = om.Problem()

    @parameterized.expand(get_flops_case_names(), name_func=print_case)
    def test_case(self, case_name):
        prob = self.prob

        inputs = get_flops_inputs(case_name, preprocess=True)

        options = {
            Aircraft.Propulsion.TOTAL_NUM_ENGINES: inputs.get_val(
                Aircraft.Propulsion.TOTAL_NUM_ENGINES
            ),
        }

        prob.model.add_subsystem(
            'transport_fuel_sys_test',
            TransportFuelSystemMass(**options),
            promotes_outputs=['*'],
            promotes_inputs=['*'],
        )

        prob.model_options['*'] = get_flops_options(case_name, preprocess=True)
        prob.model_options['*'][Aircraft.Fuel.TYPE] = [FuelType.JET_A]

        prob.setup(check=False, force_alloc_complex=True)

        flops_validation_test(
            self,
            prob,
            case_name,
            input_keys=[
                Aircraft.Fuel.FUEL_SYSTEM_MASS_SCALER,
                Aircraft.Fuel.MAX_CAPACITY_MASS,
                Aircraft.Design.MAX_MACH,
            ],
            output_keys=Aircraft.Fuel.FUEL_SYSTEM_MASS,
            version=Version.TRANSPORT_and_BWB,
            tol=8.0e-4,
        )

    def test_IO(self):
        assert_match_varnames(self.prob.model)


if __name__ == '__main__':
    unittest.main()
