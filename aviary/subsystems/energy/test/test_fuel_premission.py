import unittest

import numpy as np
import openmdao.api as om
from openmdao.core.system import System
from openmdao.utils.assert_utils import assert_check_partials, assert_near_equal
from openmdao.utils.testing_utils import use_tempdirs

import aviary.api as av
from aviary.subsystems.energy.fuel_static import FuelStatic
from aviary.subsystems.energy.fuel_tank_model import FuelTankModel
from aviary.utils.preprocessors import preprocess_fuel
from aviary.variable_info.enums import FuelType
from aviary.variable_info.functions import setup_model_options
from aviary.variable_info.variables import Aircraft, Settings


class MinimumFuelTank(FuelTankModel):
    """Minimal fuel tank model."""

    def build_pre_mission(
        self, aviary_inputs: av.AviaryValues | None = None, subsystem_options: dict | None = None
    ) -> None | System:
        comp = om.ExecComp(
            'fuel_capacity = density * volume',
            fuel_capacity={'units': 'lbm'},
            density={'units': 'lbm/ft**3'},
            volume={'units': 'ft**3'},
        )
        group = om.Group()
        group.add_subsystem(
            'capacity',
            comp,
            promotes_inputs=[
                ('density', av.Aircraft.Fuel.DENSITY),
                ('volume', av.Aircraft.Fuel.MAX_CAPACITY_VOLUME),
            ],
            promotes_outputs=[('fuel_capacity', av.Aircraft.Fuel.MAX_CAPACITY_MASS)],
        )
        return group


@use_tempdirs
class FuelPreMissionTest(unittest.TestCase):
    def setUp(self):
        self.prob = om.Problem()

    def test_single_tank(self):
        tank_model = MinimumFuelTank()
        tank_model.fuel_type = FuelType.JET_A

        options = av.AviaryValues()
        options.set_val(Settings.VERBOSITY, 0)
        preprocess_fuel(options, fuel_tank_models=[tank_model])

        self.prob.model = FuelStatic(
            mode='premission', aviary_options=options, fuel_tank_models=[tank_model]
        )

        setup_model_options(self.prob, options)

        self.prob.setup(force_alloc_complex=True)

        for option in options:
            try:
                self.prob.model.set_val(option[0], option[1][0], option[1][1])
            except KeyError:
                # skip options, which can't use set_val
                pass

        self.prob.set_val(Aircraft.Fuel.MAX_CAPACITY_VOLUME, 100.0, units='ft**3')

        self.prob.run_model()

        max_capacity_mass = self.prob.get_val(Aircraft.Fuel.MAX_CAPACITY_MASS, units='lbm')

        expected_max_capacity_mass = 5011.94908998

        assert_near_equal(max_capacity_mass, expected_max_capacity_mass, tolerance=1e-10)

        partial_data = self.prob.check_partials(out_stream=None, method='cs')
        assert_check_partials(partial_data, atol=1e-10, rtol=1e-10)

    def test_multi_tank(self):
        jet_a_tank = MinimumFuelTank()
        jet_a_tank.fuel_type = FuelType.JET_A
        lng_tank = MinimumFuelTank()
        lng_tank.fuel_type = FuelType.METHANE_LIQUID
        lng_tank.name = 'lng_tank'

        tank_models = [jet_a_tank, lng_tank]

        options = av.AviaryValues()
        options.set_val(Settings.VERBOSITY, 0)
        preprocess_fuel(options, fuel_tank_models=tank_models)

        self.prob.model = FuelStatic(
            mode='premission', aviary_options=options, fuel_tank_models=tank_models
        )

        setup_model_options(self.prob, options)

        self.prob.setup(force_alloc_complex=True)

        for option in options:
            try:
                self.prob.model.set_val(option[0], option[1][0], option[1][1])
            except KeyError:
                # skip options, which can't use set_val
                pass

        self.prob.set_val(Aircraft.Fuel.MAX_CAPACITY_VOLUME, np.array([100.0, 50.0]), units='ft**3')

        self.prob.run_model()

        max_capacity_mass = self.prob.get_val(Aircraft.Fuel.MAX_CAPACITY_MASS, units='lbm')

        expected_max_capacity_mass = np.array([5011.94908998, 1402.59769309])

        assert_near_equal(max_capacity_mass, expected_max_capacity_mass, tolerance=1e-10)

        partial_data = self.prob.check_partials(out_stream=None, method='cs')
        assert_check_partials(partial_data, atol=1e-10, rtol=1e-10)


if __name__ == '__main__':
    unittest.main()
