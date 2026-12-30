import unittest
from copy import deepcopy

import numpy as np
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials, assert_near_equal
from openmdao.utils.testing_utils import use_tempdirs

from aviary.models.missions.energy_state_default import phase_info
from aviary.subsystems.energy.fuel_summation import FuelSummationGroup
from aviary.utils.aviary_values import AviaryValues
from aviary.variable_info.enums import EquationsOfMotion, FuelType
from aviary.variable_info.functions import setup_model_options
from aviary.variable_info.variables import Aircraft, Mission, Settings


@use_tempdirs
class TestFuelSummation(unittest.TestCase):
    def test_fuel_group(self):
        """Test single-fuel FuelSummationGroup values, constraints, and partials."""
        local_phase_info = deepcopy(phase_info)

        local_phase_info['descent']['user_options']['reserve'] = True
        prob = om.Problem()
        prob.model.add_subsystem(
            'fuel_group', FuelSummationGroup(mission_info=local_phase_info), promotes=['*']
        )

        setup_model_options(
            prob,
            AviaryValues(
                {
                    Mission.RESERVE_FUEL_MARGIN: ([0.02], 'unitless'),
                    Mission.RESERVE_FUEL_MASS_ADDITIONAL: ([300], 'lbm'),
                    Aircraft.Fuel.IGNORE_FUEL_CAPACITY_CONSTRAINT: (False, 'unitless'),
                    Aircraft.Fuel.TYPE: ([FuelType.JET_A], 'unitless'),
                    Settings.EQUATIONS_OF_MOTION: (EquationsOfMotion.ENERGY_STATE, 'unitless'),
                }
            ),
        )

        prob.setup(force_alloc_complex=True)

        prob.set_val(Mission.GROSS_MASS, 140_000, units='lbm')
        prob.set_val(Mission.ZERO_FUEL_MASS, 110_000, units='lbm')
        prob.set_val('main_mission_fuel.mission_fuel', 20_000, units='lbm')
        prob.set_val('reserve_mission_fuel.fuel_initial', 20_000, 'lbm')
        prob.set_val('reserve_mission_fuel.fuel_final', 30_000, 'lbm')
        prob.set_val(Aircraft.Fuel.MAX_CAPACITY_MASS, 20_000, units='lbm')
        prob.set_val(Aircraft.Fuel.UNUSABLE_FUEL_MASS, 750, units='lbm')
        prob.set_val(Mission.Taxi.FUEL_MASS_TAXI_OUT, 20, units='lbm')
        prob.set_val(Mission.Taxi.FUEL_MASS_TAXI_IN, 0, units='lbm')
        prob.set_val(Mission.Takeoff.FUEL_MASS, 0, units='lbm')

        prob.run_model()

        expected_values = {
            Mission.TOTAL_FUEL_MASS: (30_720.4, 'lbm'),
            Mission.Constraints.MASS_RESIDUAL: (-720.4, 'lbm'),
            Mission.Constraints.EXCESS_FUEL_MASS_CAPACITY: (-11_470.4, 'lbm'),
            Mission.BLOCK_FUEL_MASS: (20_020, 'lbm'),
        }

        for var_name, (expected, units) in expected_values.items():
            with self.subTest(var=var_name):
                assert_near_equal(prob.get_val(var_name, units=units), expected, 1e-10)

        constraints = prob.list_driver_vars(out_stream=None)['constraints'][0][0]
        with self.subTest('constraint_test'):
            assert_near_equal(constraints, Mission.Constraints.EXCESS_FUEL_MASS_CAPACITY)

        with self.subTest(check='partials'):
            partial_data = prob.check_partials(out_stream=None, method='cs')
            assert_check_partials(partial_data, atol=1e-9, rtol=1e-9)

    def test_multi_fuel_group(self):
        """Test multi-fuel FuelSummationGroup vector totals, scalar mass residual, and partials."""
        local_phase_info = deepcopy(phase_info)

        local_phase_info['descent']['user_options']['reserve'] = True
        prob = om.Problem()
        prob.model.add_subsystem(
            'fuel_group', FuelSummationGroup(mission_info=local_phase_info), promotes=['*']
        )

        setup_model_options(
            prob,
            AviaryValues(
                {
                    Mission.RESERVE_FUEL_MARGIN: ([0.02, 0.05], 'unitless'),
                    Mission.RESERVE_FUEL_MASS_ADDITIONAL: ([300, 100], 'lbm'),
                    Aircraft.Fuel.IGNORE_FUEL_CAPACITY_CONSTRAINT: (False, 'unitless'),
                    Aircraft.Fuel.TYPE: ([FuelType.JET_A, FuelType.METHANE_LIQUID], 'unitless'),
                    Settings.EQUATIONS_OF_MOTION: (EquationsOfMotion.ENERGY_STATE, 'unitless'),
                }
            ),
        )

        prob.setup(force_alloc_complex=True)

        prob.set_val(Mission.GROSS_MASS, 150_000, units='lbm')
        prob.set_val(Mission.ZERO_FUEL_MASS, 110_000, units='lbm')
        prob.set_val('main_mission_fuel.mission_fuel', np.array([20_000, 5_000]), units='lbm')
        prob.set_val('reserve_mission_fuel.fuel_initial', np.array([20_000, 5_000]), units='lbm')
        prob.set_val('reserve_mission_fuel.fuel_final', np.array([30_000, 7_000]), units='lbm')
        prob.set_val(Aircraft.Fuel.MAX_CAPACITY_MASS, np.array([35_000, 10_000]), units='lbm')
        prob.set_val(Aircraft.Fuel.UNUSABLE_FUEL_MASS, np.array([750, 200]), units='lbm')
        prob.set_val(Mission.Taxi.FUEL_MASS_TAXI_OUT, np.array([20, 10]), units='lbm')
        prob.set_val(Mission.Taxi.FUEL_MASS_TAXI_IN, np.array([15, 5]), units='lbm')
        prob.set_val(Mission.Takeoff.FUEL_MASS, np.array([100, 50]), units='lbm')

        prob.run_model()

        # Fuel 0: mission=20120, reserve=10000 + 0.02*20120 + 300 = 10702.4, total=30822.4
        # Fuel 1: mission=5060,  reserve=2000  + 0.05*5060  + 100 = 2353.0,  total=7413.0
        # Combined total = 38235.4 -> mass_residual = 150000 - 110000 - 38235.4 = 1764.6
        expected_values = {
            Mission.FUEL_MASS: (np.array([20_120.0, 5_060.0]), 'lbm'),
            Mission.TOTAL_RESERVE_FUEL_MASS: (np.array([10_702.4, 2_353.0]), 'lbm'),
            Mission.TOTAL_FUEL_MASS: (np.array([30_822.4, 7_413.0]), 'lbm'),
            Mission.Constraints.MASS_RESIDUAL: (1_764.6, 'lbm'),
            Mission.Constraints.EXCESS_FUEL_MASS_CAPACITY: (np.array([3_427.6, 2_387.0]), 'lbm'),
            Mission.BLOCK_FUEL_MASS: (np.array([20_135.0, 5_065.0]), 'lbm'),
        }

        for var_name, (expected, units) in expected_values.items():
            with self.subTest(var=var_name):
                assert_near_equal(prob.get_val(var_name, units=units), expected, 1e-10)

        with self.subTest(check='partials'):
            partial_data = prob.check_partials(out_stream=None, method='cs')
            assert_check_partials(partial_data, atol=1e-9, rtol=1e-9)

    def test_no_constraint(self):
        """Test the component again, this time not adding the excess fuel capacity constraint."""
        local_phase_info = deepcopy(phase_info)

        local_phase_info['descent']['user_options']['reserve'] = True
        prob = om.Problem()
        prob.model.add_subsystem(
            'fuel_group', FuelSummationGroup(mission_info=local_phase_info), promotes=['*']
        )

        setup_model_options(
            prob,
            AviaryValues(
                {
                    Aircraft.Fuel.IGNORE_FUEL_CAPACITY_CONSTRAINT: (True, 'unitless'),
                    Aircraft.Fuel.TYPE: ([FuelType.JET_A], 'unitless'),
                }
            ),
        )

        prob.setup(force_alloc_complex=True)

        prob.run_model()

        with self.subTest('constraint_test'):
            try:
                constraints = prob.list_driver_vars(out_stream=None)['constraints'][0][0]
                # assert_near_equal(constraints, Mission.Constraints.EXCESS_FUEL_MASS_CAPACITY)
            except IndexError:
                pass
            else:
                raise UserWarning(
                    f'Unexpected constraints are active in the problem: {constraints}'
                )


if __name__ == '__main__':
    unittest.main()
