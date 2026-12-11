import unittest

import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials, assert_near_equal
from openmdao.utils.testing_utils import use_tempdirs

from aviary.subsystems.aerodynamics.aerodynamics_builder import CoreAerodynamicsBuilder
from aviary.subsystems.energy.energy_builder import CoreEnergyBuilder
from aviary.subsystems.geometry.geometry_builder import CoreGeometryBuilder
from aviary.subsystems.mass.mass_builder import CoreMassBuilder
from aviary.subsystems.premission import CorePreMission
from aviary.subsystems.propulsion.propulsion_builder import CorePropulsionBuilder
from aviary.subsystems.propulsion.utils import build_engine_deck
from aviary.utils.functions import set_aviary_initial_values
from aviary.utils.preprocessors import preprocess_options
from aviary.validation_cases.validation_data.test_data.V3_bug_fixed_IO import (
    V3_bug_fixed_non_metadata,
    V3_bug_fixed_options,
)
from aviary.validation_cases.validation_tests import get_flops_case_names, get_flops_inputs
from aviary.variable_info.enums import LegacyCode
from aviary.variable_info.functions import setup_model_options
from aviary.variable_info.variable_meta_data import CoreMetaData
from aviary.variable_info.variables import Aircraft, Mission, Settings

FLOPS = LegacyCode.FLOPS
GASP = LegacyCode.GASP

data_sets = get_flops_case_names()


def setup_options(priority_data, backfill_data):
    priority_keys = priority_data.keys()
    full_data = priority_data.deepcopy()

    # add options to priority data that exist in backfill data but not priorirty
    for key, (val, units) in backfill_data.items():
        if key not in priority_keys:
            (new_val, new_unit) = backfill_data.get_item(key)
            full_data.set_val(key, val=new_val, units=new_unit)

    return full_data


@use_tempdirs
class PreMissionTestCase(unittest.TestCase):
    def setUp(self):
        # set up inputs such that GASP inputs take priority

        case_name = 'LargeSingleAisle1FLOPS'

        flops_inputs = get_flops_inputs(case_name)
        # flops_outputs = get_flops_outputs(case_name)

        FLOPS_input = flops_inputs
        GASP_input = V3_bug_fixed_options

        self.prob = om.Problem()

        # TODO setup_options causes problems (lots of manual manipulation of variables needed
        # aferwords and fragile to changes in variables or subsystems - we should transition away from it)
        input_options = setup_options(GASP_input, FLOPS_input)
        # Note: if a parameter is not a GASP option but a FLOPS option, it is loaded in using default
        # value in meta data (see V3_bug_fixed_options). So, its value in FLOPS option is never loaded in.

        # manually set values
        input_options.set_val(Settings.MASS_METHOD, 'GASP')

        # delete the options that would override values
        input_options.delete(Aircraft.Wing.AREA)
        input_options.delete(Aircraft.Fuselage.LENGTH)
        input_options.delete(Aircraft.Wing.SPAN)
        input_options.delete(Aircraft.Nacelle.AVG_DIAMETER)
        input_options.delete(Aircraft.Fuselage.WETTED_AREA)
        input_options.delete(Aircraft.Wing.ULTIMATE_LOAD_FACTOR)
        input_options.delete(Aircraft.Fuel.MAX_CAPACITY_MASS)
        input_options.delete(Aircraft.Nacelle.AVG_LENGTH)
        input_options.delete(Aircraft.HorizontalTail.AREA)
        input_options.delete(Aircraft.VerticalTail.AREA)

        engines = [build_engine_deck(input_options)]

        prop = CorePropulsionBuilder('propulsion', CoreMetaData, engines)
        mass = CoreMassBuilder('mass', CoreMetaData, GASP)
        aero = CoreAerodynamicsBuilder('aerodynamics', CoreMetaData, FLOPS)
        geom = CoreGeometryBuilder(
            'geometry',
            CoreMetaData,
            code_origin=(FLOPS, GASP),
            code_origin_to_prioritize=GASP,
        )
        energy = CoreEnergyBuilder('energy', CoreMetaData)

        subsystems = [prop, geom, mass, energy, aero]

        self.prob.model.add_subsystem(
            'pre_mission',
            CorePreMission(
                aviary_options=input_options,
                subsystems=subsystems,
                subsystem_options={},
            ),
            promotes_inputs=['*'],
            promotes_outputs=['*'],
        )

        # set defaults for all the vars
        val, units = input_options.get_item(Aircraft.Engine.SCALED_SLS_THRUST)
        self.prob.model.pre_mission.set_input_defaults(
            Aircraft.Engine.SCALED_SLS_THRUST, val=val, units=units
        )

        for key, (val, units) in GASP_input.items():
            try:
                if not CoreMetaData[key]['option']:
                    self.prob.model.set_input_defaults(key, val, units)
            except KeyError:
                continue

        for key, (val, units) in V3_bug_fixed_non_metadata.items():
            self.prob.model.set_input_defaults(key, val=val, units=units)

        self.prob.model.set_input_defaults(Aircraft.Wing.SPAN, val=1.0, units='ft')
        self.prob.model.set_input_defaults(Aircraft.Wing.SLAT_SPAN_RATIO, val=0.9)
        self.prob.model.set_input_defaults(Aircraft.Wing.SLAT_CHORD_RATIO, val=0.15)
        self.prob.model.set_input_defaults(
            Aircraft.Electrical.SYSTEM_MASS_PER_PASSENGER, val=16.0, units='lbm'
        )
        self.prob.model.set_input_defaults(
            Aircraft.Fuselage.SEAT_WIDTH_ECONOMY, val=20.2, units='inch'
        )

        setup_model_options(self.prob, input_options)

        self.prob.setup(check=False, force_alloc_complex=True)

        self.prob.set_solver_print(2)

        # Initial guess for gross mass.
        # We set it to an unconverged value to test convergence.
        self.prob.set_val(Aircraft.Design.GROSS_MASS, val=1000.0)
        # self.prob.set_val(Aircraft.Design.LANDING_TO_TAKEOFF_MASS_RATIO, val=1.0)

        # Set initial values for all variables.
        set_aviary_initial_values(self.prob, input_options)

        # Adjust WETTED_AREA_SCALER such that WETTED_AREA = 4000.0
        self.prob.set_val(Aircraft.Fuselage.WETTED_AREA_SCALER, val=0.86215, units='unitless')
        # Set LargeSingleAisle1FLOPS value
        self.prob.set_val(Aircraft.Design.MAX_MACH, val=0.785, units='unitless')

    def test_GASP_mass_FLOPS_everything_else(self):
        # Note: in geomtry subsystem, both GASP and FLOPS based subsystems are used
        self.prob.run_model()

        # Check the outputs from GASP mass and geometry (FLOPS outputs are not tested)

        tol = 5e-4
        expected_values = {
            'gasp_based_geom.cabin_height': 13.1,
            'gasp_based_geom.cabin_len': 72.09722222222223,
            'gasp_based_geom.nose_height': 8.6,
            Aircraft.Wing.CENTER_CHORD: 17.63,
            Aircraft.Wing.ROOT_CHORD: 16.54,
            Aircraft.Wing.THICKNESS_TO_CHORD_UNWEIGHTED: 0.1397,  # not exact GASP value from the output file, likely due to rounding error
            Aircraft.HorizontalTail.AVERAGE_CHORD: 9.6509873673743,
            Aircraft.VerticalTail.AVERAGE_CHORD: 16.96457870166355,
            Aircraft.Nacelle.AVG_LENGTH: 14.7,
            Aircraft.LandingGear.MAIN_GEAR_MASS: 5561.8720053,
            'loc_MAC_vtail': 0.44959578484694906,
            'isolated_wing_mass': 16194.33217875,
            Aircraft.Propulsion.TOTAL_ENGINE_MASS: 12606,
            Aircraft.Engine.ADDITIONAL_MASS: 1765 / 2,
            'OEM_wingfuel_mass': 79053.91537486,  # modified from GASP value to account for updated crew mass. GASP value is 78843.6
            'fus_mass_full': 102553.78054439,  # modified from GASP value to account for updated crew mass. GASP value is 102408.05695930264
            Aircraft.Fuel.FUEL_SYSTEM_MASS: 1769.14717431,  # modified from GASP value to account for updated crew mass. GASP value is 1757
            Aircraft.Design.STRUCTURE_MASS: 49956.10245134,
            Aircraft.Fuselage.MASS: 18823.58248181,  # modified from GASP value to account for updated crew mass. GASP value is 18814
            'fuel_mass_required': 43053.91537486,  # modified from GASP value to account for updated crew mass. GASP value is 42843.6
            Aircraft.Propulsion.MASS: 16135.98213037,  # modified from GASP value to account for updated crew mass. GASP value is 16127
            'fuel_mass': 43053.91537486,  # modified from GASP value to account for updated crew mass. GASP value is 42844.0
            'fuel_mass_min': 33013.91537486,  # modified from GASP value to account for updated crew mass. GASP value is 32803.6
            Aircraft.Fuel.WING_VOLUME_DESIGN: 860.69539915,  # modified from GASP value to account for updated crew mass. GASP value is 856.4910800459031
            'OEM_fuel_vol': 1580.37522617,  # modified from GASP value to account for updated crew mass. GASP value is 1576.1710061411081
            Mission.OPERATING_MASS: 96346.08462514,  # modified from GASP value to account for updated crew mass. GASP value is 96556.0
            'volume_wingfuel_mass': 57066.3,  # extra_fuel_mass calculated differently in this version, so test for fuel_mass.fuel_and_oem.payload_mass_max_fuel not included
            'max_wingfuel_mass': 57066.3,
            'extra_fuel_volume': 0,  # always zero when no body tank
            'max_extra_fuel_mass': 0,  # always zero when no body tank
        }

        for var_name, expected_val in expected_values.items():
            with self.subTest(var=var_name):
                assert_near_equal(self.prob[var_name], expected_val, tol)

        partial_data = self.prob.check_partials(out_stream=None, method='cs')
        assert_check_partials(partial_data, atol=3e-10, rtol=1e-12)

    def test_code_origin_override(self):
        # Problem in setup is GASP prioritized, so shared inputs for FLOPS will be overridden.

        outs = self.prob.model.pre_mission.list_outputs(
            includes='*gasp*fuselage:wetted_area*', prom_name=True, out_stream=None
        )

        self.assertTrue(
            outs[0][0] == f'geometry.gasp_based_geom.fuselage.size.{Aircraft.Fuselage.WETTED_AREA}'
        )
        self.assertTrue('CODE_ORIGIN_OVERRIDE' not in outs[0][1]['prom_name'])

        outs = self.prob.model.pre_mission.list_outputs(
            includes='*flops*fuselage:wetted_area*', prom_name=True, out_stream=None
        )

        self.assertTrue(
            outs[0][0]
            == f'geometry.flops_based_geom.wetted_area.fus_swet.{Aircraft.Fuselage.WETTED_AREA}'
        )
        self.assertTrue('CODE_ORIGIN_OVERRIDE' in outs[0][1]['prom_name'])

        # Setup FLOPS prioritized problem.

        case_name = 'LargeSingleAisle1FLOPS'

        flops_inputs = get_flops_inputs(case_name)
        # flops_outputs = get_flops_outputs(case_name)

        FLOPS_input = flops_inputs
        GASP_input = V3_bug_fixed_options

        prob = om.Problem()

        aviary_inputs = setup_options(GASP_input, FLOPS_input)

        aviary_inputs.delete(Aircraft.Fuselage.WETTED_AREA)
        engines = [build_engine_deck(aviary_inputs)]
        preprocess_options(aviary_inputs, engine_models=engines)

        prob = om.Problem()
        model = prob.model

        prop = CorePropulsionBuilder('propulsion', CoreMetaData, engines)
        mass = CoreMassBuilder('mass', CoreMetaData, GASP)
        aero = CoreAerodynamicsBuilder('aerodynamics', CoreMetaData, FLOPS)
        geom = CoreGeometryBuilder(
            'geometry',
            CoreMetaData,
            code_origin=(FLOPS, GASP),
            code_origin_to_prioritize=FLOPS,
        )
        energy = CoreEnergyBuilder('energy', CoreMetaData)

        subsystems = [prop, geom, mass, energy, aero]

        model.add_subsystem(
            'pre_mission',
            CorePreMission(
                aviary_options=aviary_inputs,
                subsystems=subsystems,
                subsystem_options={},
            ),
            promotes_inputs=['*'],
            promotes_outputs=['*'],
        )

        val, units = aviary_inputs.get_item(Aircraft.Engine.SCALED_SLS_THRUST)
        prob.model.pre_mission.set_input_defaults(
            Aircraft.Engine.SCALED_SLS_THRUST, val=val, units=units
        )

        for key, (val, units) in GASP_input.items():
            try:
                if not CoreMetaData[key]['option']:
                    prob.model.set_input_defaults(key, val, units)
            except KeyError:
                continue

        for key, (val, units) in V3_bug_fixed_non_metadata.items():
            prob.model.set_input_defaults(key, val=val, units=units)

        setup_model_options(prob, aviary_inputs)

        prob.setup()

        # Problem in setup is FLOPS prioritized, so shared inputs for FLOPS will be overridden.
        outs = prob.model.pre_mission.list_outputs(
            includes='*gasp*fuselage:wetted_area*', prom_name=True, out_stream=None
        )

        self.assertTrue(
            outs[0][0] == f'geometry.gasp_based_geom.fuselage.size.{Aircraft.Fuselage.WETTED_AREA}'
        )
        self.assertTrue('CODE_ORIGIN_OVERRIDE' in outs[0][1]['prom_name'])

        outs = prob.model.pre_mission.list_outputs(
            includes='*flops*fuselage:wetted_area*', prom_name=True, out_stream=None
        )

        self.assertTrue(
            outs[0][0]
            == f'geometry.flops_based_geom.wetted_area.fus_swet.{Aircraft.Fuselage.WETTED_AREA}'
        )
        self.assertTrue('CODE_ORIGIN_OVERRIDE' not in outs[0][1]['prom_name'])


if __name__ == '__main__':
    unittest.main()
    # test = PreMissionTestCase()
    # test.setUp()
    # test.test_GASP_mass_FLOPS_everything_else()
