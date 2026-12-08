import unittest

import numpy as np
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials, assert_near_equal
from openmdao.utils.testing_utils import use_tempdirs

from aviary.subsystems.atmosphere.atmosphere import Atmosphere
from aviary.subsystems.propulsion.engine_deck import EngineDeck
from aviary.subsystems.propulsion.engine_model import EngineModel
from aviary.subsystems.propulsion.propulsion_mission import PropulsionMission, PropulsionSum
from aviary.subsystems.propulsion.test.test_custom_engine_model import SimpleTestEngine
from aviary.subsystems.propulsion.turboprop_model import TurbopropModel
from aviary.subsystems.propulsion.utils import build_engine_deck
from aviary.utils.aviary_values import AviaryValues
from aviary.utils.functions import get_path
from aviary.utils.preprocessors import preprocess_propulsion
from aviary.validation_cases.validation_tests import get_flops_inputs
from aviary.variable_info.enums import FuelType, SpeedType
from aviary.variable_info.functions import setup_model_options
from aviary.variable_info.variables import Aircraft, Dynamic, Mission, Settings


@use_tempdirs
class PropulsionMissionTest(unittest.TestCase):
    def setUp(self):
        self.prob = om.Problem()
        self.options = AviaryValues()
        self.options.set_val(Settings.VERBOSITY, 0)

    def test_case_1(self):
        # 'clean' test using GASP-derived engine deck
        nn = 20

        filename = get_path('models/engines/turbofan_24k_1.csv')

        options = self.options
        options.set_val(Aircraft.Engine.DATA_FILE, filename)
        options.set_val(Aircraft.Engine.GLOBAL_THROTTLE, True)
        options.set_val(Aircraft.Engine.NUM_ENGINES, 2)
        options.set_val(Aircraft.Engine.SUBSONIC_FUEL_FLOW_SCALER, 1.0)
        options.set_val(Aircraft.Engine.SUPERSONIC_FUEL_FLOW_SCALER, 1.0)
        options.set_val(Aircraft.Engine.FUEL_FLOW_SCALER_CONSTANT_TERM, 0.0)
        options.set_val(Aircraft.Engine.FUEL_FLOW_SCALER_LINEAR_TERM, 0.0)
        options.set_val(Aircraft.Engine.CONSTANT_FUEL_MASS_CONSUMPTION, 0.0, units='lbm/h')
        options.set_val(Aircraft.Engine.SCALE_FACTOR, 0.5)
        options.set_val(Aircraft.Engine.IGNORE_NEGATIVE_THRUST, False)
        options.set_val(Aircraft.Fuel.TYPE, [FuelType.JET_A])

        engine = EngineDeck(options=options)
        preprocess_propulsion(options, [engine])

        IVC = om.IndepVarComp(Dynamic.Atmosphere.MACH, np.linspace(0, 0.8, nn), units='unitless')
        IVC.add_output(Dynamic.Mission.ALTITUDE, np.linspace(0, 40000, nn), units='ft')
        IVC.add_output(
            Dynamic.Vehicle.Propulsion.THROTTLE,
            np.linspace(1, 0.7, nn),
            units='unitless',
        )
        self.prob.model.add_subsystem('IVC', IVC, promotes=['*'])

        self.prob.model.add_subsystem(
            'propulsion',
            PropulsionMission(
                num_nodes=nn, aviary_options=options, user_options={}, engine_models=[engine]
            ),
            promotes=['*'],
        )

        setup_model_options(self.prob, options)

        self.prob.setup(force_alloc_complex=True)
        self.prob.set_val(
            Aircraft.Engine.SCALE_FACTOR,
            options.get_val(Aircraft.Engine.SCALE_FACTOR),
            units='unitless',
        )

        self.prob.run_model()

        expected_values = {
            Dynamic.Vehicle.Propulsion.THRUST_TOTAL: (
                np.array(
                    [
                        26561.59369395,
                        24186.86894359,
                        21938.27488056,
                        19715.05735655,
                        17506.16718894,
                        15460.34459449,
                        13780.48894973,
                        12280.8193203,
                        10975.41682925,
                        9457.56468145,
                        7995.21902953,
                        7398.69940308,
                        7148.11078578,
                        6431.41457704,
                        5775.06520451,
                        5165.40974506,
                        4583.11663348,
                        3991.15103423,
                        3339.07858092,
                        2733.73087418,
                    ]
                ),
                'lbf',
            ),
            Dynamic.Vehicle.Propulsion.FUEL_MASS_FLOW_RATE_NEGATIVE_TOTAL: (
                np.array(
                    [
                        -9805.42086121,
                        -9376.99211634,
                        -8921.91042284,
                        -8356.51352557,
                        -7682.55712206,
                        -7009.18200248,
                        -6464.18470963,
                        -5957.38829603,
                        -5469.13288712,
                        -5631.84249269,
                        -5803.71581845,
                        -4980.54362214,
                        -3987.15424618,
                        -3662.60468503,
                        -3381.50024325,
                        -3106.91206247,
                        -2840.57718071,
                        -2548.39611474,
                        -2229.66524081,
                        -1926.55201259,
                    ]
                ),
                'lbm/h',
            ),
        }

        for var_name, (expected, units) in expected_values.items():
            with self.subTest(var=var_name):
                actual = self.prob.get_val(var_name, units=units).ravel()
                assert_near_equal(actual, expected, tolerance=1e-10)

        partial_data = self.prob.check_partials(out_stream=None, method='cs')
        assert_check_partials(partial_data, atol=1e-10, rtol=1e-10)

    def test_propulsion_sum(self):
        nn = 2
        engine_models = [EngineModel(name='engine1'), EngineModel(name='engine2')]
        options = {
            Aircraft.Engine.NUM_ENGINES: np.array([3, 2]),
            Aircraft.Fuel.TYPE: [FuelType.JET_A],
            'engine_models': engine_models,
        }
        self.prob.model = om.Group()
        self.prob.model.add_subsystem(
            'propsum', PropulsionSum(num_nodes=nn, **options), promotes=['*']
        )

        self.prob.setup(force_alloc_complex=True)

        self.prob.set_val(
            Dynamic.Vehicle.Propulsion.THRUST, np.array([[500.4, 423.001], [325, 6780]])
        )
        self.prob.set_val(
            Dynamic.Vehicle.Propulsion.THRUST_MAX,
            np.array([[602.11, 3554], [100, 9000]]),
        )
        self.prob.set_val(
            Dynamic.Vehicle.Propulsion.FUEL_MASS_FLOW_RATE,
            np.array([[-123, 221.44], [765.2, 1]]),
        )
        self.prob.set_val(
            Dynamic.Vehicle.Propulsion.ELECTRIC_POWER_IN, np.array([[3.01, -12], [484.2, 8123]])
        )
        self.prob.set_val(
            Dynamic.Vehicle.Propulsion.NOX_RATE, np.array([[322, 4610], [1.54, 2.844]])
        )

        self.prob.run_model()

        expected_values = {
            Dynamic.Vehicle.Propulsion.THRUST_TOTAL: (np.array([2347.202, 14535]), 'lbf'),
            Dynamic.Vehicle.Propulsion.THRUST_MAX_TOTAL: (np.array([8914.33, 18300]), 'lbf'),
            Dynamic.Vehicle.Propulsion.FUEL_MASS_FLOW_RATE_NEGATIVE_TOTAL: (
                np.array([-73.88, -2297.6]),
                'lbm/h',
            ),
            Dynamic.Vehicle.Propulsion.ELECTRIC_POWER_IN_TOTAL: (
                np.array([-14.97, 17698.6]),
                'kW',
            ),
            Dynamic.Vehicle.Propulsion.NOX_RATE_TOTAL: (np.array([10186, 10.308]), 'lbm/h'),
        }

        for var_name, (expected, units) in expected_values.items():
            with self.subTest(var=var_name):
                actual = self.prob.get_val(var_name, units=units).ravel()
                assert_near_equal(actual, expected, tolerance=1e-12)

        partial_data = self.prob.check_partials(out_stream=None, method='cs')
        assert_check_partials(partial_data, atol=1e-10, rtol=1e-10)

    def test_case_multiengine(self):
        # takes the large single aisle 2 test case and add a second set of engines to test summation
        nn = 20

        options = get_flops_inputs('LargeSingleAisle2FLOPS')
        options.set_val(Settings.VERBOSITY, 0)
        options.set_val(Aircraft.Engine.GLOBAL_THROTTLE, True)
        options.set_val(Aircraft.Fuel.TYPE, [FuelType.JET_A])

        engine = build_engine_deck(options)
        engine2 = build_engine_deck(options)
        engine2.name = 'engine2'
        engine_models = [engine, engine2]
        preprocess_propulsion(options, engine_models=engine_models)

        model = self.prob.model

        model.add_subsystem(
            Dynamic.Atmosphere.MACH,
            om.IndepVarComp(Dynamic.Atmosphere.MACH, np.linspace(0, 0.85, nn), units='unitless'),
            promotes=['*'],
        )

        model.add_subsystem(
            Dynamic.Mission.ALTITUDE,
            om.IndepVarComp(Dynamic.Mission.ALTITUDE, np.linspace(0, 40000, nn), units='ft'),
            promotes=['*'],
        )
        throttle = np.linspace(1.0, 0.6, nn)
        model.add_subsystem(
            Dynamic.Vehicle.Propulsion.THROTTLE,
            om.IndepVarComp(
                Dynamic.Vehicle.Propulsion.THROTTLE,
                np.vstack((throttle, throttle)).transpose(),
                units='unitless',
            ),
            promotes=['*'],
        )

        prop = PropulsionMission(
            num_nodes=nn,
            aviary_options=options,
            user_options={},
            engine_models=engine_models,
        )
        model.add_subsystem('propulsion', prop, promotes=['*'])

        setup_model_options(self.prob, options, engine_models=engine_models)

        self.prob.setup(force_alloc_complex=True)
        self.prob.set_val(Aircraft.Engine.SCALE_FACTOR, [0.975, 0.975], units='unitless')

        self.prob.run_model()

        # block auto-formatting of tables
        # fmt: off
        expected_values = {
            Dynamic.Vehicle.Propulsion.THRUST_TOTAL: (
                np.array(
                    [
                        103590.21540641, 92900.83040046, 82825.70799328, 73005.10411666, 63489.74235503,
                        55210.75770546, 48313.84938232, 42275.86826606, 36870.28719096, 29717.82022574,
                        26272.78176894, 24682.2638022, 22044.68474877, 19221.64939296, 16753.74585058,
                        14404.83725986, 12273.31369208, 10143.03504195, 7869.72781898, 5794.48172967
                    ]
                ),
                'lbf',
            ),
            Dynamic.Vehicle.Propulsion.FUEL_MASS_FLOW_RATE_NEGATIVE_TOTAL: (
                np.array(
                    [
                        -38241.14135872, -36079.34764117, -33777.26289895, -31056.78302442, -28036.07645153,
                        -25278.09940003, -22901.48613868, -20748.0936975, -19058.14550597, -19973.09349768,
                        -17702.71563899, -14371.77422339, -12584.74775338, -11320.39115751, -10191.86597545,
                        -9099.77210032, -8101.06611515, -7070.33673028, -5965.98165626, -4915.97493174
                    ]
                ),
                'lbm/h',
            ),
            Dynamic.Vehicle.Propulsion.NOX_RATE_TOTAL: (
                np.array(
                    [
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    ]
                ),
                'lbm/h',
            ),
        }
        # fmt: on

        for var_name, (expected, units) in expected_values.items():
            with self.subTest(var=var_name):
                actual = self.prob.get_val(var_name, units=units).ravel()
                tol = 1e-9 if var_name == Dynamic.Vehicle.Propulsion.NOX_RATE_TOTAL else 1e-10
                assert_near_equal(actual, expected, tolerance=tol)

        partial_data = self.prob.check_partials(out_stream=None, method='cs')
        assert_check_partials(partial_data, atol=1e-10, rtol=1e-10)

    def test_case_no_max_thrust(self):
        # replaces the engine model with a fake one that does not compute maximum thrust
        nn = 5

        options = get_flops_inputs('LargeSingleAisle2FLOPS')
        options.set_val(Settings.VERBOSITY, 0)
        options.set_val(Aircraft.Fuel.TYPE, [FuelType.JET_A])

        engine = SimpleTestEngine()
        preprocess_propulsion(options, engine_models=[engine])

        model = self.prob.model

        model.add_subsystem(
            Dynamic.Atmosphere.MACH,
            om.IndepVarComp(Dynamic.Atmosphere.MACH, np.linspace(0, 0.85, nn), units='unitless'),
            promotes=['*'],
        )

        model.add_subsystem(
            Dynamic.Mission.ALTITUDE,
            om.IndepVarComp(Dynamic.Mission.ALTITUDE, np.linspace(0, 40000, nn), units='ft'),
            promotes=['*'],
        )

        model.add_subsystem(
            Dynamic.Vehicle.Propulsion.THROTTLE,
            om.IndepVarComp(
                Dynamic.Vehicle.Propulsion.THROTTLE,
                np.linspace(1.0, 0.6, nn),
                units='unitless',
            ),
            promotes=['*'],
        )

        prop = PropulsionMission(
            num_nodes=nn,
            aviary_options=options,
            user_options={},
            engine_models=[engine],
        )
        model.add_subsystem('propulsion', prop, promotes=['*'])

        setup_model_options(self.prob, options, engine_models=[engine])

        self.prob.setup(force_alloc_complex=True)

        self.prob.run_model()

        expected_values = {
            Dynamic.Vehicle.Propulsion.THRUST_TOTAL: (
                np.array([112000, 106400, 100800, 95200, 89600]),
                'lbf',
            ),
            Dynamic.Vehicle.Propulsion.THRUST_MAX_TOTAL: (
                np.array([112000, 112000, 112000, 112000, 112000]),
                'lbf',
            ),
        }

        for var_name, (expected, units) in expected_values.items():
            with self.subTest(var=var_name):
                actual = self.prob.get_val(var_name, units=units)
                assert_near_equal(actual, expected, tolerance=1e-10)

    def test_case_no_max_thrust_multiengine(self):
        # Takes the multiengine test case and replaces an engine with one that does not compute max
        # thrust
        nn = 5

        options = get_flops_inputs('LargeSingleAisle2FLOPS')
        options.set_val(Settings.VERBOSITY, 0)
        options.set_val(Aircraft.Engine.GLOBAL_THROTTLE, True)
        options.set_val(Aircraft.Fuel.TYPE, [FuelType.JET_A])

        engine = build_engine_deck(options)

        engine2 = SimpleTestEngine()
        engine2.name = 'engine2'
        engine_models = [engine, engine2]
        preprocess_propulsion(options, engine_models=engine_models)

        model = self.prob.model

        model.add_subsystem(
            Dynamic.Atmosphere.MACH,
            om.IndepVarComp(Dynamic.Atmosphere.MACH, np.linspace(0, 0.85, nn), units='unitless'),
            promotes=['*'],
        )

        model.add_subsystem(
            Dynamic.Mission.ALTITUDE,
            om.IndepVarComp(Dynamic.Mission.ALTITUDE, np.linspace(0, 40000, nn), units='ft'),
            promotes=['*'],
        )
        throttle = np.linspace(1.0, 0.6, nn)
        model.add_subsystem(
            Dynamic.Vehicle.Propulsion.THROTTLE,
            om.IndepVarComp(
                Dynamic.Vehicle.Propulsion.THROTTLE,
                np.vstack((throttle, throttle)).transpose(),
                units='unitless',
            ),
            promotes=['*'],
        )

        prop = PropulsionMission(
            num_nodes=nn,
            aviary_options=options,
            user_options={},
            engine_models=engine_models,
        )
        model.add_subsystem('propulsion', prop, promotes=['*'])

        setup_model_options(self.prob, options, engine_models=engine_models)

        self.prob.setup(force_alloc_complex=True)
        self.prob.set_val(Aircraft.Engine.SCALE_FACTOR, [0.975, 0.975], units='unitless')

        self.prob.run_model()

        expected_values = {
            Dynamic.Vehicle.Propulsion.THRUST_TOTAL: (
                np.array(
                    [
                        163795.1077032,
                        134938.67800773,
                        114682.20467434,
                        103278.10820403,
                        92497.24086484,
                    ]
                ),
                'lbf',
            ),
            Dynamic.Vehicle.Propulsion.THRUST_MAX_TOTAL: (
                np.array(
                    [
                        163795.1077032,
                        147448.88753979,
                        134863.25377679,
                        128217.19584678,
                        122659.15299758,
                    ]
                ),
                'lbf',
            ),
        }

        for var_name, (expected, units) in expected_values.items():
            with self.subTest(var=var_name):
                actual = self.prob.get_val(var_name, units=units)
                assert_near_equal(actual, expected, tolerance=1e-10)

    def test_case_no_max_thrust_turboprop(self):
        # replaces the engine with a turboprop
        nn = 5

        options = get_flops_inputs('LargeSingleAisle2FLOPS')
        options.set_val(Settings.VERBOSITY, 0)
        options.set_val(Aircraft.Fuel.TYPE, [FuelType.JET_A])

        options.set_val(Aircraft.Engine.FIXED_RPM, 1455.13090827, units='rpm')
        options.set_val(
            Aircraft.Engine.Propeller.COMPUTE_INSTALLATION_LOSS,
            val=True,
            units='unitless',
        )
        options.set_val(Mission.SEA_LEVEL_DENSITY, 0.0023769, units='slug/ft**3')
        options.set_val(Aircraft.Engine.Propeller.NUM_BLADES, val=4, units='unitless')

        # turboprop using turboshaft engine deck and hamilton standard propeller model
        engine = TurbopropModel(options=options, shaft_power_model=None, propeller_model=None)
        preprocess_propulsion(options, [engine])
        preprocess_propulsion(options, engine_models=[engine])

        model = self.prob.model

        model.add_subsystem(
            Dynamic.Atmosphere.MACH,
            om.IndepVarComp(Dynamic.Atmosphere.MACH, np.linspace(0, 0.55, nn), units='unitless'),
            promotes=['*'],
        )

        model.add_subsystem(
            Dynamic.Mission.ALTITUDE,
            om.IndepVarComp(Dynamic.Mission.ALTITUDE, np.linspace(0, 20000, nn), units='ft'),
            promotes=['*'],
        )

        model.add_subsystem(
            'atmosphere', Atmosphere(num_nodes=nn, input_speed_type=SpeedType.MACH), promotes=['*']
        )

        model.add_subsystem(
            Dynamic.Vehicle.Propulsion.THROTTLE,
            om.IndepVarComp(
                Dynamic.Vehicle.Propulsion.THROTTLE,
                np.linspace(1.0, 0.6, nn),
                units='unitless',
            ),
            promotes=['*'],
        )

        prop = PropulsionMission(
            num_nodes=nn,
            aviary_options=options,
            user_options={},
            engine_models=[engine],
        )
        model.add_subsystem('propulsion', prop, promotes=['*'])

        setup_model_options(self.prob, options, engine_models=[engine])

        self.prob.setup(force_alloc_complex=True)

        self.prob.set_val(Aircraft.Engine.Propeller.DIAMETER, 10.5, units='ft')
        self.prob.set_val(Aircraft.Engine.Propeller.ACTIVITY_FACTOR, 114.0, units='unitless')
        self.prob.set_val(
            Aircraft.Engine.Propeller.INTEGRATED_LIFT_COEFFICIENT, 0.5, units='unitless'
        )
        self.prob.set_val(Aircraft.Engine.Propeller.TIP_SPEED_MAX, 800, units='ft/s')

        self.prob.run_model()

        expected_values = {
            Dynamic.Vehicle.Propulsion.THRUST_TOTAL: (
                np.array(
                    [42629.8926234, 34593.95597499, 20003.65216215, 12039.90789131, 8385.527778477]
                ),
                'lbf',
            ),
            Dynamic.Vehicle.Propulsion.THRUST_MAX_TOTAL: (
                np.array([42629.8926234, 41028.55584259, 29561.74, 22590.025, 20411.435]),
                'lbf',
            ),
        }

        for var_name, (expected, units) in expected_values.items():
            with self.subTest(var=var_name):
                actual = self.prob.get_val(var_name, units=units)
                assert_near_equal(actual, expected, tolerance=1e-10)


if __name__ == '__main__':
    unittest.main()
    # test = PropulsionMissionTest()
    # test.setUp()
    # test.test_case_no_max_thrust_turboprop()
