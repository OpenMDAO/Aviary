import unittest
from copy import deepcopy

import dymos as dm
import openmdao.api as om
from openmdao.core.system import System
from openmdao.utils.assert_utils import assert_near_equal
from openmdao.utils.testing_utils import use_tempdirs

from aviary.core.aviary_problem import AviaryProblem
from aviary.models.external_subsystems.simple_aero.simple_aero_builder import SimpleAeroBuilder
from aviary.subsystems.propulsion.engine_model import EngineModel
from aviary.utils.aviary_values import AviaryValues
from aviary.variable_info.functions import add_aviary_option
from aviary.variable_info.variables import Aircraft, Dynamic


class PreMissionEngine(om.Group):
    def initialize(self):
        add_aviary_option(self, Aircraft.Engine.NUM_ENGINES)

    def setup(self):
        num_engines = self.options[Aircraft.Engine.NUM_ENGINES]

        self.add_subsystem(
            'dummy_comp',
            om.ExecComp(
                'y=n*x**2',
                x={'units': 'm', 'val': 2.0},
                y={'units': 'm**2'},
                n={'val': num_engines, 'units': 'unitless'},
            ),
        )


class PostMissionEngine(om.Group):
    def initialize(self):
        # non-hierarchy variables are globally promoted, so to avoid conflicts with multiengine,
        # the dummy variable "z" is dynamically named based on the engine
        self.options.declare('z_name', types=str, default='z')

    def setup(self):
        z_name = self.options['z_name']
        self.add_subsystem(
            'dummy_comp',
            om.ExecComp(f'{z_name}=3*a', a={'val': 6.0, 'units': 'm**2'}),
            promotes=['*'],
        )


class SimpleEngine(om.ExplicitComponent):
    def initialize(self):
        self.options.declare('num_nodes', types=int)
        # non-hierarchy variables are globablly promoted, so to avoid conflicts with multiengine,
        # the dummy variable "y" is dynamically named based on the engine
        self.options.declare('y_name', types=str, default='y')

    def setup(self):
        nn = self.options['num_nodes']
        # add inputs and outputs to interpolator
        self.add_input(
            Dynamic.Atmosphere.MACH,
            shape=nn,
            units='unitless',
            desc='Current flight Mach number',
        )
        self.add_input(
            Dynamic.Mission.ALTITUDE,
            shape=nn,
            units='ft',
            desc='Current flight altitude',
        )
        self.add_input(
            Dynamic.Vehicle.Propulsion.THROTTLE,
            shape=nn,
            units='unitless',
            desc='Current engine throttle',
        )
        self.add_input(
            'different_throttle',
            shape=nn,
            units='unitless',
            desc='Little bonus throttle for testing',
        )
        self.add_input(self.options['y_name'], units='m**2', desc='Dummy variable for bus testing')

        self.add_output(
            Dynamic.Vehicle.Propulsion.THRUST,
            shape=nn,
            units='lbf',
            desc='Current net thrust produced (scaled)',
        )
        self.add_output(
            Dynamic.Vehicle.Propulsion.FUEL_MASS_FLOW_RATE,
            shape=nn,
            units='lbm/s',
            desc='Current fuel flow rate (scaled)',
        )
        self.add_output(
            Dynamic.Vehicle.Propulsion.ELECTRIC_POWER_IN,
            shape=nn,
            units='W',
            desc='Current electric energy rate (scaled)',
            val=0.0,
        )
        self.add_output(
            Dynamic.Vehicle.Propulsion.NOX_RATE,
            shape=nn,
            units='lbm/s',
            desc='Current NOx emission rate (scaled)',
        )
        self.add_output(
            Dynamic.Vehicle.Propulsion.TEMPERATURE_T4,
            shape=nn,
            units='degR',
            desc='Current turbine exit temperature',
        )

        self.declare_partials('*', '*', method='fd')

    def compute(self, inputs, outputs):
        combined_throttle = (
            inputs[Dynamic.Vehicle.Propulsion.THROTTLE] + inputs['different_throttle']
        )

        # calculate outputs
        outputs[Dynamic.Vehicle.Propulsion.THRUST] = 28000.0 * combined_throttle
        outputs[Dynamic.Vehicle.Propulsion.FUEL_MASS_FLOW_RATE] = 8.0 * combined_throttle
        outputs[Dynamic.Vehicle.Propulsion.NOX_RATE] = 0.08 * combined_throttle  # 1% of fuel flow
        outputs[Dynamic.Vehicle.Propulsion.TEMPERATURE_T4] = 2800.0


class SimpleTestEngine(EngineModel):
    def __init__(self, name='engine', options=None):
        aviary_inputs = AviaryValues()
        super().__init__(name, options=aviary_inputs)

    def build_pre_mission(self, aviary_inputs, subsystem_options=None):
        return PreMissionEngine()

    def build_post_mission(
        self, aviary_inputs, mission_info, subsystem_options, phase_mission_bus_lengths
    ):
        return PostMissionEngine(z_name=f'{self.name}_z')

    def build_mission(self, num_nodes, aviary_inputs, user_options, subsystem_options):
        return SimpleEngine(num_nodes=num_nodes, y_name=f'{self.name}_y')

    def get_controls(self, aviary_inputs=None, user_options=None, subsystem_options=None):
        controls_dict = {
            'different_throttle': {
                'units': 'unitless',
                'lower': 0.0,
                'upper': 0.1,
                'control_type': 'polynomial',
                'order': 3,
            },
        }
        return controls_dict

    def get_pre_mission_bus_variables(self, aviary_inputs, mission_info=None):
        # PropulsionStatic promotes a single engine's outputs straight to the propulsion level
        # (dropping the engine-name prefix), but keeps the prefix when there are multiple engines.
        num_engines = len(aviary_inputs.get_val(Aircraft.Engine.NUM_ENGINES))
        if num_engines > 1:
            source = f'{self.name}.dummy_comp.y'
        else:
            source = 'dummy_comp.y'

        bus_dict = {
            source: {
                'mission_name': f'{self.name}_y',
                'units': 'm**2',
            },
        }
        return bus_dict

    def get_initial_guesses(self, aviary_inputs=None, user_options=None, subsystem_options=None):
        initial_guesses_dict = {
            'different_throttle': {
                'val': 0.05,
                'units': 'unitless',
                'type': 'control',
            }
        }
        return initial_guesses_dict


class NoSolverengine(SimpleTestEngine):
    def needs_mission_solver(self, aviary_inputs, user_options, subsystem_options):
        return False


phase_info = {
    'pre_mission': {
        'include_takeoff': False,
        'optimize_mass': True,
    },
    'cruise': {
        'subsystem_options': {'aerodynamics': {'method': 'computed'}},
        'user_options': {
            'num_segments': 2,
            'order': 3,
            'mach_optimize': False,
            'mach_polynomial_order': 1,
            'mach_initial': (0.72, 'unitless'),
            'mach_final': (0.72, 'unitless'),
            'mach_bounds': ((0.7, 0.74), 'unitless'),
            'altitude_optimize': False,
            'altitude_polynomial_order': 1,
            'altitude_initial': (35000.0, 'ft'),
            'altitude_final': (35000.0, 'ft'),
            'altitude_bounds': ((23000.0, 38000.0), 'ft'),
            'throttle_enforcement': 'boundary_constraint',
            'time_initial': (0.0, 'min'),
            'time_duration_bounds': ((10.0, 30.0), 'min'),
        },
        'initial_guesses': {'time': ([0, 30], 'min')},
    },
    'post_mission': {
        'include_landing': False,
        'target_range': (3500.0, 'nmi'),
    },
}


@use_tempdirs
class CustomEngineTest(unittest.TestCase):
    def test_custom_engine(self):
        prob = AviaryProblem(reports=False)

        # Load aircraft and options data from user
        # Allow for user overrides here
        prob.load_inputs(
            'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv',
            phase_info,
        )

        prob.load_external_subsystems([SimpleTestEngine()])

        prob.check_and_preprocess_inputs()

        prob.build_model()

        prob.add_driver('SLSQP', verbosity=0)

        prob.add_design_variables()

        prob.add_objective('fuel_burned')

        prob.setup()

        prob.final_setup()

        # check that the different throttle initial guess has been set correctly
        initial_guesses = prob.get_val('traj.cruise.controls:different_throttle')[0]
        assert_near_equal(initial_guesses, 0.05)

        # and run mission
        dm.run_problem(prob, run_driver=True, simulate=False, make_plots=False)

        tol = 1.0e-4

        assert_near_equal(prob.get_val('traj.cruise.rhs_all.engine_y'), 8.0, tol)
        assert_near_equal(prob.get_val('propulsion.engine_z'), 18, tol)

    def test_custom_multiengine(self):
        # this test exists because we need a test using engines with options in pre and/or
        # postmission, so we can make sure that the slicing of options works correctly
        prob = AviaryProblem(reports=False)

        # Load aircraft and options data from user
        # Allow for user overrides here
        prob.load_inputs(
            'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv',
            phase_info,
        )

        engine1 = SimpleTestEngine(name='engine1')
        engine2 = SimpleTestEngine(name='engine2')
        prob.load_external_subsystems([engine1, engine2])

        prob.check_and_preprocess_inputs()

        prob.build_model()

        prob.add_driver('SLSQP', verbosity=0)

        prob.add_design_variables()

        prob.add_objective('fuel_burned')

        prob.setup()

        prob.final_setup()

        # check that the different throttle initial guess has been set correctly
        initial_guesses = prob.get_val('traj.cruise.controls:different_throttle')[0]
        assert_near_equal(initial_guesses, 0.05)

        # and run mission
        dm.run_problem(prob, run_driver=True, simulate=False, make_plots=False)

        tol = 1.0e-4

        # outputs that aren't vectors for each engine mean the slicing worked (only recieved a
        # single value for NUM_ENGINES instead of the whole length 2 vector)
        assert_near_equal(prob.get_val('traj.cruise.rhs_all.engine1_y'), 8.0, tol)
        assert_near_equal(prob.get_val('traj.cruise.rhs_all.engine2_y'), 8.0, tol)

        # same check as above, but for the post-mission "z" dummy variable
        assert_near_equal(prob.get_val('propulsion.engine1_z'), 18, tol)
        assert_near_equal(prob.get_val('propulsion.engine2_z'), 18, tol)

    def test_no_solver_loop(self):
        local_phase_info = deepcopy(phase_info)
        local_phase_info['cruise']['user_options']['throttle_enforcement'] = 'control'
        local_phase_info['cruise']['subsystem_options']['aerodynamics'] = {
            'method': 'external',
        }
        prob = AviaryProblem(reports=False)

        prob.load_inputs(
            'validation_cases/validation_data/test_models/aircraft_for_bench_FwFm.csv',
            local_phase_info,
        )

        # Replace both engine and aero with external builders that don't requires solvers.
        prob.load_external_subsystems([NoSolverengine(), SimpleAeroBuilder()])

        prob.check_and_preprocess_inputs()
        prob.build_model()
        prob.add_driver('SLSQP', verbosity=0)
        prob.add_design_variables()
        prob.add_objective('fuel_burned')

        prob.setup()

        prob.final_setup()

        self.assertFalse(hasattr(prob.model.traj.phases.cruise.rhs_all, 'solver_sub'))


if __name__ == '__main__':
    unittest.main()
    # test = TurbopropTest()
    # test.test_turboprop()
