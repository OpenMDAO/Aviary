import unittest

import numpy as np
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials
from openmdao.utils.testing_utils import use_tempdirs

from aviary.mission.wind_axis.ode.wind_axis_ode import WindAxisODE
from aviary.subsystems.propulsion.utils import build_engine_deck
from aviary.utils.aviary_values import AviaryValues
from aviary.utils.functions import get_path
from aviary.utils.test_utils.default_subsystems import get_default_subsystems
from aviary.variable_info.enums import Verbosity
from aviary.variable_info.functions import setup_model_options
from aviary.variable_info.variables import Aircraft, Dynamic, Settings


@use_tempdirs
class WindAxisODETestCase(unittest.TestCase):
    """Test the wind-axis ODE."""

    def setUp(self):
        self.prob = om.Problem()

        aviary_options = AviaryValues()
        aviary_options.set_val(
            Aircraft.Engine.DATA_FILE, get_path('models/engines/turbofan_23k_1.csv')
        )
        aviary_options.set_val(Aircraft.Engine.REFERENCE_SLS_THRUST, 28690.0, units='lbf')
        aviary_options.set_val(Aircraft.Engine.NUM_ENGINES, np.array([2]))
        aviary_options.set_val(Aircraft.Engine.GLOBAL_THROTTLE, True)
        aviary_options.set_val(Settings.VERBOSITY, Verbosity.QUIET)

        default_mission_subsystems = [
            get_default_subsystems('GASP', [build_engine_deck(aviary_options)])[k]
            for k in ['propulsion', 'aerodynamics']
        ]

        subsystem_options = {
            'aerodynamics': {
                'method': 'tabular_cruise',
                'aero_data': (
                    'models/aircraft/large_single_aisle_1/large_single_aisle_1_aero_free.txt'
                ),
            }
        }

        self.sys = self.prob.model = WindAxisODE(
            num_nodes=2,
            aviary_options=aviary_options,
            subsystems=default_mission_subsystems,
            subsystem_options=subsystem_options,
        )

        setup_model_options(self.prob, aviary_options)

    def test_wind_axis_ode(self):
        self.prob.setup(check=False, force_alloc_complex=True)

        nn = 2
        self.prob.set_val(
            Dynamic.Vehicle.Propulsion.THROTTLE, np.full(nn, 0.8), units='unitless'
        )
        self.prob.set_val(Dynamic.Mission.ALTITUDE, np.array([15000.0, 25000.0]), units='ft')
        self.prob.set_val(Dynamic.Mission.VELOCITY, np.array([450.0, 480.0]), units='kn')
        self.prob.set_val(Dynamic.Vehicle.MASS, np.array([160000.0, 155000.0]), units='lbm')
        self.prob.set_val(Dynamic.Vehicle.ANGLE_OF_ATTACK, np.array([1.0, 2.0]), units='deg')
        self.prob.set_val(
            Dynamic.Mission.FLIGHT_PATH_ANGLE, np.array([0.01, 0.02]), units='rad'
        )

        self.prob.run_model()

        partial_data = self.prob.check_partials(
            out_stream=None, method='cs', excludes=['*params*', '*aero*']
        )
        assert_check_partials(partial_data, atol=1e-8, rtol=1e-8)


if __name__ == '__main__':
    unittest.main()
