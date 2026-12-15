import unittest

from openmdao.utils.testing_utils import use_tempdirs

from aviary.core.aviary_problem import AviaryProblem
from aviary.models.aircraft.small_configurable_turboprop.design_mission import phase_info
from aviary.subsystems.propulsion.turboprop_model import TurbopropModel
from aviary.utils.process_input_decks import create_vehicle


@use_tempdirs
class PassengerVariantTest(unittest.TestCase):
    def test_design_mission(self):
        prob = AviaryProblem(verbosity=1)

        # load inputs from .csv to build engine
        options, _ = create_vehicle('passenger_variant.csv')

        turboprop = TurbopropModel('turboprop', options=options)

        # load_inputs needs to be updated to accept an already existing aviary options
        prob.load_inputs(options, phase_info)
        prob.load_external_subsystems([turboprop])

        prob.check_and_preprocess_inputs()
        prob.build_model()

        prob.add_driver('SLSQP', max_iter=20, verbosity=1)
        prob.add_design_variables()

        prob.add_objective()
        prob.setup()

        prob.run_aviary_problem()

        self.assertTrue(prob.result.success)


if __name__ == '__main__':
    unittest.main()
