import unittest

import numpy as np
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials, assert_near_equal
from openmdao.utils.testing_utils import use_tempdirs

from aviary.mission.two_dof_wind.ode.kinematics import BodyToWindAxes
from aviary.variable_info.variables import Dynamic


@use_tempdirs
class BodyToWindAxesTestCase(unittest.TestCase):
    """Test the BodyToWindAxes component."""

    def test_results(self):
        nn = 5

        prob = om.Problem()
        prob.model.add_subsystem('kinematics', BodyToWindAxes(num_nodes=nn), promotes=['*'])

        prob.setup(check=False, force_alloc_complex=True)

        drag = np.array([1000.0, 1100.0, 1200.0, 1300.0, 1400.0])
        lift = np.array([13000.0, 14000.0, 15000.0, 16000.0, 17000.0])
        thrust = np.array([4000.0, 4500.0, 5000.0, 5500.0, 6000.0])
        alpha = np.array([0.05, 0.075, 0.1, 0.125, 0.15])

        prob.set_val(Dynamic.Vehicle.DRAG, drag, units='lbf')
        prob.set_val(Dynamic.Vehicle.LIFT, lift, units='lbf')
        prob.set_val(Dynamic.Vehicle.Propulsion.THRUST_TOTAL, thrust, units='lbf')
        prob.set_val(Dynamic.Vehicle.ANGLE_OF_ATTACK, alpha, units='rad')

        prob.run_model()

        f_x_expected = -drag + thrust * np.cos(alpha)
        f_z_expected = -lift - thrust * np.sin(alpha)

        assert_near_equal(prob.get_val(Dynamic.Vehicle.F_X_WIND, units='lbf'), f_x_expected)
        assert_near_equal(prob.get_val(Dynamic.Vehicle.F_Z_WIND, units='lbf'), f_z_expected)

        partials = prob.check_partials(method='cs', out_stream=None)
        assert_check_partials(partials, atol=1e-10, rtol=1e-10)

    def test_sign_convention(self):
        """Pin the documented F_X_WIND/F_Z_WIND sign convention.

        x_w points forward (positive F_X_WIND means net forward force), and z_w
        points down (positive lift gives negative F_Z_WIND).
        """
        nn = 1

        prob = om.Problem()
        prob.model.add_subsystem('kinematics', BodyToWindAxes(num_nodes=nn), promotes=['*'])
        prob.setup(check=False)

        # Thrust-dominated level flight: T * cos(alpha) > D, alpha = 0.
        prob.set_val(Dynamic.Vehicle.DRAG, [1000.0], units='lbf')
        prob.set_val(Dynamic.Vehicle.LIFT, [15000.0], units='lbf')
        prob.set_val(Dynamic.Vehicle.Propulsion.THRUST_TOTAL, [5000.0], units='lbf')
        prob.set_val(Dynamic.Vehicle.ANGLE_OF_ATTACK, [0.0], units='rad')

        prob.run_model()

        self.assertGreater(prob.get_val(Dynamic.Vehicle.F_X_WIND, units='lbf')[0], 0.0)
        # Positive lift must enter F_Z_WIND negatively (down-positive axis).
        self.assertLess(prob.get_val(Dynamic.Vehicle.F_Z_WIND, units='lbf')[0], 0.0)


if __name__ == '__main__':
    unittest.main()
