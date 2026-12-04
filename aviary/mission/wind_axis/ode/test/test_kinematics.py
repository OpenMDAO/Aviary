import unittest

import numpy as np
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials, assert_near_equal
from openmdao.utils.testing_utils import use_tempdirs

from aviary.mission.wind_axis.ode.kinematics import BodyToWindAxes
from aviary.variable_info.variables import Dynamic


@use_tempdirs
class BodyToWindAxesTestCase(unittest.TestCase):
    """Test the BodyToWindAxes component."""

    def test_results(self):
        nn = 5

        prob = om.Problem()
        prob.model.add_subsystem('kinematics', BodyToWindAxes(num_nodes=nn), promotes=['*'])

        prob.setup(check=False, force_alloc_complex=True)

        prob.set_val(Dynamic.Vehicle.DRAG, np.full(nn, 1200.0), units='lbf')
        prob.set_val(Dynamic.Vehicle.LIFT, np.full(nn, 15000.0), units='lbf')
        prob.set_val(
            Dynamic.Vehicle.Propulsion.THRUST_TOTAL, np.full(nn, 5000.0), units='lbf'
        )
        prob.set_val(Dynamic.Vehicle.ANGLE_OF_ATTACK, np.full(nn, 0.1), units='rad')

        prob.run_model()

        alpha = 0.1
        f_x_expected = -1200.0 + 5000.0 * np.cos(alpha)
        f_z_expected = -15000.0 - 5000.0 * np.sin(alpha)

        assert_near_equal(prob.get_val(Dynamic.Vehicle.F_X_WIND, units='lbf')[0], f_x_expected)
        assert_near_equal(prob.get_val(Dynamic.Vehicle.F_Z_WIND, units='lbf')[0], f_z_expected)

        partials = prob.check_partials(method='cs', out_stream=None)
        assert_check_partials(partials, atol=1e-10, rtol=1e-10)


if __name__ == '__main__':
    unittest.main()
