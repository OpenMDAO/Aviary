import unittest

import numpy as np
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials, assert_near_equal
from openmdao.utils.testing_utils import use_tempdirs

from aviary.mission.wind_axis.ode.coeff_force import CoefficientsToForces
from aviary.variable_info.variables import Aircraft, Dynamic


@use_tempdirs
class CoefficientsToForcesTestCase(unittest.TestCase):
    """Test the CoefficientsToForces component."""

    def test_results(self):
        nn = 5

        prob = om.Problem()
        prob.model.add_subsystem(
            'coeff_to_forces', CoefficientsToForces(num_nodes=nn), promotes=['*']
        )

        prob.setup(check=False, force_alloc_complex=True)

        prob.set_val(Dynamic.Atmosphere.DYNAMIC_PRESSURE, np.full(nn, 200.0), units='lbf/ft**2')
        prob.set_val(Aircraft.Wing.AREA, 1200.0, units='ft**2')
        prob.set_val('cfx', np.full(nn, -0.02))
        prob.set_val('cfz', np.full(nn, -0.5))

        prob.run_model()

        q = 200.0
        S = 1200.0
        f_x_expected = -(-0.02 * q * S)
        f_z_expected = -(-0.5 * q * S)

        assert_near_equal(prob.get_val(Dynamic.Vehicle.F_X_WIND, units='lbf')[0], f_x_expected)
        assert_near_equal(prob.get_val(Dynamic.Vehicle.F_Z_WIND, units='lbf')[0], f_z_expected)

        partials = prob.check_partials(method='cs', out_stream=None)
        assert_check_partials(partials, atol=1e-10, rtol=1e-10)


if __name__ == '__main__':
    unittest.main()
