import unittest

import numpy as np
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials, assert_near_equal
from openmdao.utils.testing_utils import use_tempdirs

from aviary.mission.two_dof_wind.ode.coeff_force import CoefficientsToForces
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

        q = np.array([150.0, 175.0, 200.0, 225.0, 250.0])
        S = 1200.0
        cfx = np.array([-0.01, -0.015, -0.02, -0.025, -0.03])
        cfz = np.array([-0.4, -0.45, -0.5, -0.55, -0.6])

        prob.set_val(Dynamic.Atmosphere.DYNAMIC_PRESSURE, q, units='lbf/ft**2')
        prob.set_val(Aircraft.Wing.AREA, S, units='ft**2')
        prob.set_val('cfx', cfx)
        prob.set_val('cfz', cfz)

        prob.run_model()

        f_x_expected = -(cfx * q * S)
        f_z_expected = -(cfz * q * S)

        assert_near_equal(prob.get_val(Dynamic.Vehicle.F_X_WIND, units='lbf'), f_x_expected)
        assert_near_equal(prob.get_val(Dynamic.Vehicle.F_Z_WIND, units='lbf'), f_z_expected)

        partials = prob.check_partials(method='cs', out_stream=None)
        assert_check_partials(partials, atol=1e-10, rtol=1e-10)

    def test_sign_convention(self):
        """A positive (lift-positive) Net_CFz from the deck must flip to a negative,
        down-positive F_Z_WIND -- the deck and Aviary wind-axis conventions are
        opposite (see class docstring).
        """
        nn = 1

        prob = om.Problem()
        prob.model.add_subsystem(
            'coeff_to_forces', CoefficientsToForces(num_nodes=nn), promotes=['*']
        )
        prob.setup(check=False)

        prob.set_val(Dynamic.Atmosphere.DYNAMIC_PRESSURE, [200.0], units='lbf/ft**2')
        prob.set_val(Aircraft.Wing.AREA, 1200.0, units='ft**2')
        prob.set_val('cfx', [0.0])
        prob.set_val('cfz', [0.5])

        prob.run_model()

        self.assertLess(prob.get_val(Dynamic.Vehicle.F_Z_WIND, units='lbf')[0], 0.0)


if __name__ == '__main__':
    unittest.main()
