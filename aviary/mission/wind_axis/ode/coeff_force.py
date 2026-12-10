import numpy as np
import openmdao.api as om

from aviary.variable_info.variables import Aircraft, Dynamic


class CoefficientsToForces(om.ExplicitComponent):
    """Convert coefficients of lift and drag to forces."""

    def initialize(self):
        self.options.declare('num_nodes', types=int)

    def setup(self):
        nn = self.options['num_nodes']
        self.add_input(
            Dynamic.Atmosphere.DYNAMIC_PRESSURE,
            val=np.zeros(nn),
            units='lbf/ft**2',
            desc='Dynamic Pressure',
        )
        self.add_input(
            Aircraft.Wing.AREA,
            val=0,
            units='ft**2',
            desc='Wing Area',
        )
        self.add_input(
            'cfx',
            val=np.zeros(nn),
            units='unitless',
            desc='Body x-force coefficient',
        )
        self.add_input(
            'cfz',
            val=np.zeros(nn),
            units='unitless',
            desc='Body z-force coefficient',
        )
        self.add_output(
            Dynamic.Vehicle.F_X_WIND,
            units='lbf',
            val=np.zeros(self.options['num_nodes']),
        )
        self.add_output(
            Dynamic.Vehicle.F_Z_WIND,
            units='lbf',
            val=np.zeros(self.options['num_nodes']),
        )

    def setup_partials(self):
        ar = np.arange(self.options['num_nodes'])
        self.declare_partials(
            Dynamic.Vehicle.F_X_WIND,
            ['cfx', Dynamic.Atmosphere.DYNAMIC_PRESSURE],
            rows=ar,
            cols=ar,
        )
        self.declare_partials(Dynamic.Vehicle.F_X_WIND, Aircraft.Wing.AREA)
        self.declare_partials(
            Dynamic.Vehicle.F_Z_WIND,
            ['cfz', Dynamic.Atmosphere.DYNAMIC_PRESSURE],
            rows=ar,
            cols=ar,
        )
        self.declare_partials(Dynamic.Vehicle.F_Z_WIND, Aircraft.Wing.AREA)

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        q = inputs[Dynamic.Atmosphere.DYNAMIC_PRESSURE]
        S = inputs[Aircraft.Wing.AREA]
        CFx = inputs['cfx']
        CFz = inputs['cfz']

        Fx = CFx * q * S
        Fz = CFz * q * S

        outputs[Dynamic.Vehicle.F_X_WIND] = -Fx
        outputs[Dynamic.Vehicle.F_Z_WIND] = -Fz

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        dynamic_pressure = inputs[Dynamic.Atmosphere.DYNAMIC_PRESSURE]
        wing_area_reference = inputs[Aircraft.Wing.AREA]
        CFx = inputs['cfx']
        CFz = inputs['cfz']
        partials[Dynamic.Vehicle.F_X_WIND, 'cfx'] = -dynamic_pressure * wing_area_reference
        partials[Dynamic.Vehicle.F_X_WIND, Aircraft.Wing.AREA] = -CFx * dynamic_pressure
        partials[Dynamic.Vehicle.F_X_WIND, Dynamic.Atmosphere.DYNAMIC_PRESSURE] = (
            -CFx * wing_area_reference
        )

        partials[Dynamic.Vehicle.F_Z_WIND, 'cfz'] = -dynamic_pressure * wing_area_reference
        partials[Dynamic.Vehicle.F_Z_WIND, Aircraft.Wing.AREA] = -CFz * dynamic_pressure
        partials[Dynamic.Vehicle.F_Z_WIND, Dynamic.Atmosphere.DYNAMIC_PRESSURE] = (
            -CFz * wing_area_reference
        )
