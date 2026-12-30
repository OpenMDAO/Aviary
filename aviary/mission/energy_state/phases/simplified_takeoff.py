import openmdao.api as om

from aviary.subsystems.atmosphere.atmosphere import Atmosphere
from aviary.utils.utils import mass_to_force_english, mass_to_force_english_derivative
from aviary.variable_info.functions import add_aviary_input, add_aviary_option, add_aviary_output
from aviary.variable_info.variables import Aircraft, Dynamic, Mission


class StallSpeed(om.ExplicitComponent):
    """
    Calculates the stall speed of the aircraft using
    v_stall = (2 * weight / (density * planform_area * Cl_max)) ** 0.5.
    """

    def initialize(self):
        add_aviary_option(self, Mission.GRAVITY, units='m/s**2')

    def setup(self):
        """Setup the inputs and output to calculate the stall speed of the aircraft."""
        self.add_input('mass', val=70000, units='kg', desc='current mass of the aircraft')

        add_aviary_input(self, Dynamic.Atmosphere.DENSITY, units='kg/m**3')

        add_aviary_input(self, Aircraft.Wing.AREA, units='m**2')

        self.add_input('Cl_max', val=2, units='unitless', desc='maximum lift coefficient')

        self.add_output('v_stall', val=0.1, units='m/s', desc='stall velocity')

        self.declare_partials(
            'v_stall', ['mass', Dynamic.Atmosphere.DENSITY, Aircraft.Wing.AREA, 'Cl_max']
        )

    def compute(self, inputs, outputs):
        gravity = self.options[Mission.GRAVITY]

        weight = inputs['mass'] * gravity[0]

        rho = inputs[Dynamic.Atmosphere.DENSITY]
        S = inputs[Aircraft.Wing.AREA]
        Cl_max = inputs['Cl_max']

        v_stall = (2 * weight / (rho * S * Cl_max)) ** 0.5

        outputs['v_stall'] = v_stall

    def compute_partials(self, inputs, J):
        gravity = self.options[Mission.GRAVITY][0]

        weight = inputs['mass'] * gravity
        rho = inputs[Dynamic.Atmosphere.DENSITY]
        S = inputs[Aircraft.Wing.AREA]
        Cl_max = inputs['Cl_max']

        rad = 2 * weight / (rho * S * Cl_max)

        J['v_stall', 'mass'] = 0.5 * rad ** (-0.5) * 2 * gravity / (rho * S * Cl_max)
        J['v_stall', Dynamic.Atmosphere.DENSITY] = (
            0.5 * rad ** (-0.5) * (-2 * weight) / (rho**2 * S * Cl_max)
        )
        J['v_stall', Aircraft.Wing.AREA] = (
            0.5 * rad ** (-0.5) * (-2 * weight) / (rho * S**2 * Cl_max)
        )
        J['v_stall', 'Cl_max'] = 0.5 * rad ** (-0.5) * (-2 * weight) / (rho * S * Cl_max**2)


class FinalTakeoffConditions(om.ExplicitComponent):
    """
    Calculate the final takeoff condition including ground distance, final velocity,
    final mass, and final altitude.
    """

    def initialize(self):
        add_aviary_option(self, Mission.SEA_LEVEL_DENSITY, units='kg/m**3')
        add_aviary_option(self, Mission.GRAVITY)
        add_aviary_option(self, Aircraft.Fuel.TYPE)

    def setup(self):
        self.add_input(
            'v_stall',
            val=0.1,
            units='m/s',
            desc='stall speed of the aircraft',
        )

        self.add_input(
            'mass',
            val=150_000,
            units='lbm',
            desc='mass of the aircraft',
        )

        num_fuel_types = len(self.options[Aircraft.Fuel.TYPE])
        add_aviary_input(self, Mission.Takeoff.FUEL_MASS, shape=num_fuel_types)

        add_aviary_input(
            self,
            Dynamic.Atmosphere.DENSITY,
            units='kg/m**3',
        )

        add_aviary_input(self, Aircraft.Wing.AREA)
        add_aviary_input(self, Mission.Takeoff.LIFT_COEFFICIENT_MAX)
        add_aviary_input(self, Aircraft.Propulsion.TOTAL_SCALED_SLS_THRUST)
        add_aviary_input(self, Mission.Takeoff.LIFT_OVER_DRAG)
        add_aviary_input(self, Mission.Takeoff.CLIMBOUT_THRUST_FRACTION)

        add_aviary_output(self, Mission.Takeoff.GROUND_DISTANCE)
        add_aviary_output(self, Mission.Takeoff.FINAL_VELOCITY, units='m/s')
        add_aviary_output(self, Mission.Takeoff.FINAL_MASS)
        add_aviary_output(self, Mission.Takeoff.FINAL_ALTITUDE)

    def setup_partials(self):
        self.declare_partials(
            Mission.Takeoff.FINAL_VELOCITY,
            'v_stall',
            val=1.2309,
        )
        self.declare_partials(
            Mission.Takeoff.GROUND_DISTANCE,
            [
                'mass',
                Dynamic.Atmosphere.DENSITY,
                Aircraft.Wing.AREA,
                Mission.Takeoff.LIFT_COEFFICIENT_MAX,
                Aircraft.Propulsion.TOTAL_SCALED_SLS_THRUST,
                Mission.Takeoff.CLIMBOUT_THRUST_FRACTION,
                Mission.Takeoff.LIFT_OVER_DRAG,
            ],
        )
        self.declare_partials(
            Mission.Takeoff.FINAL_MASS,
            'mass',
            val=1.0,
        )
        self.declare_partials(
            Mission.Takeoff.FINAL_MASS,
            Mission.Takeoff.FUEL_MASS,
            val=-1.0,
        )

    def compute(self, inputs, outputs):
        rho_SL = self.options[Mission.SEA_LEVEL_DENSITY][0]
        gravity = self.options[Mission.GRAVITY]

        v_stall = inputs['v_stall']
        gross_mass = inputs['mass']
        ramp_weight = mass_to_force_english(mass=(gross_mass, 'lbm'), gravity=gravity)
        rho = inputs[Dynamic.Atmosphere.DENSITY]
        S = inputs[Aircraft.Wing.AREA]
        Cl_max = inputs[Mission.Takeoff.LIFT_COEFFICIENT_MAX]
        thrust = inputs[Aircraft.Propulsion.TOTAL_SCALED_SLS_THRUST]
        climbout_thrust = thrust * inputs[Mission.Takeoff.CLIMBOUT_THRUST_FRACTION]
        L_over_D = inputs[Mission.Takeoff.LIFT_OVER_DRAG]
        rho_ratio = rho / rho_SL

        # note: this is different from the paper, not entirely clear why other than rho
        # itself can be eliminated
        rolling_distance = (
            17.0
            * ramp_weight
            / (S * Cl_max * (thrust / ramp_weight - (0.20 + 0.00550 * ramp_weight / S) / L_over_D))
        )

        rotation_distance = 140.0 * (ramp_weight / (S * Cl_max * rho_ratio)) ** 0.5

        # The calculation below has been modified from the original FLOPS calculation that used one
        # engine inoperative thrust to calculate the climbout distance. The climbout thrust fraction is now used.
        # For a 2 engine aircraft setting thrust fraction = 0.5 results in equivalent behavior to FLOPS.
        climbout_distance = (
            140.0
            * (ramp_weight / S) ** 0.5
            / (1.0 + climbout_thrust / ramp_weight - 0.90 / L_over_D)
        )

        # The FLOPS methodology does not calculate V2. However, it assumes CL @ V2 = 0.66 * CL_max.
        # Therefore, V2 = V_stall / sqrt(0.66).
        V2 = v_stall * 1.2309

        outputs[Mission.Takeoff.GROUND_DISTANCE] = (
            rolling_distance + rotation_distance + climbout_distance
        )
        outputs[Mission.Takeoff.FINAL_VELOCITY] = V2
        outputs[Mission.Takeoff.FINAL_MASS] = gross_mass - sum(inputs[Mission.Takeoff.FUEL_MASS])
        outputs[Mission.Takeoff.FINAL_ALTITUDE] = 35

    def compute_partials(self, inputs, J):
        rho_SL = self.options[Mission.SEA_LEVEL_DENSITY][0]
        gravity = self.options[Mission.GRAVITY]

        dforce_dmass = mass_to_force_english_derivative(gravity)

        ramp_weight = mass_to_force_english(mass=(inputs['mass'], 'lbm'), gravity=gravity)
        rho = inputs[Dynamic.Atmosphere.DENSITY]
        S = inputs[Aircraft.Wing.AREA]
        Cl_max = inputs[Mission.Takeoff.LIFT_COEFFICIENT_MAX]
        thrust = inputs[Aircraft.Propulsion.TOTAL_SCALED_SLS_THRUST]
        thrust_fraction = inputs[Mission.Takeoff.CLIMBOUT_THRUST_FRACTION]
        climbout_thrust = thrust * thrust_fraction
        L_over_D = inputs[Mission.Takeoff.LIFT_OVER_DRAG]
        rho_ratio = rho / rho_SL

        den_RD = S * Cl_max * (thrust / ramp_weight - (0.20 + 0.00550 * ramp_weight / S) / L_over_D)
        rad_Rot = ramp_weight / (S * Cl_max * rho_ratio)
        den_Cout = 1.0 + climbout_thrust / ramp_weight - 0.90 / L_over_D

        dRD_dM = (
            17 / den_RD
            - 17
            * ramp_weight
            / den_RD**2
            * S
            * Cl_max
            * (-thrust / ramp_weight**2 - (0.00550 / S) / L_over_D)
        ) * dforce_dmass
        dRD_dS = (
            den_RD * 0
            - 17
            * ramp_weight
            * (
                Cl_max * (thrust / ramp_weight - (0.2 + 0.0055 * ramp_weight / S) / L_over_D)
                + S * Cl_max * (0.0055 * ramp_weight / S**2 / L_over_D)
            )
        ) / den_RD**2
        dRD_dClMax = (
            -17
            * ramp_weight
            / den_RD**2
            * (S * (thrust / ramp_weight - (0.20 + 0.00550 * ramp_weight / S) / L_over_D))
        )
        dRD_dThrust = (
            -17
            * ramp_weight
            / (S * Cl_max * (thrust / ramp_weight - (0.2 + 0.0055 * ramp_weight / S) / L_over_D))
            ** 2
            * S
            * Cl_max
            / ramp_weight
        )
        dRD_dLoD = (
            -17
            * ramp_weight
            / (S * Cl_max * (thrust / ramp_weight - (0.2 + 0.0055 * ramp_weight / S) / L_over_D))
            ** 2
            * S
            * Cl_max
            * (0.2 + 0.0055 * ramp_weight / S)
            / L_over_D**2
        )
        dRD_dRho = 0

        dRot_dM = 140 * 0.5 * rad_Rot ** (-0.5) / (S * Cl_max * rho_ratio) * dforce_dmass
        dRot_dS = 140 * 0.5 * rad_Rot ** (-0.5) * (-ramp_weight / (S**2 * Cl_max * rho_ratio))
        dRot_dClMax = 140 * 0.5 * rad_Rot ** (-0.5) * (-ramp_weight / (S * Cl_max**2 * rho_ratio))
        dRot_dThrust = 0
        dRot_dLoD = 0
        dRot_dRho = 140 * 0.5 * rad_Rot ** (-0.5) * (-ramp_weight / (S * Cl_max * rho**2 / rho_SL))

        dCout_dM = (
            140 * 0.5 * (ramp_weight / S) ** (-0.5) / S / den_Cout
            - 140 * (ramp_weight / S) ** 0.5 / (den_Cout) ** 2 * (-climbout_thrust / ramp_weight**2)
        ) * dforce_dmass
        dCout_dS = 140 * 0.5 * (ramp_weight / S) ** (-0.5) * (-ramp_weight) / S**2 / den_Cout
        dCout_dClMax = 0
        dCout_dThrust = (
            -140 * (ramp_weight / S) ** 0.5 / den_Cout**2 * (thrust_fraction / ramp_weight)
        )
        dCout_dThrustFrac = -140.0 * (ramp_weight / S) ** 0.5 / den_Cout**2 * (thrust / ramp_weight)
        dCout_dLoD = -140 * (ramp_weight / S) ** 0.5 / den_Cout**2 * 0.9 / L_over_D**2
        dCout_dRho = 0

        J[Mission.Takeoff.GROUND_DISTANCE, 'mass'] = dRD_dM + dRot_dM + dCout_dM
        J[Mission.Takeoff.GROUND_DISTANCE, Dynamic.Atmosphere.DENSITY] = (
            dRD_dRho + dRot_dRho + dCout_dRho
        )
        J[Mission.Takeoff.GROUND_DISTANCE, Aircraft.Wing.AREA] = dRD_dS + dRot_dS + dCout_dS
        J[Mission.Takeoff.GROUND_DISTANCE, Mission.Takeoff.LIFT_COEFFICIENT_MAX] = (
            dRD_dClMax + dRot_dClMax + dCout_dClMax
        )
        J[Mission.Takeoff.GROUND_DISTANCE, Aircraft.Propulsion.TOTAL_SCALED_SLS_THRUST] = (
            dRD_dThrust + dRot_dThrust + dCout_dThrust
        )
        J[Mission.Takeoff.GROUND_DISTANCE, Mission.Takeoff.CLIMBOUT_THRUST_FRACTION] = (
            0 + 0 + dCout_dThrustFrac
        )
        J[Mission.Takeoff.GROUND_DISTANCE, Mission.Takeoff.LIFT_OVER_DRAG] = (
            dRD_dLoD + dRot_dLoD + dCout_dLoD
        )


class TakeoffGroup(om.Group):
    """
    Calculate the final takeoff condition including ground distance, final velocity,
    final mass, and final altitude with atmosphere is included.
    """

    def setup(self):
        self.add_subsystem(name='atmosphere', subsys=Atmosphere(num_nodes=1), promotes=['*'])

        self.add_subsystem(
            'taxi_comp',
            om.ExecComp(
                'end_of_taxi_mass = gross_mass - taxi_out_fuel_burned',
                end_of_taxi_mass={'units': 'lbm'},
                gross_mass={'units': 'lbm'},
                taxi_out_fuel_burned={'units': 'lbm'},
            ),
            promotes_inputs=[
                ('gross_mass', Mission.GROSS_MASS),
                ('taxi_out_fuel_burned', Mission.Taxi.FUEL_MASS_TAXI_OUT),
            ],
            promotes_outputs=['end_of_taxi_mass'],
        )

        self.add_subsystem(
            'stall_speed',
            StallSpeed(),
            promotes_outputs=[
                'v_stall',
            ],
            promotes_inputs=[
                ('mass', 'end_of_taxi_mass'),
                Dynamic.Atmosphere.DENSITY,
                Aircraft.Wing.AREA,
                ('Cl_max', Mission.Takeoff.LIFT_COEFFICIENT_MAX),
            ],
        )

        self.add_subsystem(
            'final_conditions',
            FinalTakeoffConditions(),
            promotes_inputs=[
                'v_stall',
                ('mass', 'end_of_taxi_mass'),
                Dynamic.Atmosphere.DENSITY,
                Aircraft.Wing.AREA,
                Mission.Takeoff.FUEL_MASS,
                Mission.Takeoff.LIFT_COEFFICIENT_MAX,
                Aircraft.Propulsion.TOTAL_SCALED_SLS_THRUST,
                Mission.Takeoff.CLIMBOUT_THRUST_FRACTION,
                Mission.Takeoff.LIFT_OVER_DRAG,
            ],
            promotes_outputs=[
                Mission.Takeoff.GROUND_DISTANCE,
                Mission.Takeoff.FINAL_VELOCITY,
                Mission.Takeoff.FINAL_MASS,
                Mission.Takeoff.FINAL_ALTITUDE,
            ],
        )

        self.add_subsystem(
            'compute_mach',
            om.ExecComp(
                'final_mach = final_velocity / speed_of_sound',
                final_mach={'units': 'unitless'},
                final_velocity={'units': 'm/s'},
                speed_of_sound={'units': 'm/s'},
            ),
            promotes_inputs=[
                ('speed_of_sound', 'speed_of_sound'),
                ('final_velocity', Mission.Takeoff.FINAL_VELOCITY),
            ],
            promotes_outputs=[('final_mach', Mission.Takeoff.FINAL_MACH)],
        )
