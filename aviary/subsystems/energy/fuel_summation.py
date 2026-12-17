import warnings

import numpy as np
import openmdao.api as om

from aviary.mission.utils import separate_reserve_phases
from aviary.variable_info.enums import EquationsOfMotion, Verbosity
from aviary.variable_info.functions import add_aviary_option
from aviary.variable_info.variables import Aircraft, Mission, Settings


class FuelSummationGroup(om.Group):
    """
    Adds components needed to track aircraft consumption in main and reserve missions, as well
    as add excess fuel capacity constraint if requested.
    """

    def initialize(self):
        add_aviary_option(self, Aircraft.Fuel.TYPE)
        # TODO should reserve margin & additional remain options? Or make them full inputs?
        add_aviary_option(self, Mission.RESERVE_FUEL_MARGIN)
        add_aviary_option(self, Mission.RESERVE_FUEL_MASS_ADDITIONAL, units='lbm')
        add_aviary_option(self, Aircraft.Fuel.IGNORE_FUEL_CAPACITY_CONSTRAINT)

        add_aviary_option(self, Settings.EQUATIONS_OF_MOTION)
        add_aviary_option(self, Settings.VERBOSITY)

        self.options.declare(
            'mission_info', types=dict, desc='Mission info dictionary', default=None
        )

    def setup(self):
        # meta_data = self.options['meta_data']
        mission_info = self.options['mission_info']
        eom = self.options[Settings.EQUATIONS_OF_MOTION]
        verbosity = self.options[Settings.VERBOSITY]
        num_fuel_types = len(self.options[Aircraft.Fuel.TYPE])

        main_phases, reserve_phases = separate_reserve_phases(mission_info)

        # Check if main_phases[] is accessible
        if len(main_phases) == 0:
            raise ValueError(
                'main_phases dictionary is not accessible. For ENERGY_STATE and SOLVED_2DOF '
                'missions, check_and_preprocess_inputs() must be called before '
                'add_post_mission_systems().'
            )

        # Fuel burn in taxi + takeoff + regular phases + landing
        if eom is EquationsOfMotion.ENERGY_STATE:
            self.add_subsystem(
                'main_mission_fuel',
                om.ExecComp(
                    'fuel_burned = taxi_fuel + mission_fuel + takeoff_fuel',
                    taxi_fuel={
                        'units': 'lbm',
                        'shape': (num_fuel_types,),
                        'val': np.zeros(num_fuel_types),
                    },
                    mission_fuel={
                        'units': 'lbm',
                        'shape': (num_fuel_types,),
                        'val': np.zeros(num_fuel_types),
                    },
                    takeoff_fuel={
                        'units': 'lbm',
                        'shape': (num_fuel_types,),
                        'val': np.zeros(num_fuel_types),
                    },
                    # landing_fuel={'units': 'lbm', 'val': 0},
                    fuel_burned={
                        'units': 'lbm',
                        'shape': (num_fuel_types,),
                        'val': np.zeros(num_fuel_types),
                    },
                ),
                # NOTE taxi and takeoff fuel vars not used for 2DOF takeoff
                promotes_inputs=[
                    ('taxi_fuel', Mission.Taxi.FUEL_MASS_TAXI_OUT),
                    ('takeoff_fuel', Mission.Takeoff.FUEL_MASS),
                    # no landing mass?
                    # ('landing_fuel', Mission.Landing.FUEL_MASS),
                ],
                promotes_outputs=[('fuel_burned', Mission.FUEL_MASS)],
            )
        else:
            # takeoff is part of the trajectory in 2DOF (included in mission_fuel)
            self.add_subsystem(
                'main_mission_fuel',
                om.ExecComp(
                    'fuel_burned = taxi_fuel + mission_fuel',
                    taxi_fuel={
                        'units': 'lbm',
                        'shape': (num_fuel_types,),
                        'val': np.zeros(num_fuel_types),
                    },
                    mission_fuel={
                        'units': 'lbm',
                        'shape': (num_fuel_types,),
                        'val': np.zeros(num_fuel_types),
                    },
                    # landing_fuel={'units': 'lbm', 'val': 0},
                    fuel_burned={
                        'units': 'lbm',
                        'shape': (num_fuel_types,),
                        'val': np.zeros(num_fuel_types),
                    },
                ),
                # NOTE taxi and takeoff fuel vars not used for 2DOF takeoff
                promotes_inputs=[
                    ('taxi_fuel', Mission.Taxi.FUEL_MASS_TAXI_OUT)
                    # no landing mass?
                    # ('landing_fuel', Mission.Landing.FUEL_MASS),
                ],
                promotes_outputs=[('fuel_burned', Mission.FUEL_MASS)],
            )
        # Fuel burn in reserve phases
        if reserve_phases:
            ecomp = om.ExecComp(
                # fuel flow is currently always negative
                'reserve_fuel = fuel_final - fuel_initial',
                fuel_initial={
                    'units': 'lbm',
                    'shape': (num_fuel_types,),
                    'val': np.zeros(num_fuel_types),
                },
                fuel_final={
                    'units': 'lbm',
                    'shape': (num_fuel_types,),
                    'val': np.zeros(num_fuel_types),
                },
                reserve_fuel={
                    'units': 'lbm',
                    'shape': (num_fuel_types,),
                    'val': np.zeros(num_fuel_types),
                },
            )

            self.add_subsystem(
                'reserve_mission_fuel',
                ecomp,
                promotes=[('reserve_fuel', Mission.RESERVE_FUEL_MASS)],
            )

        reserve_fuel_margin = self.options[Mission.RESERVE_FUEL_MARGIN]
        if np.any(reserve_fuel_margin != 0):
            # Originally tried to reference Mission.FUEL_MASS for fuel burn but in some tests this led to errors
            reserve_fuel_frac = om.ExecComp(
                'reserve_fuel_margin_mass = reserve_fuel_margin * mission_fuel',
                reserve_fuel_margin_mass={
                    'units': 'lbm',
                    'shape': (num_fuel_types,),
                    'val': np.zeros(num_fuel_types),
                },
                reserve_fuel_margin={
                    'units': 'unitless',
                    'shape': (num_fuel_types,),
                    'val': reserve_fuel_margin,
                },
                mission_fuel={
                    'units': 'lbm',
                    'shape': (num_fuel_types,),
                    'val': np.zeros(num_fuel_types),
                },
            )

            self.add_subsystem(
                'reserve_fuel_frac',
                reserve_fuel_frac,
                promotes_inputs=[
                    ('reserve_fuel_margin', Mission.RESERVE_FUEL_MARGIN),
                    ('mission_fuel', Mission.FUEL_MASS),
                ],
                promotes_outputs=['reserve_fuel_margin_mass'],
            )

        reserve_fuel_mass_additional, units = self.options[Mission.RESERVE_FUEL_MASS_ADDITIONAL]
        reserve_fuel_mass = om.ExecComp(
            'reserve_fuel_mass = reserve_fuel_margin_mass + reserve_fuel_mass_additional + reserve_fuel_burned',
            reserve_fuel_mass={
                'units': 'lbm',
                'shape': (num_fuel_types,),
                'val': np.zeros(num_fuel_types),
            },
            reserve_fuel_margin_mass={
                'units': 'lbm',
                'shape': (num_fuel_types,),
                'val': np.zeros(num_fuel_types),
            },
            reserve_fuel_mass_additional={
                'units': units,
                'shape': (num_fuel_types,),
                'val': reserve_fuel_mass_additional,
            },
            reserve_fuel_burned={
                'units': 'lbm',
                'shape': (num_fuel_types,),
                'val': np.zeros(num_fuel_types),
            },
        )

        self.add_subsystem(
            'reserve_fuel_mass',
            reserve_fuel_mass,
            promotes_inputs=[
                'reserve_fuel_margin_mass',
                ('reserve_fuel_mass_additional', Mission.RESERVE_FUEL_MASS_ADDITIONAL),
                ('reserve_fuel_burned', Mission.RESERVE_FUEL_MASS),
            ],
            promotes_outputs=[('reserve_fuel_mass', Mission.TOTAL_RESERVE_FUEL_MASS)],
        )

        # Compute total fuel required per fuel type and combined across all fuel types
        self.add_subsystem(
            'total_fuel_mass_comp',
            om.ExecComp(
                [
                    'total_fuel_mass = mission_fuel_burned + reserve_fuel_mass',
                    'total_fuel_mass_sum = sum(mission_fuel_burned + reserve_fuel_mass)',
                ],
                do_coloring=False,
                total_fuel_mass={
                    'units': 'lbm',
                    'shape': (num_fuel_types,),
                    'val': np.zeros(num_fuel_types),
                },
                total_fuel_mass_sum={'units': 'lbm', 'val': 0.0},
                mission_fuel_burned={
                    'units': 'lbm',
                    'shape': (num_fuel_types,),
                    'val': np.zeros(num_fuel_types),
                },
                reserve_fuel_mass={
                    'units': 'lbm',
                    'shape': (num_fuel_types,),
                    'val': np.zeros(num_fuel_types),
                },
            ),
            promotes_inputs=[
                ('mission_fuel_burned', Mission.FUEL_MASS),
                ('reserve_fuel_mass', Mission.TOTAL_RESERVE_FUEL_MASS),
            ],
            promotes_outputs=[
                ('total_fuel_mass', Mission.TOTAL_FUEL_MASS),
                'total_fuel_mass_sum',
            ],
        )

        # Ensure aircraft gross mass equals zero-fuel mass plus combined mission and reserve fuel.
        # The aircraft will naturally try to minimize 'total_fuel_mass_constraint' so it's not
        # carrying extra unnecessary fuel.
        self.add_subsystem(
            'total_fuel_mass_con',
            om.ExecComp(
                'total_fuel_mass_constraint = gross_mass - zero_fuel_mass - total_fuel_mass_sum',
                total_fuel_mass_constraint={'units': 'lbm', 'val': 0.0},
                gross_mass={'units': 'lbm', 'val': 0.0},
                zero_fuel_mass={'units': 'lbm', 'val': 0.0},
                total_fuel_mass_sum={'units': 'lbm', 'val': 0.0},
            ),
            promotes_inputs=[
                ('gross_mass', Mission.GROSS_MASS),
                ('zero_fuel_mass', Mission.ZERO_FUEL_MASS),
                'total_fuel_mass_sum',
            ],
            promotes_outputs=[('total_fuel_mass_constraint', Mission.Constraints.MASS_RESIDUAL)],
        )

        ecomp = om.ExecComp(
            'excess_fuel_capacity = total_fuel_capacity - unusable_fuel - overall_fuel',
            total_fuel_capacity={
                'units': 'lbm',
                'shape': (num_fuel_types,),
                'val': np.zeros(num_fuel_types),
            },
            unusable_fuel={
                'units': 'lbm',
                'shape': (num_fuel_types,),
                'val': np.zeros(num_fuel_types),
            },
            overall_fuel={
                'units': 'lbm',
                'shape': (num_fuel_types,),
                'val': np.zeros(num_fuel_types),
            },
            excess_fuel_capacity={
                'units': 'lbm',
                'shape': (num_fuel_types,),
                'val': np.zeros(num_fuel_types),
            },
        )

        self.add_subsystem(
            'excess_fuel_constraint',
            ecomp,
            promotes_inputs=[
                ('total_fuel_capacity', Aircraft.Fuel.MAX_CAPACITY_MASS),
                ('unusable_fuel', Aircraft.Fuel.UNUSABLE_FUEL_MASS),
                ('overall_fuel', Mission.TOTAL_FUEL_MASS),
            ],
            promotes_outputs=[
                ('excess_fuel_capacity', Mission.Constraints.EXCESS_FUEL_MASS_CAPACITY)
            ],
        )

        # determine if the user wants the excess_fuel_capacity constraint active and if so add it to the problem
        if not self.options[Aircraft.Fuel.IGNORE_FUEL_CAPACITY_CONSTRAINT]:
            self.add_constraint(
                Mission.Constraints.EXCESS_FUEL_MASS_CAPACITY, lower=0, ref=1.0e5, units='lbm'
            )
        else:
            if verbosity >= Verbosity.BRIEF:
                warnings.warn(
                    'Aircraft.Fuel.IGNORE_FUEL_CAPACITY_CONSTRAINT = True, therefore '
                    'EXCESS_FUEL_MASS_CAPACITY constraint was not added to the Aviary problem. The '
                    'aircraft may not have enough space for fuel, so check the value of '
                    'Mission.Constraints.EXCESS_FUEL_MASS_CAPACITY for details.'
                )

        self.add_subsystem(
            'block_fuel_comp',
            om.ExecComp(
                'block_fuel = mission_fuel_burned + fuel_burned_taxi_in',
                block_fuel={
                    'units': 'lbm',
                    'shape': (num_fuel_types,),
                    'val': np.zeros(num_fuel_types),
                },
                mission_fuel_burned={
                    'units': 'lbm',
                    'shape': (num_fuel_types,),
                    'val': np.zeros(num_fuel_types),
                },
                fuel_burned_taxi_in={
                    'units': 'lbm',
                    'shape': (num_fuel_types,),
                    'val': np.zeros(num_fuel_types),
                },
            ),
            promotes_inputs=[
                ('mission_fuel_burned', Mission.FUEL_MASS),
                ('fuel_burned_taxi_in', Mission.Taxi.FUEL_MASS_TAXI_IN),
            ],
            promotes_outputs=[('block_fuel', Mission.BLOCK_FUEL_MASS)],
        )
