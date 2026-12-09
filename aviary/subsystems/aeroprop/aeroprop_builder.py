import os

import openmdao.api as om
import numpy as np
import pandas as pd
from pathlib import Path

from aviary.subsystems.subsystem_builder import SubsystemBuilder
from aviary.subsystems.propulsion.propulsion_mission import PropulsionMission
from aviary.utils.preprocessors import (
    preprocess_propulsion,
)
from aviary.subsystems.propulsion.utils import build_engine_deck

from aviary.utils.aviary_values import AviaryValues
from aviary.variable_info.variables import Aircraft, Dynamic, Mission
from aviary.mission.two_dof_wind.ode.coeff_force import CoefficientsToForces

_default_name = 'aeroprop'


class AeroPropBuilder(SubsystemBuilder):
    def __init__(self, name=None, meta_data=None):
        if name is None:
            name = _default_name

        super().__init__(name=name, meta_data=meta_data)

    def mission_inputs(
            self,
            aviary_inputs: AviaryValues | None = None,
            user_options: dict | None = None,
            subsystem_options: dict | None = None,
        ):
        return ['*']

    def mission_outputs(
            self,
            aviary_inputs: AviaryValues | None = None,
            user_options: dict | None = None,
            subsystem_options: dict | None = None,
        ):
        return ['*']

    def get_parameters(
            self,
            aviary_inputs: AviaryValues | None = None,
            user_options: dict | None = None,
            subsystem_options: dict | None = None,
        ):
        # Aircraft.Wing.AREA is a static aircraft-level value (used by
        # CoefficientsToForces to scale cfx/cfz into forces). mission_inputs'
        # wildcard promotion only wires it up inside this subsystem's own ODE
        # group; without declaring it here too, it never gets connected to the
        # aircraft-level value and silently stays at its OpenMDAO default of 0.
        val = 0.0
        if aviary_inputs is not None and Aircraft.Wing.AREA in aviary_inputs:
            val = aviary_inputs.get_val(Aircraft.Wing.AREA, units='ft**2')

        return {
            Aircraft.Wing.AREA: {
                'val': val,
                'units': 'ft**2',
                'static_target': True,
            },
        }


class AeroPropSurrogate(AeroPropBuilder):
    def __init__(self, name=None, meta_data=None, aeroprop_model=None, surrogate_cache_path: Path = Path('./')):
        super().__init__(name=name, meta_data=meta_data)
        if aeroprop_model is None:
            raise UserWarning('Missing Aeroprop Model')
        self.aeroprop_model = aeroprop_model
        self.surrogate_cache_path = str(surrogate_cache_path)

    def build_mission(
            self,
            num_nodes: int,
            aviary_inputs: AviaryValues | None = None,
            user_options: dict | None = None,
            subsystem_options: dict | None = None,
        ):
        return AeroPropMission(
            num_nodes=num_nodes,
            aviary_options=aviary_inputs,
            aeroprop_model=self.aeroprop_model,
            surrogate_cache_path=self.surrogate_cache_path
        )

class AeroPropMission(om.Group):
    def initialize(self):
        self.options.declare('num_nodes', types=int, lower=0)

        self.options.declare(
            'aviary_options',
            types=AviaryValues,
            desc='collection of Aircraft/Mission specific options',
        )

        self.options.declare('aeroprop_model', types=list, desc='Paths to Aeroprop csv')
        self.options.declare(
            'surrogate_cache_path',
            types=str,
            desc='KrigingSurrogate trained weights cache directory',
            default='./',
        )

    def setup(self):
        nn = self.options['num_nodes']
        aviary_options: AviaryValues = self.options['aviary_options']
        aeroprop_model = self.options['aeroprop_model']
        df_cat = pd.DataFrame()
        for model in aeroprop_model:
            df = pd.read_csv(model, index_col=None)
            df_cat = pd.concat([df, df_cat], ignore_index=True)

        df_sorted = df_cat.sort_values(by=['Altitude', 'M', 'alpha', 'PC'])
        alt = df_sorted['Altitude'].to_numpy()
        mach = df_sorted['M'].to_numpy()
        alpha = df_sorted['alpha'].to_numpy()
        pc = df_sorted['PC'].to_numpy()
        min_pc = np.min(pc)
        max_pc = np.max(pc)
        pc = (pc - min_pc) / (max_pc - min_pc)

        net_cfx = df_sorted['Net_CFx'].to_numpy()
        net_cfz = df_sorted['Net_CFz'].to_numpy()

        interp = om.MetaModelUnStructuredComp(vec_size=nn)

        interp.add_input(Dynamic.Mission.ALTITUDE, training_data=alt, val=np.zeros(nn), units='ft')
        interp.add_input(
            Dynamic.Atmosphere.MACH, training_data=mach, val=np.zeros(nn), units='unitless'
        )
        interp.add_input(
            Dynamic.Vehicle.ANGLE_OF_ATTACK, training_data=alpha, val=np.zeros(nn), units='deg'
        )
        interp.add_input(
            Dynamic.Vehicle.Propulsion.THROTTLE,
            training_data=pc,
            val=np.zeros(nn),
            units='unitless',
        )

        interp.add_output(
            'cfx',
            training_data=net_cfx,
            val=np.zeros(nn),
            units='unitless',
            surrogate=om.KrigingSurrogate(
                lapack_driver='gesdd',
                eval_rmse=True,
                training_cache=os.path.join(self.options['surrogate_cache_path'], 'cfx_weights'),
            ),
            # surrogate=om.ResponseSurface(),
        )
        interp.add_output(
            'cfz',
            training_data=net_cfz,
            val=np.zeros(nn),
            units='unitless',
            surrogate=om.KrigingSurrogate(
                lapack_driver='gesdd',
                eval_rmse=True,
                training_cache=os.path.join(self.options['surrogate_cache_path'], 'cfz_weights'),
            ),
            # surrogate=om.ResponseSurface(),
        )

        self.add_subsystem(
            'aeroprop',
            interp,
            promotes_inputs=[
                Dynamic.Mission.ALTITUDE,
                Dynamic.Atmosphere.MACH,
                Dynamic.Vehicle.ANGLE_OF_ATTACK,
                Dynamic.Vehicle.Propulsion.THROTTLE,
            ],
            promotes_outputs=['cfx', 'cfz'],
        )

        self.add_subsystem(
            'coeff_to_forces',
            CoefficientsToForces(num_nodes=nn),
            promotes_inputs=[
                Dynamic.Atmosphere.DYNAMIC_PRESSURE,
                'cfx',
                'cfz',
                Aircraft.Wing.AREA,
            ],
            promotes_outputs=[Dynamic.Vehicle.F_X_WIND, Dynamic.Vehicle.F_Z_WIND],
        )
