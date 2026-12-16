import sys

import numpy as np
import openmdao.api as om

from aviary.subsystems.energy.fuel_summation import FuelSummationGroup
from aviary.utils.aviary_values import AviaryValues
from aviary.variable_info.enums import Verbosity
from aviary.variable_info.functions import add_aviary_input, add_aviary_option, add_aviary_output
from aviary.variable_info.variable_meta_data import CoreMetaData
from aviary.variable_info.variables import Aircraft, Settings


class FuelStatic(om.Group):
    """Generic group that contains components for pre- or post-mission analysis for each FuelTankModel."""

    def initialize(self):
        self.options.declare(
            'mode',
            values=['premission', 'postmission'],
            desc='toggle for whether pre- or post-mission components are loaded',
        )

        self.options.declare(
            'aviary_options',
            types=AviaryValues,
            desc='collection of Aircraft/Mission specific options',
        )

        self.options.declare(
            'fuel_tank_models', types=list, desc='list of FuelTankModels on aircraft'
        )

        # fuel_tank_options is optional
        self.options.declare(
            'fuel_tank_options',
            types=dict,
            default={},
            desc='dictionary of options for each FuelTankModel',
        )

        self.options.declare(
            'mission_info',
            types=dict,
            default={},
            desc='mission info, used by post-mission components only',
        )

        self.options.declare(
            'phase_mission_bus_lengths',
            types=dict,
            default={},
            desc="Mapping from phase names to the lengths of the phase's 'mission_bus_variables', used by post-mission components only",
        )

        # meta_data is optional
        self.options.declare(
            'meta_data',
            default=CoreMetaData,
            desc='dictionary of aircraft metadata, used to identify vectorized (multivalue) vars',
        )

        add_aviary_option(self, Aircraft.Fuel.TYPE)
        add_aviary_option(self, Settings.VERBOSITY)

    def setup(self):
        mode = self.options['mode']
        aviary_options = self.options['aviary_options']
        tank_models = self.options['fuel_tank_models']
        tank_options = self.options['fuel_tank_options']
        num_fuel_types = len(self.options[Aircraft.Fuel.TYPE])

        # Each fuel tank model pre_mission component only needs to accept and output single value
        # relevant to that variable - this group's configure step will handle promoting/connecting
        # just the relevant index in vectorized inputs/outputs for each component here
        # Promotions are handled in configure()
        for tank in tank_models:
            options = {}
            if tank.name in tank_options:
                options = tank_options[tank.name]

            if mode == 'premission':
                subsys = tank.build_pre_mission(aviary_options, subsystem_options=options)
            else:
                mission_info = self.options['mission_info']
                phase_mission_bus_lengths = self.options['phase_mission_bus_lengths']
                subsys = tank.build_post_mission(
                    aviary_options,
                    subsystem_options=options,
                    mission_info=mission_info,
                    phase_mission_bus_lengths=phase_mission_bus_lengths,
                )
            if subsys:
                if num_fuel_types > 1:
                    proms = None
                else:
                    proms = ['*']
                self.add_subsystem(
                    tank.name,
                    subsys=subsys,
                    promotes_outputs=proms,
                )

        if num_fuel_types > 1:
            # Add an empty mux comp, which will be customized to handle all required outputs in
            # configure() (outputs are promoted there as well)
            self.add_subsystem(
                'variable_mux',
                subsys=om.MuxComp(vec_size=num_fuel_types),
            )

        if mode == 'premission':
            self.add_subsystem(
                'fuel_capacity',
                subsys=FuelCapacitySum(),
                promotes_inputs=['*'],
                promotes_outputs=['*'],
            )
        else:
            self.add_subsystem(
                'fuel_summation',
                FuelSummationGroup(mission_info=mission_info),
                promotes_inputs=['*'],
                promotes_outputs=['*'],
            )

    def configure(self):
        # Special configure step needed to handle multiple, unique fuel tank models.
        # Each tank's pre_mission component should only handle values relevant to that fuel type, so
        # vectorized inputs/outputs are a problem. Slice all needed vector inputs and pass
        # pre_mission components only the value they need, then mux all the outputs back together.

        fuel_tank_models = self.options['fuel_tank_models']
        fuel_types = self.options[Aircraft.Fuel.TYPE]
        num_fuel_types = len(fuel_types)
        meta_data = self.options['meta_data']
        aviary_options = self.options['aviary_options']

        # determine if openMDAO messages and warnings should be suppressed
        verbosity = self.options[Settings.VERBOSITY]
        out_stream = None

        # DEBUG
        if verbosity > Verbosity.VERBOSE:
            out_stream = sys.stdout

        # Patterns to identify which inputs/outputs are vectorized and need to be
        # split then re-muxed
        pattern = ['fuel:']

        def _is_multivalue(prom_name):
            # only known Aircraft/Mission variables can be looked up in meta_data; anything
            # else (e.g. a tank's own internal variable) is never sliced/muxed
            return prom_name in meta_data and meta_data[prom_name]['multivalue']

        def _is_overridden(prom_name):
            # override_aviary_vars() runs after this configure() (from the parent StaticGroup) and
            # renames any component output found in aviary_options to
            # 'AIRCRAFT_DATA_OVERRIDE:<name>'. Mirror its criteria here so we never promote or
            # connect an output by a name that will no longer exist. The override step provides
            # the user's value to all consumers of that variable instead.
            return prom_name in aviary_options

        # Dictionary of all unique inputs/outputs from all new components, keys are
        # units for each var
        unique_outputs = {}
        # unique_inputs = {}

        # dictionaries of inputs/outputs for fuel tanks in prop pre-mission
        input_dict = {}
        output_dict = {}

        for tank_model in fuel_tank_models:
            tank = self._get_subsystem(tank_model.name)
            fuel_idx = fuel_types.index(tank_model.fuel_type)

            if tank is None:
                # this fuel tank did not provide a subsystem
                continue

            # pull out all inputs (in dict format) in component
            tank_inputs = tank.list_inputs(
                return_format='dict',
                units=True,
                out_stream=out_stream,
                all_procs=True,
            )
            # switch dictionary keys to promoted name rather than full path
            # only handle variables that were top-level promoted inside fuel tank model
            tank_inputs = {
                tank_inputs[key]['prom_name']: tank_inputs[key]
                for key in tank_inputs
                if '.' not in tank_inputs[key]['prom_name']
            }

            # do the same thing with outputs
            tank_outputs = tank.list_outputs(
                return_format='dict', units=True, out_stream=out_stream, all_procs=True
            )
            tank_outputs = {
                tank_outputs[key]['prom_name']: tank_outputs[key]
                for key in tank_outputs
                if '.' not in tank_outputs[key]['prom_name']
            }

            # Inputs that are also (non-overridden) outputs of this same tank are already connected
            # internally - promoting them again would connect them to a second source (e.g. the
            # mux output) at this level. Overridden outputs are renamed by the override step, so
            # inputs with those names DO need to be promoted to receive the user's value.
            tank_inputs = {
                key: tank_inputs[key]
                for key in tank_inputs
                if key not in tank_outputs or _is_overridden(key)
            }

            # inputs must match the naming pattern and be designated as multivalue
            input_dict[tank.name] = {
                key: tank_inputs[key]
                for key in tank_inputs
                if any(x in key for x in pattern) and _is_multivalue(key)
            }

            # outputs must match the naming pattern and be designated as multivalue
            # Overridden vectorized outputs are not muxed - the full vector must be provided by the
            # user, so no tank's computed value is used and the override step supplies the value
            output_dict[tank.name] = {
                key: tank_outputs[key]
                for key in tank_outputs
                if any(x in key for x in pattern)
                and _is_multivalue(key)
                and not _is_overridden(key)
            }
            unique_outputs.update(
                [(key, output_dict[tank.name][key]['units']) for key in output_dict[tank.name]]
            )

            # slice incoming inputs for this fuel tank, so it only gets the correct index
            if num_fuel_types > 1:
                src_indices = om.slicer[fuel_idx]
                src_shape = (num_fuel_types,)
            else:
                src_indices = None
                src_shape = None

            self.promotes(
                tank.name,
                inputs=[*input_dict[tank.name]],
                src_indices=src_indices,
                src_shape=src_shape,
            )

            # promote all other inputs/outputs for this fuel tank normally (handle vectorized outputs
            # later). Overridden outputs are skipped, they will be renamed by the override step.
            self.promotes(
                tank.name,
                inputs=[input for input in tank_inputs if input not in input_dict[tank.name]],
                outputs=[
                    output
                    for output in tank_outputs
                    if output not in output_dict[tank.name] and not _is_overridden(output)
                ],
            )

        # add variables to the mux component and make connections to individual component outputs
        if num_fuel_types > 1:
            for output in unique_outputs:
                # Mux variables are named so they don't look like Aviary variables. Otherwise the
                # override step (which promotes every component input containing 'aircraft:' or
                # 'mission:') would promote the mux inputs to this group's level after the connect
                # calls below are queued, invalidating their 'variable_mux.*' target paths.
                # The muxed output is aliased back to the real variable name.
                mux_name = output.replace(':', '_')
                self.variable_mux.add_var(mux_name, units=unique_outputs[output])
                self.promotes('variable_mux', outputs=[(mux_name, output)])
                # promote/alias outputs for each comp that has relevant outputs
                for tank_model in fuel_tank_models:
                    tank_name = tank_model.name
                    fuel_idx = fuel_types.index(tank_model.fuel_type)
                    if output in output_dict[tank_name]:
                        # if this component provides the output, connect it to the correct mux input
                        self.connect(
                            tank_name + '.' + output,
                            'variable_mux.' + mux_name + '_' + str(fuel_idx),
                        )
                    else:
                        # If this component does not provide the output, pass the existing value for
                        # that index to the mux
                        self.connect(
                            output,
                            'variable_mux.' + mux_name + '_' + str(fuel_idx),
                            src_indices=om.slicer[fuel_idx],
                        )


class FuelCapacitySum(om.ExplicitComponent):
    """Calculates aircraft level sums of fuel-related parameters."""

    def initialize(self):
        add_aviary_option(self, Aircraft.Fuel.TYPE)

    def setup(self):
        num_fuel_types = len(self.options[Aircraft.Fuel.TYPE])

        add_aviary_input(self, Aircraft.Fuel.MAX_CAPACITY_MASS, units='lbm', shape=num_fuel_types)

        add_aviary_output(self, Aircraft.Fuel.MAX_CAPACITY_MASS_TOTAL, units='lbm')

    def setup_partials(self):
        num_fuel_types = len(self.options[Aircraft.Fuel.TYPE])

        self.declare_partials(
            Aircraft.Fuel.MAX_CAPACITY_MASS_TOTAL,
            Aircraft.Fuel.MAX_CAPACITY_MASS,
            val=np.ones(num_fuel_types),
        )

    def compute(self, inputs, outputs):
        outputs[Aircraft.Fuel.MAX_CAPACITY_MASS_TOTAL] = np.sum(
            inputs[Aircraft.Fuel.MAX_CAPACITY_MASS]
        )
