import openmdao.api as om

import aviary.api as av
from aviary.api import Mission
from aviary.subsystems.balanced_field.balanced_field_submodel import (
    create_balance_field_subprob,
)
from aviary.subsystems.subsystem_builder import SubsystemBuilder


class BalancedFieldBuilder(SubsystemBuilder):
    """
    Subsystem builder for the balanced field problem.

    The balanced field trajectory is added to post_mission in a subproblem. No optimizer is
    needed to converge the trajectory.
    """

    def __init__(self, name=None, meta_data=None, phase_info=None):
        if name is None:
            name = 'balanced_field_length'

        super().__init__(name=name, meta_data=meta_data)
        self.subsystems = []
        self.phase_info = phase_info

    def build_post_mission(
        self,
        aviary_inputs=None,
        mission_info=None,
        subsystem_options=None,
        phase_mission_bus_lengths=None,
    ):
        return create_balance_field_subprob(
            aviary_inputs,
            subsystems=self.subsystems,
            mission_info=self.phase_info,
        )

    def builds_trajectory(self, aviary_inputs):
        return True


if __name__ == '__main__':
    unittest.main()
