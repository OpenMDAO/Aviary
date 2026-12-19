from aviary.variable_info.enums import TerminalCondition
from aviary.variable_info.variables import Dynamic, Mission

# block auto-formatting of tables
# fmt: off
aero_options = {
    'method': 'low_speed',
    'ground_altitude': 0.0,  # units='m'
    'angles_of_attack': [
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
    ],  # units='deg'
    'lift_coefficients': [
        0.5178, 0.6, 0.75, 0.85, 0.95, 1.05, 1.15, 1.25,
        1.35, 1.5, 1.6, 1.7, 1.8, 1.85, 1.9, 1.95,
    ],
    'drag_coefficients': [
        0.0674, 0.065, 0.065, 0.07, 0.072, 0.076, 0.084, 0.09,
        0.10, 0.11, 0.12, 0.13, 0.15, 0.16, 0.18, 0.20,
    ],
    'lift_coefficient_factor': 1.0,
    'drag_coefficient_factor': 1.0,
}
# fmt: on

# This is a default "phase_info" for the balanced field problem. This Picard shooting method can
# be sensitive to some of the initial conditions and boundary conditions, so this gives the
# user a way to modify any of these. The general structure and phase names should not be changed
# because the given phase names are used when assembling the connections.
#
# First phase: Brake release to engine failure
# Second Phase: Engine Failure to Decision Speed
# Third Phase: Decision Speed to Rejected Takeoff Stop
# Fourth Phase: Decision Speed to Rotation Speed
# Fifth Phase: Rotate to liftoff
# Sixth Phase: Liftoff to Climb Gradient
# Seventh Phase: Climb Gradient to Obstacle
phase_info = {
    'takeoff_brake_release_to_engine_failure': {
        'subsystem_options': {'aerodynamics': aero_options},
        'user_options': {
            'terminal_condition': TerminalCondition.VEF,
            'time_duration_ref': (100.0, 's'),
            'time_duration_max': (60.0, 's'),
            'distance_max': (10000.0, 'ft'),
            'velocity_max': (200.0, 'kn'),
        },
        'initial_guesses': {
            'time': ((0.0, 30.0), 's'),
            'distance': ((0.0, 4100.0), 'ft'),
            'velocity': ((0.01, 150.0), 'kn'),
            'throttle': ((1.0, 1.0), 'unitless'),
            'angle_of_attack': (0.0, 'deg'),
            'dV1': (3.0, 'kn'),
            'dVEF': (1.0, 'kn'),
        },
    },
    'takeoff_engine_failure_to_v1': {
        'subsystem_options': {'aerodynamics': aero_options},
        'user_options': {
            'terminal_condition': TerminalCondition.V1,
            'time_duration_ref': (100.0, 's'),
            'time_duration_max': (60.0, 's'),
            'distance_max': (10000.0, 'ft'),
            'velocity_max': (200.0, 'kn'),
        },
        'initial_guesses': {
            'time': ((30.0, 1.0), 's'),
            'distance': ((4100.0, 4500.0), 'ft'),
            'velocity': ((150.0, 151.0), 'kn'),
            'throttle': ((0.5, 0.5), 'unitless'),
            'angle_of_attack': (0.0, 'deg'),
            'dV1': (3.0, 'kn'),
        },
    },
    'takeoff_v1_to_roll_stop': {
        'subsystem_options': {'aerodynamics': aero_options},
        'user_options': {
            'terminal_condition': TerminalCondition.STOP,
            'friction_key': Mission.Takeoff.BRAKING_FRICTION_COEFFICIENT,  # hierarchy name.
            'time_duration_ref': (100.0, 's'),
            'time_duration_max': (60.0, 's'),
            'distance_max': (10000.0, 'ft'),
            'velocity_max': (200.0, 'kn'),
        },
        'initial_guesses': {
            'time': ((31.0, 10.0), 's'),
            'distance': ((4500.0, 6500.0), 'ft'),
            'velocity': ((151.0, 5.0), 'kn'),
            'throttle': ((0.0, 0.0), 'unitless'),
            'angle_of_attack': (0.0, 'deg'),
        },
    },
    'takeoff_v1_to_vr': {
        'subsystem_options': {'aerodynamics': aero_options},
        'user_options': {
            'terminal_condition': TerminalCondition.VR,
            'time_duration_ref': (100.0, 's'),
            'time_duration_max': (60.0, 's'),
            'distance_max': (10000.0, 'ft'),
            'velocity_max': (200.0, 'kn'),
        },
        'initial_guesses': {
            'time': ((36.0, 1.0), 's'),
            'distance': ((4500.0, 5000.0), 'ft'),
            'velocity': ((151.0, 155.0), 'kn'),
            'throttle': ((0.5, 0.5), 'unitless'),
            'angle_of_attack': (0.0, 'deg'),
        },
    },
    'takeoff_vr_to_liftoff': {
        'subsystem_options': {'aerodynamics': aero_options},
        'user_options': {
            'terminal_condition': TerminalCondition.LIFTOFF,
            'pitch_control': 'ALPHA_RATE_FIXED',
            'time_duration_ref': (100.0, 's'),
            'time_duration_max': (60.0, 's'),
            'distance_max': (10000.0, 'ft'),
            'velocity_max': (200.0, 'kn'),
        },
        'initial_guesses': {
            'time': ((37.0, 7.0), 's'),
            'distance': ((5000.0, 5500.0), 'ft'),
            'velocity': ((155.0, 160.0), 'kn'),
            'throttle': ((0.5, 0.5), 'unitless'),
            'angle_of_attack': ((0.0, 14.0), 'deg'),
            Dynamic.Vehicle.ANGLE_OF_ATTACK_RATE: (2.5, 'deg/s'),
        },
    },
    'takeoff_liftoff_to_climb_gradient': {
        'subsystem_options': {'aerodynamics': aero_options},
        'user_options': {
            'terminal_condition': TerminalCondition.CLIMB_GRADIENT,
            'pitch_control': 'ALPHA_RATE_FIXED',
            'climbing': True,
            'time_duration_ref': (100.0, 's'),
            'time_duration_max': (60.0, 's'),
            'distance_max': (10000.0, 'ft'),
            'velocity_max': (200.0, 'kn'),
        },
        'initial_guesses': {
            'time': ((37.0, 1.0), 's'),
            'distance': ((5000.0, 5500.0), 'ft'),
            'altitude': ((0.0, 0.5), 'ft'),
            'velocity': ((155.0, 160.0), 'kn'),
            'throttle': ((0.5, 0.5), 'unitless'),
            'angle_of_attack': ((10.0, 10.0), 'deg'),
            Dynamic.Mission.FLIGHT_PATH_ANGLE: ((0.0, 0.5), 'deg'),
            Dynamic.Vehicle.ANGLE_OF_ATTACK_RATE: (2.0, 'deg/s'),
        },
    },
    'takeoff_climb_gradient_to_obstacle': {
        'subsystem_options': {'aerodynamics': aero_options},
        'user_options': {
            'terminal_condition': TerminalCondition.OBSTACLE,
            'pitch_control': 'GAMMA_FIXED',
            'climbing': True,
            'time_duration_ref': (100.0, 's'),
            'time_duration_max': (60.0, 's'),
            'distance_max': (10000.0, 'ft'),
            'velocity_max': (200.0, 'kn'),
        },
        'initial_guesses': {
            'time': ((37.0, 5.0), 's'),
            'distance': ((5000.0, 5500.0), 'ft'),
            'altitude': ((0.5, 35.0), 'ft'),
            'velocity': ((155.0, 160.0), 'kn'),
            'throttle': ((0.5, 0.5), 'unitless'),
            Dynamic.Mission.FLIGHT_PATH_ANGLE: ((0.1, 0.1), 'deg'),
        },
    },
}
