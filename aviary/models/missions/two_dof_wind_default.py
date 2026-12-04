# defaults for wind-axis (generalized forces) based phases

_aero_subsystem_options = {
    'aerodynamics': {
        'method': 'tabular_cruise',
        'aero_data': (
            'models/aircraft/large_single_aisle_1/aerodynamics_tables/'
            'large_single_aisle_1_aero_free.csv'
        ),
    }
}

phase_info = {
    'pre_mission': {'include_takeoff': False, 'optimize_mass': True},
    'climb': {
        'subsystem_options': _aero_subsystem_options,
        'user_options': {
            'num_segments': 5,
            'order': 3,
            'time_initial': (0.0, 'min'),
            'time_duration_bounds': ((20.0, 60.0), 'min'),
            'altitude_initial': (0.0, 'ft'),
            'altitude_final': (35000.0, 'ft'),
            'altitude_ref': (35000.0, 'ft'),
            'flight_path_angle_ref': (15, 'deg'),
            'velocity_ref': (500.0, 'kn'),
            'velocity_initial': (150.0, 'kn'),
            'velocity_final': (450.0, 'kn'),
            'distance_ref': (170.0, 'NM'),
            'distance_initial': (0.0, 'NM'),
            'mass_ref': (145454.0, 'lbm'),
            'no_descent': (True, 'unitless'),
            'angle_of_attack_bounds': ((-5.0, 25.0), 'deg'),
            'altitude_bounds': ((0.0, 35000.0), 'ft'),
            'flight_path_angle_bounds': ((-15.0, 10.0), 'deg'),
            'velocity_bounds': ((150, 450), 'kn'),
            'distance_bounds': ((0, 200), 'NM'),
        },
        'initial_guesses': {
            'distance': ([0, 170], 'NM'),
            'flight_path_angle': ([5.0, 2.0], 'deg'),
            'mass': ([175400.0, 173600.0], 'lbm'),
        },
    },
    'cruise': {
        'subsystem_options': _aero_subsystem_options,
        'user_options': {
            'num_segments': 5,
            'order': 3,
            'time_initial_bounds': ((20.0, 80.0), 'min'),
            'time_duration_bounds': ((100.0, 400.0), 'min'),
            'altitude_ref': (35000.0, 'ft'),
            'altitude_final': (35000.0, 'ft'),
            'velocity_ref': (500.0, 'kn'),
            'velocity_initial': (450.0, 'kn'),
            'velocity_final': (450.0, 'kn'),
            'distance_ref': (600.0, 'NM'),
            'mass_ref': (145454.0, 'lbm'),
            'flight_path_angle_ref': (15, 'deg'),
            'angle_of_attack_bounds': ((-5.0, 25.0), 'deg'),
            'altitude_bounds': ((35000, 35000.0), 'ft'),
            'flight_path_angle_bounds': ((-15.0, 10.0), 'deg'),
            'velocity_bounds': ((449, 451), 'kn'),
            'distance_bounds': ((0, 700), 'NM'),
        },
        'initial_guesses': {
            # 'mass': (136000.0, 'lbm'),
            # 'altitude': ([10.0e3, 1.0e3], 'ft'),
            # 'throttle': ([0.0, 0.0], 'unitless'),
            'distance': ([170, 600], 'NM'),
            # 'time': ([28504.0, 500.0], 's'),
            'flight_path_angle': ([0.0, 0.0], 'deg'),
            'mass': ([173400.0, 172600.0], 'lbm'),
        },
    },
    'descent': {
        'subsystem_options': _aero_subsystem_options,
        'user_options': {
            'num_segments': 5,
            'order': 3,
            'time_initial_bounds': ((150.0, 450.0), 'min'),
            'time_duration_bounds': ((20.0, 80.0), 'min'),
            'altitude_ref': (35000.0, 'ft'),
            'altitude_final': (30, 'ft'),
            'altitude_constraint_ref': (35000.0, 'ft'),
            'velocity_ref': (500.0, 'kn'),
            'velocity_initial': (450.0, 'kn'),
            'velocity_final': (250.0, 'kn'),
            'distance_ref': (700.0, 'NM'),
            'mass_ref': (145454.0, 'lbm'),
            'flight_path_angle_ref': (15, 'deg'),
            'no_climb': (True, 'unitless'),
            'angle_of_attack_bounds': ((-5.0, 25.0), 'deg'),
            'altitude_bounds': ((0, 35000.0), 'ft'),
            'flight_path_angle_bounds': ((-15.0, 10.0), 'deg'),
            'velocity_bounds': ((250, 450), 'kn'),
            'distance_bounds': ((0, 700), 'NM'),
        },
        'initial_guesses': {
            'distance': ([600, 700], 'NM'),
            'flight_path_angle': ([-3.0, -1.0], 'deg'),
            'mass': ([172400.0, 170600.0], 'lbm'),
        },
    },
    'post_mission': {'include_landing': False, 'target_range': (700.0, 'nmi')},
}
