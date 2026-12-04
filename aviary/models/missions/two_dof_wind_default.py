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
            'flight_path_angle_ref': (57.2958, 'deg'),
            'velocity_ref': (500.0, 'kn'),
            'velocity_initial': (150.0, 'kn'),
            'velocity_final': (450.0, 'kn'),
            'distance_ref': (170.0, 'NM'),
            'distance_initial': (0.0, 'NM'),
            'mass_initial': (145454.0, 'lbm'),
            'mass_ref': (145454.0, 'lbm'),
            'no_descent': (True, 'unitless'),
            'angle_of_attack_bounds': ((-5.0, 25.0), 'deg'),
            'altitude_bounds': ((0.0, 35000.0), 'ft'),
            'flight_path_angle_bounds': ((-15.0, 10.0), 'deg'),
            'velocity_bounds': ((150, 450), 'kn'),
            'distance_bounds': ((0, 200), 'NM'),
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
            'flight_path_angle_ref': (57.2958, 'deg'),
            'angle_of_attack_bounds': ((-5.0, 25.0), 'deg'),
            'altitude_bounds': ((35000, 35000.0), 'ft'),
            'flight_path_angle_bounds': ((-15.0, 10.0), 'deg'),
            'velocity_bounds': ((449, 451), 'kn'),
            'distance_bounds': ((200, 700), 'NM'),
        },
        'initial_guesses': {
            # 'mass': (136000.0, 'lbm'),
            # 'altitude': ([10.0e3, 1.0e3], 'ft'),
            # 'throttle': ([0.0, 0.0], 'unitless'),
            'distance': ([250, 600], 'NM'),
            # 'time': ([28504.0, 500.0], 's'),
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
            'flight_path_angle_ref': (57.2958, 'deg'),
            'no_climb': (True, 'unitless'),
            'angle_of_attack_bounds': ((-5.0, 25.0), 'deg'),
            'altitude_bounds': ((0, 35000.0), 'ft'),
            'flight_path_angle_bounds': ((-15.0, 10.0), 'deg'),
            'velocity_bounds': ((250, 450), 'kn'),
            'distance_bounds': ((0, 200), 'NM'),
        },
    },
    'post_mission': {'include_landing': False, 'target_range': (700.0, 'nmi')},
}
