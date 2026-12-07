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
    'pre_mission': {'include_takeoff': True, 'optimize_mass': True},
    'climb': {
        'subsystem_options': _aero_subsystem_options,
        'user_options': {
            'num_segments': 7,
            'order': 3,
            'time_initial': (0.0, 'min'),
            'time_duration_bounds': ((20.0, 40.0), 'min'),
            'altitude_initial': (0.0, 'ft'),
            'altitude_final': (35000.0, 'ft'),
            'altitude_ref': (35000.0, 'ft'),
            'flight_path_angle_ref': (15.0, 'deg'),
            'velocity_ref': (500.0, 'kn'),
            'velocity_initial': (150.0, 'kn'),
            'velocity_final': (450.0, 'kn'),
            'distance_ref': (170.0, 'NM'),
            'distance_initial': (0.0, 'NM'),
            'mass_ref': (175000.0, 'lbm'),
            'no_descent': (True, 'unitless'),
            'angle_of_attack_bounds': ((-5.0, 25.0), 'deg'),
            'altitude_bounds': ((0.0, 35000.0), 'ft'),
            'flight_path_angle_bounds': ((0.0, 15.0), 'deg'),
            'velocity_bounds': ((150, 450), 'kn'),
            'distance_bounds': ((0, 1000), 'NM'),
        },
        'initial_guesses': {
            'mass': ((174987.0, 170000.0), 'lbm'),
            'altitude': ([0.0, 35.000], 'ft'),
            'flight_path_angle': ((5, 0), 'deg'),
            'throttle': ([1.0, 1.0], 'unitless'),
            'distance': ([0, 200], 'NM'),
            'time': ([0.0, 1800.0], 's'),
        },
    },
    'cruise': {
        'subsystem_options': _aero_subsystem_options,
        'user_options': {
            'num_segments': 2,
            'order': 3,
            'time_initial_bounds': ((20.0, 80.0), 'min'),
            'time_duration_bounds': ((200.0, 800.0), 'min'),
            'altitude_ref': (35000.0, 'ft'),
            'altitude_final': (35000.0, 'ft'),
            'velocity_ref': (500.0, 'kn'),
            'velocity_initial': (450.0, 'kn'),
            'velocity_final': (450.0, 'kn'),
            'distance_ref': (2000.0, 'NM'),
            'mass_ref': (175000.0, 'lbm'),
            'flight_path_angle_ref': (15.0, 'deg'),
            'angle_of_attack_bounds': ((-5.0, 25.0), 'deg'),
            'altitude_bounds': ((35000, 35000.0), 'ft'),
            'flight_path_angle_bounds': ((0.0, 0.0), 'deg'),
            'velocity_bounds': ((449, 451), 'kn'),
            'distance_bounds': ((200, 2000), 'NM'),
        },
        'initial_guesses': {
            'mass': ((170000.0, 145000.0), 'lbm'),
            'altitude': ((35000., 35000), 'ft'),
            'flight_path_angle': ((0, 0), 'deg'),
            'throttle': ([0.7, 0.7], 'unitless'),
            'distance': ([200, 1800], 'NM'),
            'time': ([1800.0, 14000.0], 's'),
        },
    },
    'descent': {
        'subsystem_options': _aero_subsystem_options,
        'user_options': {
            'num_segments': 7,
            'order': 3,
            'time_initial_bounds': ((150.0, 450.0), 'min'),
            'time_duration_bounds': ((20.0, 400.0), 'min'),
            'altitude_ref': (35000.0, 'ft'),
            'altitude_final': (30, 'ft'),
            'altitude_constraint_ref': (35000.0, 'ft'),
            'velocity_ref': (500.0, 'kn'),
            'velocity_initial': (450.0, 'kn'),
            'velocity_final': (250.0, 'kn'),
            'distance_ref': (2000.0, 'NM'),
            'mass_ref': (175000.0, 'lbm'),
            'flight_path_angle_ref': (15.0, 'deg'),
            'no_climb': (True, 'unitless'),
            'angle_of_attack_bounds': ((-5.0, 25.0), 'deg'),
            'altitude_bounds': ((0, 35000.0), 'ft'),
            'flight_path_angle_bounds': ((-15.0, 0.0), 'deg'),
            'velocity_bounds': ((250, 450), 'kn'),
            'distance_bounds': ((0, 2000), 'NM'),
        },
        'initial_guesses': {
            'mass': ((145000.0, 145000.0), 'lbm'),
            'altitude': ((35000., 30.0), 'ft'),
            'flight_path_angle': ((0, -5), 'deg'),
            'distance': ([1800, 2000], 'NM'),
            'throttle': ([0.0, 0.0], 'unitless'),
            'time': ([14000.0, 17000.0], 's'),

        },
    },
    'post_mission': {'include_landing': False, 'target_range': (2000.0, 'nmi')},
}
