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
            'altitude_final': (3.28084, 'ft'),
            'altitude_constraint_ref': (35000.0, 'ft'),
            'velocity_ref': (500.0, 'kn'),
            'velocity_initial': (450.0, 'kn'),
            'velocity_final': (250.0, 'kn'),
            'distance_ref': (700.0, 'NM'),
            'distance_final': (2000.0, 'NM'),
            'mass_ref': (145454.0, 'lbm'),
            'flight_path_angle_ref': (57.2958, 'deg'),
            'no_climb': (True, 'unitless'),
        },
    },
    'post_mission': {'include_landing': False, 'target_range': (1906.0, 'nmi')},
}
