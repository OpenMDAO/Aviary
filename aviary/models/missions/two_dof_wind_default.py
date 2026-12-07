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
            # Level off exactly at top-of-climb. Cruise pins altitude to a
            # zero-width band (constant altitude), so if flight_path_angle is
            # still non-zero when control passes to cruise (states are linked
            # continuously across phases), the very first cruise nodes get an
            # unsatisfiable altitude-rate-vs-fixed-altitude conflict.
            'flight_path_angle_final': (0.0, 'deg'),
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
            'flight_path_angle': ([5.0, 0.0], 'deg'),
            'mass': ([175400.0, 173600.0], 'lbm'),
            # Climb starts at low speed/low altitude, where a very high angle of
            # attack is needed to generate enough lift to roughly balance weight;
            # required angle of attack drops quickly as speed and altitude build.
            # Without a guess here, the control defaults to 0 (no lift) and the
            # throttle control defaults to 0 (no thrust), leaving the optimizer to
            # discover from a wildly infeasible starting point (effectively an
            # unpowered glider).
            'angle_of_attack': ([17.0, 4.0], 'deg'),
            'throttle': ([0.9, 0.9], 'unitless'),
        },
    },
    'cruise': {
        'subsystem_options': _aero_subsystem_options,
        'user_options': {
            'num_segments': 5,
            'order': 3,
            'time_initial_bounds': ((20.0, 80.0), 'min'),
            # NOTE: cruise velocity is pinned to ~450 kn (velocity_bounds below), so
            # the duration lower bound directly sets a MINIMUM cruise range: 100 min
            # at 450 kn is 750 NM by itself -- more than this mission's entire 700 NM
            # target_range, before climb or descent cover any distance at all. That
            # made the problem unconditionally infeasible regardless of initial guess
            # or phase discretization. Lower bound must leave room for climb+descent.
            # Upper bound raised to comfortably exceed the ~228 min (1713 NM) cruise
            # needed for the 2000 NM target_range.
            'time_duration_bounds': ((10.0, 1000.0), 'min'),
            'altitude_ref': (35000.0, 'ft'),
            'altitude_final': (35000.0, 'ft'),
            'velocity_ref': (500.0, 'kn'),
            'velocity_initial': (450.0, 'kn'),
            'velocity_final': (450.0, 'kn'),
            'distance_ref': (1883.0, 'NM'),
            'mass_ref': (145454.0, 'lbm'),
            'flight_path_angle_ref': (15, 'deg'),
            'angle_of_attack_bounds': ((-5.0, 25.0), 'deg'),
            # A zero-width band forces flight_path_angle to be exactly 0 (trimmed
            # lift = weight) at every single node to avoid an unsatisfiable
            # collocation defect; give it a little slack so minor trim imbalances
            # don't block convergence.
            'altitude_bounds': ((34900.0, 35100.0), 'ft'),
            'flight_path_angle_bounds': ((-15.0, 10.0), 'deg'),
            'velocity_bounds': ((449, 451), 'kn'),
            'distance_bounds': ((0, 2000), 'NM'),
        },
        'initial_guesses': {
            # 'mass': (136000.0, 'lbm'),
            # 'altitude': ([10.0e3, 1.0e3], 'ft'),
            # 'throttle': ([0.0, 0.0], 'unitless'),
            # Dynamically consistent with the time guess below: ~1713 NM in ~13704 s
            # at the pinned ~450 kn cruise speed.
            'distance': ([170, 1883], 'NM'),
            'time': ([2400.0, 13704.0], 's'),
            'flight_path_angle': ([0.0, 0.0], 'deg'),
            'mass': ([173400.0, 170082.0], 'lbm'),
            # Trim angle of attack and throttle (lift ~= weight, thrust ~= drag)
            # at cruise altitude/speed for this aero deck.
            'angle_of_attack': ([4.3, 4.3], 'deg'),
            'throttle': ([0.85, 0.85], 'unitless'),
        },
    },
    'descent': {
        'subsystem_options': _aero_subsystem_options,
        'user_options': {
            # Flight path angle pitches over sharply in the first few seconds of
            # descent (from ~0 at cruise hand-off to its descent value); more
            # segments give that transient enough resolution to be represented
            # without leaving a residual collocation defect in segment 1.
            'num_segments': 10,
            'order': 3,
            # NOTE: same issue as cruise's time_duration_bounds above -- this lower
            # bound forces descent to start no earlier than 150 min into the
            # mission. With climb taking ~40 min and cruise pinned near 450 kn,
            # that alone forces >= 110 min (825 NM) of cruise, more than this
            # mission's entire 700 NM target_range. Loosened to fit a short-range
            # mission; cruise/descent split is otherwise left to the optimizer.
            # Upper bound raised in step with cruise's own duration upper bound above
            # (climb max ~60 min + cruise max 1000 min) so it doesn't clip the ~268
            # min descent start needed for the 2000 NM target_range.
            'time_initial_bounds': ((40.0, 1100.0), 'min'),
            'time_duration_bounds': ((20.0, 80.0), 'min'),
            'altitude_ref': (35000.0, 'ft'),
            'altitude_final': (30, 'ft'),
            'altitude_constraint_ref': (35000.0, 'ft'),
            'velocity_ref': (500.0, 'kn'),
            'velocity_initial': (450.0, 'kn'),
            'velocity_final': (250.0, 'kn'),
            'distance_ref': (2000.0, 'NM'),
            'mass_ref': (145454.0, 'lbm'),
            'flight_path_angle_ref': (15, 'deg'),
            'no_climb': (True, 'unitless'),
            'angle_of_attack_bounds': ((-5.0, 25.0), 'deg'),
            'altitude_bounds': ((0, 35000.0), 'ft'),
            'flight_path_angle_bounds': ((-15.0, 10.0), 'deg'),
            'velocity_bounds': ((250, 450), 'kn'),
            'distance_bounds': ((0, 2000), 'NM'),
        },
        'initial_guesses': {
            # Dynamically consistent with the time guess below: ~117 NM in 1200 s
            # at an average speed of ~350 kn (450 -> 250 kn).
            'distance': ([1883, 2000], 'NM'),
            'time': ([16104.0, 1200.0], 's'),
            # Starts near 0 to match the continuous hand-off from cruise (which is
            # pinned near level flight) rather than jumping immediately to the
            # descent angle.
            'flight_path_angle': ([0.0, -2.2], 'deg'),
            'mass': ([170082.0, 168282.0], 'lbm'),
            # Near-trim angle of attack; idle throttle since descent is largely
            # driven by gravity rather than thrust.
            'angle_of_attack': ([4.0, 5.0], 'deg'),
            'throttle': ([0.05, 0.05], 'unitless'),
        },
    },
    'post_mission': {'include_landing': False, 'target_range': (2000.0, 'nmi')},
}
