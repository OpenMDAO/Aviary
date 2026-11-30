from enum import Enum, IntEnum, auto, unique


class AircraftTypes(Enum):
    """Aircraft types."""

    TRANSPORT = 'transport'
    BLENDED_WING_BODY = 'BWB'
    # GENERAL_AVIATION = 'GA'  # incomplete in FLOPS, unavailable in GASP


class AlphaModes(Enum):
    """
    AlphaModes is used to specify how angle of attack is defined during
        climb and descent.
    DEFAUT:
        Alpha is an input
    ROTATION
        Alpha is calculated as the initial angle plus the rotation rate
        times the duration of the rotation.
    LOAD_FACTOR
        Alpha is limited to ensure the load factor never exceeds a
        specified maximum.
    FUSELAGE_PITCH
        Alpha is calculated to set a particular floor angle given the
        current flight path angle.
    DECELERATION
        Alpha is calculated to target a specified TAS rate, the default
        is a TAS rate of 0 (Constant TAS).
    REQUIRED_LIFT
        Alpha is calculated such that the aircraft produces a particular
        lifting force.
    ALTITUDE_RATE
        Alpha is calculated to target a specified altitude rate, the default
        is 0 (Constant Altitude).
    """

    DEFAULT = auto()
    ROTATION = auto()
    LOAD_FACTOR = auto()
    FUSELAGE_PITCH = auto()
    DECELERATION = auto()
    REQUIRED_LIFT = auto()
    ALTITUDE_RATE = auto()
    CONSTANT_ALTITUDE = auto()
    FLIGHT_PATH_ANGLE = auto()


class AtmosphereModel(Enum):
    """
    Specifies which atmosphere model to select.

    STANDARD use the 1976 US atmosphere model.
    HOT use the MIL-SPEC-210A Hottest Day in Northern Hemesphere atmosphere model
    COLD use the MIL-SPEC-210A Coldest Day in Northern Hemesphere atmosphere model
    TROPICAL use the MIL-SPEC-210A Tropical atmosphere model
    POLAR use the MIL-SPEC-210A Arctic Winter atmosphere model
    """

    STANDARD = 'standard'
    COLD = 'cold'
    HOT = 'hot'
    TROPICAL = 'tropical'
    POLAR = 'polar'
    MARS_REFERENCE = 'mars_reference'
    MARS_HELLAS_HOT = 'mars_hellas_hot'
    MARS_HELLAS_COLD = 'mars_hellas_cold'
    MARS_EQUATOR_HOT = 'mars_equator_hot'
    MARS_EQUATOR_COLD = 'mars_equator_cold'
    MARS_POLAR_HOT = 'mars_polar_hot'
    MARS_POLAR_COLD = 'mars_polar_cold'
    VENUS_REFERENCE = 'venus_reference'


class CodeOrigin(Enum):
    FLOPS = 'FLOPS'
    GASP = 'GASP'
    GASP_ALT = 'GASP_ALT'


class EquationsOfMotion(Enum):
    """Available equations of motion for use during mission analysis."""

    ENERGY_STATE = 'energy_state'
    TWO_DEGREES_OF_FREEDOM = '2DOF'
    SOLVED_2DOF = 'solved_2DOF'
    CUSTOM = 'custom'


class EngineDeckType(Enum):
    FLOPS = 'FLOPS'
    GASP = 'GASP'
    GASP_TS = 'GASP_TS'

    def __str__(self):
        return self.value


@unique
class GASPEngineType(Enum):
    """
    Defines the type of engine to use in GASP-based mass calculations.
    Note that only the value for the first engine model will be used.
    Currently only the TURBOJET and TURBOPROP options are implemented, but other types of engines will be added in the future.
    """

    # Reciprocating engine with carburator
    RECIP_CARB = 1

    # Reciprocating engine with fuel injection
    RECIP_FUEL_INJECT = 2

    # Reciprocating engine with fuel injection and geared
    RECIP_FUEL_INJECT_GEARED = 3

    # Rotary-combustion engine
    ROTARY = 4

    # Turboshaft engine
    TURBOSHAFT = 5

    # Turboprop engine
    TURBOPROP = 6

    # Turbojet or turbofan engine
    TURBOJET = 7

    # Reciprocating engine with carburator; use HOPWSZ (horizontally-opposed piston
    # weight and size) methodology for geometry and mass
    RECIP_CARB_HOPWSZ = 11

    # Reciprocating engine with fuel injection; use HOPWSZ (horizontally-opposed piston
    # weight and size) methodology for geometry and mass
    RECIP_FUEL_INJECT_HOPWSZ = 12

    # Reciprocating engine with fuel injection and geared; use HOPWSZ (horizontally-
    # opposed piston weight and size) methodology for geometry and mass
    RECIP_FUEL_INJECT_GEARED_HOPWSZ = 13

    # Rotary-combustion engine; use RCWSZ (rotary combustion weight and size) methodology
    # for geometry and mass
    ROTARY_RCWSZ = 14

    @classmethod
    def get_element_by_name(cls, val: str):
        return next((c for c in cls if c.name == val), None)


@unique
class FlapType(Enum):
    """Defines the type of flap used on the wing. Used in GASP-based aerodynamics and mass calculations."""

    PLAIN = 1
    SPLIT = 2
    SINGLE_SLOTTED = 3
    DOUBLE_SLOTTED = 4
    TRIPLE_SLOTTED = 5
    FOWLER = 6
    DOUBLE_SLOTTED_FOWLER = 7

    @classmethod
    def get_element_by_name(cls, val: str):
        return next((c for c in cls if c.name == val), None)


class FuelType(Enum):
    HYDROGEN_GASEOUS = 'hydrogen_liquid'
    HYDROGEN_LIQUID = 'hydrogen_gaseous'
    JET_A = 'jet_a'
    METHANE_GASEOUS = 'methane_gaseous'
    METHANE_LIQUID = 'methane_liquid'  # LNG


class LegacyCode(Enum):
    """Flag for legacy codebases."""

    FLOPS = 'FLOPS'
    GASP = 'GASP'

    def __str__(self):
        return self.value


class PhaseType(Enum):
    """
    PhaseType is used for replacing a default phase and its equations of motion with a
    different one.

    ACCEL: Use a phase_builder for accelerating level flight.

    BREGUET_RANGE: Use a phase builder that implements the Breguet Range equations.

    DEFAULT: Use the default phase builder for this EquationsOfMotion.

    SIMPLE_CRUISE: Use a phase builder that implements a single DOF (mass) cruise.

    TWO_DOF_TAKEOFF: Use a phase builder that implements two DOF equations suitable for takeoff
    phases, including ground_roll and rotation phases. Angle of attack is an additional control
    unless ground_roll=True.
    """

    ACCEL = 'accel'
    BREGUET_RANGE = 'breguet_range'
    DEFAULT = 'default'
    SIMPLE_CRUISE = 'simple_cruise'
    TWO_DOF_TAKEOFF = 'two_dof_takeoff'


class ProblemType(Enum):
    """
    ProblemType is used to switch between different combinations of
    design variables and constraints.

    SIZING: Varies the design gross weight and actual gross weight to
    close to design range. This causes the empty weight and the fuel
    weight to change.

    OFF_DESIGN_MIN_FUEL: Requires a pre-sized aircraft. It holds the design gross
    weight and empty weight constant. It then varies the fuel weight
    and actual gross weight until the range closes to the off-design
    range.

    OFF_DESIGN_MAX_RANGE: Requires a pre-sized aircraft. It holds the design gross
    weight and empty weight constant. Using the specified actual
    gross weight, it will then find the maximum distance the off-design
    aircraft can fly.

    OFF_DESIGN_GENERAL: Requires a pre-sized aircraft. Design gross mass is held constant.
    Use this for non-standard missions.

    MULTI_MISSION: Similar to a SIZING mission, however it varies the
    design gross weight and actual gross weight across multiple missions
    to and closes design range for each mission. This causes the empty
    weight and the fuel weight to change. The final result will be a
    single empty weight, for all the different missions, and multiple
    values for fuel weight, unique to each mission.
    """

    SIZING = 'sizing'
    OFF_DESIGN_MIN_FUEL = 'off_design_min_fuel'
    OFF_DESIGN_MAX_RANGE = 'off_design_max_range'
    OFF_DESIGN_GENERAL = 'off_design_general'
    MULTI_MISSION = 'multimission'


class SpeedType(Enum):
    """
    SpeedType is used to specify the type of speed being used.
    EAS is equivalent airspeed.
    TAS is true airspeed.
    MACH is mach.
    """

    EAS = 'EAS'
    TAS = 'TAS'
    MACH = 'mach'

    def __str__(self):
        return self.value


class TerminalCondition(Enum):
    """
    Terminal condition for balanced field phases solved with a shooting method.

    VEF means phase ends at engine failure.
    V1 means phase ends at abort decision.
    VR means phase ends at the start of rotation.
    LIFTOFF means phase ends at liftoff.
    CLIMB_GRADIENT means phase ends when climb gradient is achieved
    MAX_ALPHA means phase ends when angle of attack hits its upper bound
    OBSTACLE means phase ends when the obstacle distance is reached
    STOP means phase ends when velocity reaches 0.
    """

    VEF = 'VEF'
    V1 = 'V1'
    VR = 'VR'
    LIFTOFF = 'LIFTOFF'
    CLIMB_GRADIENT = 'CLIMB_GRADIENT'
    MAX_ALPHA = 'MAX_ALPHA'
    OBSTACLE = 'OBSTACLE'
    STOP = 'STOP'


class ThrottleAllocation(Enum):
    """
    Specifies how to handle the throttles for multiple engines.

    FIXED is a user-specified value.
    STATIC is specified by the optimizer as one value for the whole phase.
    DYNAMIC is specified by the optimizer at each point in the phase.
    """

    FIXED = 'fixed'
    STATIC = 'static'
    DYNAMIC = 'dynamic'


class Transcription(Enum):
    """
    Sets the Dymos Transcription for each phase.
    See Dymos documentation for more details: https://openmdao.github.io/dymos/getting_started/transcriptions.html.

    COLLOCATION uses implicit pseudospectral method for discritizing state and control history over time.
    PICARDShooting uses explicit numerical integration to propagate the initial state subject to controls.
    """

    COLLOCATION = 'collocation'
    PICARDSHOOTING = 'picardshooting'

    def __str__(self):
        return self.value


class Verbosity(IntEnum):
    """
    Sets how much information Aviary outputs when run.

    Verbosity levels are based on ubuntu's standard:
    https://discourse.ubuntu.com/t/cli-verbosity-levels/26973
    """

    QUIET = 0
    BRIEF = 1
    VERBOSE = 2
    DEBUG = 3

    def __str__(self):
        return str(self.value)

    @classmethod
    def values(cls):
        return {c.value for c in cls}
