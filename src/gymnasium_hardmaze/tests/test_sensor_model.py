"""Tests for the robot's sensor model.

These pin the properties that make the sensors usable, each of which was wrong
at some point and each of which fails quietly rather than loudly: a rangefinder
that can never read 0, a goal sensor that is dark for most of the maze, a radar
array rotated by one quadrant. None of these raise; they just make the task
unlearnable, so they need tests that assert on values rather than on shapes.
"""

import math
from typing import Any

import numpy as np
import pytest

from gymnasium_hardmaze.envs.components.goal import Goal
from gymnasium_hardmaze.envs.components.rangefinder import SENSOR_FLOOR, RangeFinder
from gymnasium_hardmaze.envs.components.robot import (
    DEFAULT_START_HEADING,
    REFERENCE_START_HEADING,
    SENSOR_HALF_SPREAD,
    Robot,
)
from gymnasium_hardmaze.envs.components.wall import Wall

ROBOT_SIZE = 10.5
ACTUAL_RANGE = 40.0


def make_finder(distance: float) -> RangeFinder:
    finder = RangeFinder(0.0, ACTUAL_RANGE, ROBOT_SIZE)
    finder.distance = distance
    return finder


# -- rangefinder normalization ------------------------------------------------


def test_rangefinder_reaches_one_at_the_far_end_of_its_range():
    """Nothing in sight must read exactly 1.0, not 40/50.5."""
    finder = make_finder(ACTUAL_RANGE + ROBOT_SIZE)
    assert finder.get_value() == pytest.approx(1.0)


def test_rangefinder_reaches_zero_at_the_robots_skin():
    """A wall touching the robot must read 0.0.

    Distances are measured from the centre, so without discounting the radius
    the lowest achievable reading would be 10.5/50.5, and the bottom fifth of
    the range would be unreachable.
    """
    assert make_finder(ROBOT_SIZE).get_value() == pytest.approx(0.0)


def test_rangefinder_saturates_rather_than_exceeding_one():
    assert make_finder(1000.0).get_value() == pytest.approx(1.0)


def test_rangefinder_floors_near_readings_to_zero():
    """Anything normalizing to <= 0.25 collapses to 0.0."""
    just_under = ROBOT_SIZE + ACTUAL_RANGE * SENSOR_FLOOR - 1e-9
    just_over = ROBOT_SIZE + ACTUAL_RANGE * (SENSOR_FLOOR + 0.05)
    assert make_finder(just_under).get_value() == 0.0
    assert make_finder(just_over).get_value() > 0.0


def test_rangefinder_max_range_includes_the_robot_radius():
    finder = RangeFinder(0.0, ACTUAL_RANGE, ROBOT_SIZE)
    assert finder.max_range == pytest.approx(ACTUAL_RANGE + ROBOT_SIZE)


def test_rangefinder_reports_a_wall_beyond_forty_units():
    """A wall between 40 and 50.5 units out is visible.

    Capping reported distance at the sensing range while casting the ray the
    full distance from the centre would discard exactly this band.
    """
    robot = Robot((0.0, 0.0), heading=0.0)
    walls = [Wall(45.0, -100.0, 45.0, 100.0)]
    robot.update_rangefinders(walls)
    middle = robot.rangefinders[len(robot.rangefinders) // 2]
    assert middle.get_value_raw() == pytest.approx(45.0)
    assert 0.0 < middle.get_value() < 1.0


# -- rangefinder geometry -----------------------------------------------------


def test_rangefinders_span_the_reference_arc_left_to_right():
    robot = Robot((0.0, 0.0))
    angles = [finder.angle for finder in robot.rangefinders]
    assert angles[0] == pytest.approx(SENSOR_HALF_SPREAD)
    assert angles[-1] == pytest.approx(-SENSOR_HALF_SPREAD)
    assert angles == sorted(angles, reverse=True), "must run left to right"
    assert angles[len(angles) // 2] == pytest.approx(0.0), "middle looks ahead"


def test_rangefinders_are_evenly_spaced():
    robot = Robot((0.0, 0.0), num_rangefinders=5)
    angles = [finder.angle for finder in robot.rangefinders]
    gaps = [a - b for a, b in zip(angles, angles[1:])]
    assert gaps == pytest.approx([gaps[0]] * len(gaps))


def test_a_single_rangefinder_looks_straight_ahead():
    robot = Robot((0.0, 0.0), num_rangefinders=1)
    assert robot.rangefinders[0].angle == pytest.approx(0.0)


# -- radar --------------------------------------------------------------------


def bearing_case(dx: float, dy: float, heading: float = 0.0):
    """Light the radars for a goal offset ``(dx, dy)`` from the robot."""
    robot = Robot((0.0, 0.0), heading=heading)
    robot.update_radars(Goal(dx, dy))
    return [radar.get_value() for radar in robot.radars]


def test_exactly_one_radar_is_lit():
    """The wedges tile the circle without gaps or overlap."""
    for degrees in range(0, 360, 7):
        radians = math.radians(degrees)
        # y is negated: the package measures bearings counterclockwise on a
        # screen whose y axis points down.
        lit = bearing_case(200.0 * math.cos(radians), -200.0 * math.sin(radians))
        assert sum(lit) == 1, f"bearing {degrees} lit {lit}"


def test_radar_zero_looks_dead_ahead():
    """Index 0 must straddle the heading, not start at it.

    The array is read as a compass, and rotating it by a quadrant relabels
    "the goal is ahead" as "the goal is off to one side".
    """
    assert bearing_case(200.0, 0.0)[0] == 1
    assert bearing_case(200.0, -40.0)[0] == 1, "just left of straight ahead"
    assert bearing_case(200.0, 40.0)[0] == 1, "just right of straight ahead"
    assert bearing_case(-200.0, 0.0)[0] == 0, "directly behind"


def test_radar_has_no_range_limit():
    """Distance must not gate detection.

    The goal starts roughly 236 units from the robot, so a 100-unit limit would
    leave the whole array dark for most of an episode.
    """
    near = bearing_case(30.0, 0.0)
    far = bearing_case(5000.0, 0.0)
    assert near == far
    assert sum(far) == 1


def test_radar_tracks_the_robots_heading():
    """A goal dead ahead stays on radar 0 whichever way the robot faces."""
    for degrees in range(0, 360, 15):
        heading = math.radians(degrees)
        dx, dy = 300.0 * math.cos(heading), -300.0 * math.sin(heading)
        assert bearing_case(dx, dy, heading=heading)[0] == 1


# -- starting pose ------------------------------------------------------------


def test_robot_starts_facing_up_the_map():
    """Forward thrust from the start must decrease y (move up the screen)."""
    robot = Robot((205.0, 387.0))
    assert robot.heading == pytest.approx(DEFAULT_START_HEADING)
    robot.decide_action([0.0, 1.0, 0.0], robot.time_step)
    robot.update_position()
    assert robot.location[1] < 387.0
    assert robot.location[0] == pytest.approx(205.0, abs=1e-9)


# -- the reference radar against the C# engine ---------------------------------

# Readings of the C# engine's PieSliceSensorArray (PIESLICE=shipped) while a
# controller gathered food: the robot's position, its heading in the engine's
# own clockwise-positive frame, and the wedge the engine lit for a target at
# (276, 551).
ENGINE_RADAR_READINGS = [
    (345.45316548292624, 513.0666159111196, 4.534082780124627, 0),
    (345.45316548292624, 513.0666159111196, 4.219984719993554, 0),
    (312.2473975594865, 518.5710076227781, 2.9890626392379636, 0),
    (345.2361895574761, 544.3230754456495, 4.7268729127144615, 1),
    (345.4531398573759, 513.0666121071272, 2.9660104312915427, 1),
    (312.2354475594073, 518.5755799557376, 2.7440406738832825, 1),
    (344.99538416861316, 589.0200055798418, 4.710057750065025, 2),
    (345.45313985791626, 513.0666121070313, 3.2776298024673087, 2),
    (345.0000000000054, 590.9999999990698, 5.037968164771846, 2),
    (345.45316548286684, 513.0666159110626, 3.9059343137759788, 3),
    (345.4531646271587, 513.0666154975091, 3.5917815663833244, 3),
    (345.0000000000054, 590.9999999990698, 5.028531987257302, 3),
]


@pytest.mark.parametrize("x, y, engine_heading, wedge", ENGINE_RADAR_READINGS)
def test_reference_radar_lights_the_wedge_the_engine_lit(x, y, engine_heading, wedge):
    """The scrambled sensor is only a reproduction if it scrambles the same way.

    The engine turns clockwise for a positive heading and this package
    anticlockwise, so the engine's heading is the negative of ours. Getting
    that sign wrong still yields a plausible scrambled sensor -- one wedge
    lit, changing ~229 times a revolution -- that agrees with the engine on
    fewer than half of all steps.
    """
    robot = Robot((x, y), radar_model="reference")
    robot.heading = -engine_heading
    robot.update_radars(Goal(276.0, 551.0))
    assert [r.get_value() for r in robot.radars].index(1) == wedge


# -- the reference routine with its unit error removed -------------------------


def lit_wedge(model: str, heading_degrees: float) -> int:
    """The wedge lit for a target due east of a robot at this heading."""
    robot = Robot((300.0, 400.0), radar_model=model)
    robot.heading = math.radians(heading_degrees)
    robot.update_radars(Goal(500.0, 400.0))
    values = [r.get_value() for r in robot.radars]
    assert sum(values) == 1
    return values.index(1)


def test_reference_radians_radar_is_a_compass_in_the_corrected_order():
    headings = [degree + 0.5 for degree in range(360)]  # clear of the edges
    lit = [lit_wedge("reference_radians", heading) for heading in headings]
    assert sum(lit[i] != lit[i - 1] for i in range(360)) == 4
    assert lit == [lit_wedge("corrected", heading) for heading in headings]


@pytest.mark.parametrize(
    "heading_degrees, corrected, reference_radians",
    [
        (44.9995, 0, 1),  # the edge is at 44.999, not 45
        (135.05, 2, 1),  # ... at 135.088, not 135
        (225.05, 3, 2),  # ... at 225.086, not 225
        (315.0005, 0, 3),  # ... at 315.001, not 315
    ],
)
def test_reference_radians_wedges_are_not_exact_quarter_turns(
    heading_degrees, corrected, reference_radians
):
    """Pi as 3.14 and a radian as 57.297 degrees move every wedge edge.

    Small as the shifts are, a controller sweeping past an edge sees the
    wedge change on a different step, which is enough to send a trajectory
    somewhere else entirely.
    """
    assert lit_wedge("corrected", heading_degrees) == corrected
    assert lit_wedge("reference_radians", heading_degrees) == reference_radians


# -- turn rate -----------------------------------------------------------------


@pytest.mark.parametrize("turn_rate, degrees", [("reference", 24.277), ("paper", 18.0)])
def test_turn_rate_sets_the_turn_per_step(turn_rate, degrees):
    robot = Robot((0.0, 0.0), turn_rate=turn_rate)
    before = robot.heading
    robot.decide_action([1.0, 0.0, 0.0], 0.099)
    assert math.degrees(robot.heading - before) == pytest.approx(degrees, abs=1e-3)


def test_the_reference_turn_rate_is_the_default():
    assert Robot((0.0, 0.0)).turn_rate == "reference"
    assert Robot((0.0, 0.0)).turn_speed == 4.28


# -- arithmetic ----------------------------------------------------------------


def test_corrected_arithmetic_is_the_default():
    robot = Robot((0.0, 0.0))
    assert robot.arithmetic == "corrected"
    assert robot.heading == DEFAULT_START_HEADING
    assert robot.time_step == 0.099


def test_reference_arithmetic_starts_at_the_engines_heading():
    """270 degrees converted with pi as 3.14: 0.14 degrees off straight up."""
    robot = Robot((0.0, 0.0), arithmetic="reference")
    assert robot.heading == REFERENCE_START_HEADING == -4.71
    off_vertical = math.degrees(robot.heading - DEFAULT_START_HEADING) % 360.0
    assert off_vertical == pytest.approx(0.137, abs=1e-3)


def test_reference_arithmetic_moves_in_single_precision():
    """The motor products are floats before they widen, as in the engine."""
    left, forward, right = (float(np.float32(v)) for v in (1.0, 0.7, 0.30648491))
    robot = Robot((205.0, 387.0), arithmetic="reference", turn_rate="paper")
    robot.decide_action([left, forward, right], 0.099)
    single = np.float32
    turn = single(math.radians(18.0) / 0.099)
    assert robot.velocity == float(single(20.0) * single(forward))
    assert robot.heading == -4.71 + float(
        (single(left) - single(right)) * turn * single(0.099)
    )
    # ... and differ from the same step taken in double precision
    exact = Robot((205.0, 387.0), heading=-4.71, turn_rate="paper")
    exact.decide_action([left, forward, right], 0.099)
    assert robot.heading != exact.heading
    assert robot.heading == pytest.approx(exact.heading, abs=1e-7)


def test_reference_arithmetic_normalizes_readings_in_single_precision():
    finder = RangeFinder(0.0, ACTUAL_RANGE, ROBOT_SIZE, arithmetic="reference")
    finder.distance = 33.7
    expected = np.float32(33.7 - ROBOT_SIZE) / np.float32(ACTUAL_RANGE)
    assert finder.get_value() == float(expected)
    assert finder.get_value() == pytest.approx(make_finder(33.7).get_value(), abs=1e-7)
    # the floor and the ceiling still apply
    finder.distance = ROBOT_SIZE + ACTUAL_RANGE * SENSOR_FLOOR
    assert finder.get_value() == 0.0
    finder.distance = 1000.0
    assert finder.get_value() == 1.0


def test_reference_arithmetic_keeps_the_sensor_layout():
    exact = [f.angle for f in Robot((0.0, 0.0)).rangefinders]
    reference = [
        f.angle for f in Robot((0.0, 0.0), arithmetic="reference").rangefinders
    ]
    assert reference == pytest.approx(exact, abs=1e-12)


def test_reference_arithmetic_sees_the_same_walls():
    """Same geometry: readings and contacts agree away from the last bit."""
    from gymnasium_hardmaze.envs.utils import collide

    walls = [Wall(0.0, 30.0, 100.0, 33.0), Wall(70.0, 0.0, 64.0, 100.0)]
    for x, y in [(50.0, 50.0), (50.0, 41.0), (60.0, 20.0), (55.0, 44.0)]:
        exact = Robot((x, y), heading=0.4)
        reference = Robot((x, y), heading=0.4, arithmetic="reference")
        exact.update_rangefinders(walls)
        reference.update_rangefinders(walls)
        assert [f.distance for f in reference.rangefinders] == pytest.approx(
            [f.distance for f in exact.rangefinders], abs=1e-9
        )
        assert [collide(w, reference) for w in walls] == [
            collide(w, exact) for w in walls
        ]


@pytest.mark.parametrize("option", ["turn_rate", "arithmetic"])
def test_rejects_unknown_models(option):
    with pytest.raises(ValueError, match=option):
        kwargs: Any = {option: "approximate"}
        Robot((0.0, 0.0), **kwargs)
