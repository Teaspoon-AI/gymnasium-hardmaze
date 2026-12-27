"""Dual task environment: world loading, scenario semantics, fitness."""

import math
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

import gymnasium_hardmaze  # noqa: F401  (registers DualTask-v0)
from gymnasium_hardmaze.envs.components.goal import Goal
from gymnasium_hardmaze.envs.components.robot import Robot
from gymnasium_hardmaze.envs.dual_task_env import (
    DEFAULT_EVALUATION_STEPS,
    FOOD_RADIUS,
    FOOD_WALL_MARGIN,
    GOAL_RADIUS,
    DualTaskEnvV0,
    food_wall_margin,
)


def _unwrapped(*args: Any, **kwargs: Any) -> Any:
    """Make an environment and return it unwrapped, untyped for attribute access."""
    return gym.make(*args, **kwargs).unwrapped


@pytest.fixture
def nav_env():
    env = _unwrapped("DualTask-v0", scenario="navigation")
    yield env
    env.close()


@pytest.fixture
def food_env():
    env = _unwrapped("DualTask-v0", scenario="food_gathering")
    yield env
    env.close()


# ---------------------------------------------------------------------------
# World loading
# ---------------------------------------------------------------------------


def test_world_matches_risis_environment_file(nav_env):
    """The packaged world is Risi's ENV_dual_task.xml, unmodified."""
    assert len(nav_env.corridor_walls) == 9
    assert nav_env.env.robot.location == (255.0, 393.0)
    assert (nav_env.env.goal.x, nav_env.env.goal.y) == (395.0, 184.0)
    assert nav_env.env.max_distance == pytest.approx(593.246155)
    assert nav_env.env.aoi_rectangle == (106.0, 416.0, 479.0, 350.0)


def test_max_distance_is_the_room_diagonal(nav_env):
    """The file's maxDistance is the AOI rectangle's diagonal -- the
    normaliser that scales both scenarios' distances into [0, 1]."""
    _, _, w, h = nav_env.env.aoi_rectangle
    assert math.hypot(w, h) == pytest.approx(nav_env.env.max_distance, abs=1e-4)


def test_food_sequence_is_the_four_room_pois(food_env):
    """POIPosition holds four food positions inside the room plus a copy of
    the navigation goal, which membership in the room filters out."""
    assert [(f.x, f.y) for f in food_env.foods] == [
        (171.0, 517.0),
        (398.0, 475.0),
        (204.0, 682.0),
        (399.0, 629.0),
    ]


def test_room_is_a_closed_box(food_env):
    """Figure 6b draws the food room as a closed box; its boundary must be
    real walls the rangefinders can see and the robot collides with."""
    assert len(food_env.room_walls) == 4
    corners = set()
    for wall in food_env.room_walls:
        corners.add((wall.ax, wall.ay))
        corners.add((wall.bx, wall.by))
    assert corners == {(106.0, 416.0), (585.0, 416.0), (585.0, 766.0), (106.0, 766.0)}


# ---------------------------------------------------------------------------
# Scenario semantics
# ---------------------------------------------------------------------------


def test_navigation_radars_stay_dark(nav_env):
    """The pie-slices are food sensors; with no food they read 0, per "using
    only its rangefinder sensors to detect walls"."""
    obs, _ = nav_env.reset()
    assert np.all(obs[5:] == 0.0)
    for _ in range(20):
        obs, _, _, _, _ = nav_env.step(np.array([0.3, 1.0, 0.6]))
        assert np.all(obs[5:] == 0.0)


def test_food_radar_is_a_compass_toward_the_current_food(food_env):
    """Exactly one wedge lights, and it tracks the *current* food item."""
    obs, info = food_env.reset()
    assert info["scenario"] == "food_gathering"
    assert obs[5:].sum() == 1.0


def test_food_scenario_starts_at_the_room_center(food_env):
    _, info = food_env.reset()
    assert info["robot_position"] == (345.5, 591.0)


def test_scenario_switches_via_reset_options(nav_env):
    _, info = nav_env.reset(options={"scenario": "food_gathering"})
    assert info["scenario"] == "food_gathering"
    _, info = nav_env.reset(options={"scenario": "navigation"})
    assert info["scenario"] == "navigation"


def test_unknown_scenario_is_rejected(nav_env):
    with pytest.raises(ValueError, match="scenario"):
        nav_env.reset(options={"scenario": "quadruped"})
    with pytest.raises(ValueError, match="scenario"):
        DualTaskEnvV0(scenario="quadruped")


# ---------------------------------------------------------------------------
# Fitness
# ---------------------------------------------------------------------------


def _drive(env, target_fn, max_steps=DEFAULT_EVALUATION_STEPS):
    """Steer toward a moving target until the episode ends.

    ``target_fn(env)`` names the current destination each step, so a chase
    can retarget the moment a food item is eaten or a waypoint is passed.
    Rewards are accumulated so tests can check that their sum equals the
    scenario fitness the paper defines.
    """
    total = 0.0
    info = env._info()
    for _ in range(max_steps):
        tx, ty = target_fn(env)
        rx, ry = env.env.robot.location
        # update_position subtracts the heading's y component, so the world
        # bearing toward smaller y is +pi/2: negate dy when forming the angle.
        bearing = math.atan2(-(ty - ry), tx - rx)
        error = (bearing - env.env.robot.heading + math.pi) % (2 * math.pi) - math.pi
        left = 1.0 if error > 0.05 else 0.0
        right = 1.0 if error < -0.05 else 0.0
        _, reward, terminated, truncated, info = env.step(
            np.array([left, 1.0 if abs(error) < 0.8 else 0.0, right])
        )
        total += float(reward)
        if terminated or truncated:
            return total, terminated, info
    return total, False, info


def test_reward_sum_is_the_paper_fitness_when_idle(nav_env):
    """Standing still, the reward sum telescopes to 1 - d(start, goal)/max."""
    nav_env.reset()
    total = 0.0
    for _ in range(5):
        _, reward, _, _, _ = nav_env.step(np.zeros(3))
        total += float(reward)
    d = math.hypot(255.0 - 395.0, 393.0 - 184.0)
    assert total == pytest.approx(1.0 - d / nav_env.env.max_distance)


def test_collecting_all_food_scores_exactly_one(food_env):
    """A compass-following agent eats all four items; f_food = 1.0."""
    food_env.reset()

    def current_food(env):
        food = env.foods[min(env._foods_eaten, 3)]
        return (food.x, food.y)

    total, terminated, info = _drive(food_env, current_food)
    assert info["foods_eaten"] == 4
    assert terminated
    assert total == pytest.approx(1.0)


def test_food_items_are_eaten_in_sequence(food_env):
    """Driving at food #2 first earns nothing: only the current item counts."""
    food_env.reset()
    second = food_env.foods[1]
    _drive(food_env, lambda env: (second.x, second.y), max_steps=60)
    assert food_env._foods_eaten == 0


def test_navigation_goal_scores_exactly_one(nav_env):
    """Reaching the goal pins f_nav at 1.0 regardless of final distance."""
    nav_env.reset()

    # The corridor turns twice; waypoints trace the passage the walls of
    # ENV_dual_task.xml enclose -- up the start alcove, east along the
    # y ~ 295..340 corridor, into the shaft below the west wall's end
    # (that wall spans y 165..295, so the shaft is entered below y = 295),
    # then north to the goal.
    waypoints = [(253.0, 312.0), (330.0, 316.0), (395.0, 315.0), (395.0, 184.0)]

    progress = {"i": 0}

    def current_waypoint(env):
        rx, ry = env.env.robot.location
        i = progress["i"]
        while (
            i < len(waypoints) - 1
            and math.hypot(rx - waypoints[i][0], ry - waypoints[i][1]) < 12.0
        ):
            i += 1
            progress["i"] = i
        return waypoints[i]

    total, terminated, info = _drive(nav_env, current_waypoint)
    assert terminated, f"scripted driver never reached the goal: {info}"
    assert info["reached_goal"]
    assert total == pytest.approx(1.0)


def test_truncates_at_the_evaluation_limit(nav_env):
    nav_env.reset()
    truncated = False
    for _ in range(DEFAULT_EVALUATION_STEPS + 1):
        _, _, terminated, truncated, _ = nav_env.step(np.zeros(3))
        if terminated or truncated:
            break
    assert truncated
    assert nav_env._steps == DEFAULT_EVALUATION_STEPS


def test_runs_are_deterministic():
    first = _unwrapped("DualTask-v0", scenario="food_gathering")
    second = _unwrapped("DualTask-v0", scenario="food_gathering")
    a, _ = first.reset()
    b, _ = second.reset()
    assert np.array_equal(a, b)
    rng = np.random.default_rng(3)
    for _ in range(50):
        action = rng.random(3).astype(np.float32)
        oa, ra, ta, tra, _ = first.step(action)
        ob, rb, tb, trb, _ = second.step(action)
        assert np.array_equal(oa, ob)
        assert ra == rb and ta == tb and tra == trb
    first.close()
    second.close()


def test_goal_and_food_radii_are_the_documented_reconstructions():
    assert GOAL_RADIUS == 15.0
    assert FOOD_RADIUS == 20.0
    assert DEFAULT_EVALUATION_STEPS == 454


class TestFoodPlacement:
    """The paper's random food rule, and its reproducibility guarantees."""

    def test_fixed_is_the_default_and_replays_the_file(self):
        env = DualTaskEnvV0(scenario="food_gathering")
        assert env.food_placement == "fixed"
        env.reset(seed=0)
        first = [(f.x, f.y) for f in env._episode_foods]
        env.reset(seed=1)
        assert [(f.x, f.y) for f in env._episode_foods] == first
        assert first == [(f.x, f.y) for f in env.foods]
        env.close()

    def test_random_draws_inside_the_room_with_a_wall_margin(self):
        env = DualTaskEnvV0(scenario="food_gathering", food_placement="random")
        x, y, w, h = env.env.aoi_rectangle
        for seed in range(20):
            env.reset(seed=seed)
            assert len(env._episode_foods) == 4
            for food in env._episode_foods:
                assert x + FOOD_WALL_MARGIN <= food.x <= x + w - FOOD_WALL_MARGIN
                assert y + FOOD_WALL_MARGIN <= food.y <= y + h - FOOD_WALL_MARGIN
        env.close()

    def test_random_varies_across_seeds_but_repeats_within_one(self):
        env = DualTaskEnvV0(scenario="food_gathering", food_placement="random")
        env.reset(seed=7)
        seven = [(f.x, f.y) for f in env._episode_foods]
        env.reset(seed=8)
        assert [(f.x, f.y) for f in env._episode_foods] != seven
        env.reset(seed=7)
        assert [(f.x, f.y) for f in env._episode_foods] == seven
        env.close()

    def test_random_food_is_reachable_and_edible(self):
        """A driven robot can still eat randomly placed food."""
        env = DualTaskEnvV0(scenario="food_gathering", food_placement="random")
        env.reset(seed=3)
        _drive(
            env,
            lambda e: (
                e._episode_foods[e._foods_eaten].x,
                e._episode_foods[e._foods_eaten].y,
            ),
        )
        assert env._foods_eaten >= 1
        env.close()

    def test_rejects_unknown_placement(self):
        with pytest.raises(ValueError, match="food_placement"):
            DualTaskEnvV0(food_placement="everywhere")


class TestRadarModel:
    """The reference goal sensor, and how it differs from the corrected one."""

    def test_corrected_is_the_default(self):
        env = DualTaskEnvV0(scenario="food_gathering")
        assert env.radar_model == "corrected"
        assert env.env.robot.radar_model == "corrected"
        env.close()

    def test_reference_survives_reset(self):
        """Environment.reset() rebuilds the robot, so the model must persist."""
        env = DualTaskEnvV0(scenario="food_gathering", radar_model="reference")
        env.reset(seed=0)
        assert env.env.robot.radar_model == "reference"
        env.close()

    def test_corrected_radar_is_a_compass(self):
        """Exactly four wedge changes per revolution, in bearing order."""
        robot = Robot((300.0, 400.0), radar_model="corrected")
        goal = Goal(500.0, 400.0)
        lit = []
        for degree in range(360):
            robot.heading = math.radians(degree)
            robot.update_radars(goal)
            values = [r.get_value() for r in robot.radars]
            assert sum(values) == 1  # a compass lights exactly one wedge
            lit.append(values.index(1))
        changes = sum(lit[i] != lit[i - 1] for i in range(360))
        assert changes == 4

    def test_reference_radar_scrambles_the_bearing(self):
        """The degrees-as-radians bug magnifies heading by ~57."""
        robot = Robot((300.0, 400.0), radar_model="reference")
        goal = Goal(500.0, 400.0)
        lit = []
        for degree in range(360):
            robot.heading = math.radians(degree)
            robot.update_radars(goal)
            values = [r.get_value() for r in robot.radars]
            assert sum(values) == 1
            lit.append(values.index(1))
        changes = sum(lit[i] != lit[i - 1] for i in range(360))
        # 180/3.14 ~ 57 turns of the wedge per turn of the robot; a clean
        # compass would change 4 times.
        assert changes > 200

    def test_reference_radar_is_deterministic_not_noisy(self):
        """It is a scrambling, not randomness -- controllers can exploit it."""
        robot = Robot((300.0, 400.0), radar_model="reference")
        goal = Goal(500.0, 400.0)
        readings = []
        for _ in range(3):
            robot.heading = math.radians(37.0)
            robot.update_radars(goal)
            readings.append([r.get_value() for r in robot.radars])
        assert readings[0] == readings[1] == readings[2]

    def test_rejects_unknown_radar_model(self):
        with pytest.raises(ValueError, match="radar_model"):
            Robot((0.0, 0.0), radar_model="ultrasound")


# ---------------------------------------------------------------------------
# The food room
# ---------------------------------------------------------------------------

FIGURE_ROOM = "dualtask_env_figure_room.xml"


class TestFoodRoom:
    """The room is stated by the world file, not inferred from the AOI.

    ``ENV_dual_task.xml`` is scenario 1 only (its ``fitness_function`` is
    ``SingleGoalPoint`` and it carries no room walls), so its ``AOIRectangle``
    is a distance normaliser rather than a room. The measured room comes from
    the papers' figures and is stated explicitly as ``<FoodRoom>``.
    """

    def test_figure_room_is_square_and_stated_explicitly(self):
        env = DualTaskEnvV0(env_file=FIGURE_ROOM, scenario="food_gathering")
        assert env.env.food_room == (250.0, 496.0, 190.0, 190.0)
        assert env.food_room == env.env.food_room
        # the AOI is left exactly as Risi wrote it
        assert env.env.aoi_rectangle == (106.0, 416.0, 479.0, 350.0)
        env.close()

    def test_room_walls_and_centre_follow_the_food_room(self):
        env = DualTaskEnvV0(env_file=FIGURE_ROOM, scenario="food_gathering")
        assert len(env.room_walls) == 4
        xs = [c for w in env.room_walls for c in (w.ax, w.bx)]
        ys = [c for w in env.room_walls for c in (w.ay, w.by)]
        assert (min(xs), max(xs)) == (250.0, 440.0)
        assert (min(ys), max(ys)) == (496.0, 686.0)
        assert env.room_center == (345.0, 591.0)
        # the paper: the agent "begins at the center"
        env.reset(seed=0)
        assert env.env.robot.location == pytest.approx(env.room_center)
        env.close()

    def test_each_scenario_normalises_by_its_own_rectangle(self):
        """Navigation by the world's AOI diagonal, food by the room's.

        Sharing one normaliser collapses the navigation gradient to zero
        beyond the room diagonal, which is far shorter than the corridor.
        """
        nav = DualTaskEnvV0(env_file=FIGURE_ROOM, scenario="navigation")
        food = DualTaskEnvV0(env_file=FIGURE_ROOM, scenario="food_gathering")
        assert nav._max_distance["navigation"] == pytest.approx(math.hypot(479, 350))
        assert food._max_distance["food_gathering"] == pytest.approx(
            math.hypot(190, 190)
        )
        # start-of-episode navigation fitness matches Risi's engine
        nav.reset(seed=0)
        assert nav._scenario_fitness() == pytest.approx(0.576, abs=1e-3)
        nav.close()
        food.close()

    def test_absent_food_room_falls_back_to_the_aoi_and_warns(self):
        with pytest.warns(RuntimeWarning, match="states no <FoodRoom>"):
            env = DualTaskEnvV0(env_file="dualtask_env.xml", scenario="food_gathering")
        assert env.food_room == env.env.aoi_rectangle
        env.close()

    def test_wall_margin_scales_with_the_room(self):
        """An absolute 50 would confine food to the middle of a small room."""
        assert food_wall_margin(479, 350) == pytest.approx(50.0)  # unchanged
        assert food_wall_margin(190, 190) == pytest.approx(28.5)

    def test_random_food_spans_the_measured_room(self):
        env = DualTaskEnvV0(
            env_file=FIGURE_ROOM, scenario="food_gathering", food_placement="random"
        )
        x, y, w, h = env.food_room
        margin = food_wall_margin(w, h)
        for seed in range(20):
            env.reset(seed=seed)
            for food in env._episode_foods:
                assert x + margin <= food.x <= x + w - margin
                assert y + margin <= food.y <= y + h - margin
        env.close()


# ---------------------------------------------------------------------------
# The C# engine's options
# ---------------------------------------------------------------------------


def _foods(env):
    return [(f.x, f.y) for f in env._episode_foods]


class TestRunFoodPlacement:
    """``food_placement="run"``: the engine's one circuit per run."""

    def test_first_item_is_the_files_and_the_rest_are_drawn_at_whole_units(self):
        env = DualTaskEnvV0(
            env_file=FIGURE_ROOM, scenario="food_gathering", food_placement="run"
        )
        env.reset(seed=5)
        foods = _foods(env)
        assert foods[0] == (276.0, 551.0)
        x, y, w, h = env.food_room
        margin = food_wall_margin(w, h)
        for fx, fy in foods[1:]:
            assert fx == round(fx) and fy == round(fy)
            assert x + margin - 0.5 <= fx <= x + w - margin + 0.5
            assert y + margin - 0.5 <= fy <= y + h - margin + 0.5
        assert foods[1:] != [(366.0, 528.0), (289.0, 640.0), (366.0, 612.0)]
        env.close()

    def test_the_circuit_is_kept_for_the_life_of_the_environment(self):
        """Unlike "random", a later reset does not redraw, whatever its seed."""
        env = DualTaskEnvV0(
            env_file=FIGURE_ROOM, scenario="food_gathering", food_placement="run"
        )
        env.reset(seed=5)
        first = _foods(env)
        for seed in (None, 5, 6):
            env.reset(seed=seed, options={"scenario": "navigation"})
            env.reset(seed=seed, options={"scenario": "food_gathering"})
            assert _foods(env) == first
        assert env.step(np.zeros(3, dtype=np.float32))[4]["food_positions"] == first
        env.close()

    def test_the_first_seed_chooses_the_circuit(self):
        circuits = []
        for seed in (5, 5, 6):
            env = DualTaskEnvV0(
                env_file=FIGURE_ROOM, scenario="food_gathering", food_placement="run"
            )
            env.reset(seed=seed)
            circuits.append(_foods(env))
            env.close()
        assert circuits[0] == circuits[1] != circuits[2]


class TestFoodPositions:
    """``food_positions``: a circuit handed in, e.g. the one a C# run drew."""

    CIRCUIT = [(276, 551), (383, 532), (341, 612), (327, 564)]

    @pytest.mark.parametrize("placement", ["fixed", "run"])
    def test_given_positions_replace_the_files_and_the_draw(self, placement):
        env = DualTaskEnvV0(
            env_file=FIGURE_ROOM,
            scenario="food_gathering",
            food_placement=placement,
            food_positions=self.CIRCUIT,
        )
        for seed in (0, 1):
            env.reset(seed=seed)
            assert _foods(env) == [(float(x), float(y)) for x, y in self.CIRCUIT]
        env.close()

    def test_rejected_with_random_placement(self):
        with pytest.raises(ValueError, match="food_positions"):
            DualTaskEnvV0(
                env_file=FIGURE_ROOM,
                food_placement="random",
                food_positions=self.CIRCUIT,
            )

    @pytest.mark.parametrize(
        "positions",
        [CIRCUIT[:3], CIRCUIT[:3] + [(100, 100)]],
        ids=["three", "outside the room"],
    )
    def test_must_be_four_points_inside_the_room(self, positions):
        with pytest.raises(ValueError, match="food_positions"):
            DualTaskEnvV0(env_file=FIGURE_ROOM, food_positions=positions)


class TestEngineOptions:
    """turn_rate, arithmetic and the preset, as DualTask-v0 options."""

    def test_defaults_are_unchanged(self):
        with pytest.warns(RuntimeWarning, match="FoodRoom"):
            env = DualTaskEnvV0()
        assert (
            env.env_file,
            env.max_steps,
            env.food_placement,
            env.radar_model,
            env.turn_rate,
            env.arithmetic,
        ) == (
            "dualtask_env.xml",
            DEFAULT_EVALUATION_STEPS,
            "fixed",
            "corrected",
            "reference",
            "corrected",
        )
        env.close()

    @pytest.mark.parametrize("scenario", ["navigation", "food_gathering"])
    def test_default_trajectory_is_unchanged(self, scenario):
        """Pinned from the release before the options existed (commit 3977bed)."""
        expected = {
            "navigation": (281.79003003670977, 329.5150920258541),
            "food_gathering": (416.84993124757676, 456.6406548413422),
        }[scenario]
        with pytest.warns(RuntimeWarning, match="FoodRoom"):
            env = DualTaskEnvV0(scenario=scenario)
        rng = np.random.default_rng(12345)
        env.reset(seed=0)
        for _ in range(300):
            env.step(rng.random(3).astype(np.float32))
        assert env.env.robot.location == expected
        assert env.env.robot.heading == -0.5455148653712018
        env.close()

    def test_options_reach_the_robot_and_survive_reset(self):
        env = DualTaskEnvV0(
            env_file=FIGURE_ROOM, turn_rate="paper", arithmetic="reference"
        )
        for scenario in ("navigation", "food_gathering"):
            env.reset(seed=0, options={"scenario": scenario})
            assert env.env.robot.turn_rate == "paper"
            assert env.env.robot.arithmetic == "reference"
            assert env.env.robot.heading == -4.71
        env.close()

    def test_reference_arithmetic_normalises_in_single_precision(self):
        """Environment.maxDistance is a float field in the engine."""
        env = DualTaskEnvV0(env_file=FIGURE_ROOM, arithmetic="reference")
        assert env._max_distance == {
            "navigation": 593.24615478515625,
            "food_gathering": 268.70059204101563,
        }
        env.close()

    def test_engine_preset_sets_the_engine_options(self):
        env = _unwrapped("DualTask-v0", preset="engine_paper")
        assert (
            env.env_file,
            env.max_steps,
            env.food_placement,
            env.radar_model,
            env.turn_rate,
            env.arithmetic,
        ) == (
            FIGURE_ROOM,
            455,
            "run",
            "reference",
            "paper",
            "reference",
        )
        assert env.food_room == (250.0, 496.0, 190.0, 190.0)
        env.close()

    def test_an_explicit_option_overrides_the_preset(self):
        env = _unwrapped(
            "DualTask-v0",
            preset="engine_paper",
            food_placement="fixed",
            max_steps=100,
            radar_model="corrected",
        )
        assert (env.food_placement, env.max_steps, env.radar_model) == (
            "fixed",
            100,
            "corrected",
        )
        assert env.arithmetic == "reference"
        env.close()

    @pytest.mark.parametrize(
        "option, value",
        [("preset", "engine"), ("turn_rate", "fast"), ("arithmetic", "approximate")],
    )
    def test_rejects_unknown_options(self, option, value):
        with pytest.raises(ValueError, match=option):
            DualTaskEnvV0(env_file=FIGURE_ROOM, **{option: value})

    def test_pickling_keeps_the_options(self):
        import pickle

        env = gym.make(
            "DualTask-v0",
            preset="engine_paper",
            scenario="food_gathering",
            food_positions=TestFoodPositions.CIRCUIT,
        )
        loaded = pickle.loads(pickle.dumps(env))
        assert loaded.unwrapped.arithmetic == "reference"
        obs1, _ = env.reset(seed=1)
        obs2, _ = loaded.reset(seed=1)
        np.testing.assert_array_equal(obs1, obs2)
        assert _foods(loaded.unwrapped) == _foods(env.unwrapped)
        env.close()
        loaded.close()
