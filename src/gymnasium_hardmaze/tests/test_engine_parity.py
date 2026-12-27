"""Parity with the C# engine, against trajectories recorded from it.

``data/engine_traces.json.gz`` holds seven episodes run by the C# engine
(Risi's ES-HyperNEAT release as built in the k2-es-hyperneat repository,
commit d546413, under Mono 6.8): three evolved controllers on the hard maze
with ``PIESLICE=corrected TURNSPEED=paper``, and two on both scenarios of the
dual task with ``PIESLICE=shipped TURNSPEED=paper DUALTASK_FOOD=run``. The
engine was instrumented to write, for every step, the sensor readings it
handed the controller, the three motor outputs it got back, and the robot's
position, heading and fitness after the move; ``data/engine_trace.patch`` is
that instrumentation. Each row of an episode's ``steps`` is::

    left, forward, right,          the motor outputs (single precision)
    obs0 .. obs8,                  the readings those outputs answered
    x, y, heading, collided,       the robot after the move
    fitness                        the fitness function's value after the move

The heading is the engine's, which turns clockwise for a positive angle; this
package turns the other way, so the engine's heading is minus ours.

The tests replay the recorded outputs into an environment made with
``preset="engine_paper"`` and require, over every step of every episode:

* each observation equal to the engine's, exactly (both are float32);
* the position within ``POSE_TOLERANCE`` units on each axis and the heading
  within ``POSE_TOLERANCE`` radians;
* the fitness within ``FITNESS_TOLERANCE``.

They do not depend on any controller: the outputs are replayed, not computed.
"""

import gzip
import json
import warnings
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

import gymnasium_hardmaze  # noqa: F401


def _unwrapped(*args: Any, **kwargs: Any) -> Any:
    """Make an environment and return it unwrapped, untyped for attribute access."""
    return gym.make(*args, **kwargs).unwrapped


# The agreement actually observed is ~1e-13: the arithmetic is the engine's,
# and what is left is the engine's 15-to-17 digit printing of its doubles.
POSE_TOLERANCE = 1e-9
FITNESS_TOLERANCE = 1e-9

TRACES = json.loads(
    gzip.decompress(
        (Path(__file__).parent / "data" / "engine_traces.json.gz").read_bytes()
    )
)
MAZE = {episode["genome"]: episode for episode in TRACES["maze"]}
DUAL = {(episode["genome"], episode["scenario"]): episode for episode in TRACES["dual"]}


def replay(env, episode, **reset_kwargs):
    """Replay an engine episode; return (steps taken, summed reward, last flags).

    Asserts the per-step agreement described in the module docstring.
    """
    env = env.unwrapped
    observation, _ = env.reset(seed=0, **reset_kwargs)
    robot = env.env.robot
    x, y, heading = episode["start"]
    assert robot.location == (x, y)
    assert -robot.heading == heading

    total = 0.0
    for taken, row in enumerate(episode["steps"], start=1):
        action = np.array(row[0:3], dtype=np.float32)
        readings = np.array(row[3:12], dtype=np.float32)
        x, y, heading, _collided, fitness = row[12:17]

        np.testing.assert_array_equal(observation, readings, err_msg=f"step {taken}")
        observation, reward, terminated, truncated, info = env.step(action)
        total += float(reward)

        robot = env.env.robot
        assert robot.location == pytest.approx((x, y), abs=POSE_TOLERANCE), taken
        assert -robot.heading == pytest.approx(heading, abs=POSE_TOLERANCE), taken
        assert info["fitness"] == pytest.approx(fitness, abs=FITNESS_TOLERANCE), taken
        if terminated or truncated:
            break
    return taken, total, terminated, truncated


# ---------------------------------------------------------------------------
# The hard maze
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("genome", sorted(MAZE))
def test_maze_follows_the_engine_step_for_step(genome):
    episode = MAZE[genome]
    env = gym.make("HardMaze-v0", preset="engine_paper")
    taken, total, terminated, truncated = replay(env, episode)
    # None of the recorded controllers reaches the goal, so the episode runs
    # the engine's full 455 steps and ends by truncation on the last.
    assert taken == len(episode["steps"]) == 455
    assert truncated and not terminated
    assert total == pytest.approx(episode["fitness"], abs=FITNESS_TOLERANCE)
    env.close()


def test_maze_fixture_covers_collisions_and_every_wedge():
    """The replay is only a test of what the recorded episodes exercise."""
    steps = [row for episode in TRACES["maze"] for row in episode["steps"]]
    assert sum(row[15] for row in steps) > 50  # steps undone by a wall
    assert {tuple(row[8:12]).index(1.0) for row in steps} == {0, 1, 2, 3}
    assert any(0.25 < row[3 + i] < 1.0 for row in steps for i in range(5))
    assert any(row[3 + i] == 0.0 for row in steps for i in range(5))


@pytest.mark.parametrize(
    "override",
    [
        {"radar_model": "corrected"},
        {"turn_rate": "reference"},
        {"arithmetic": "corrected"},
    ],
    ids=lambda override: "{}={}".format(*next(iter(override.items()))),
)
def test_maze_needs_every_engine_option(override):
    """Each option of the preset is load-bearing: without it the replay fails.

    Genome 211 is the controller whose pie slice changes one step early at
    step 252 under the default models.
    """
    env = gym.make("HardMaze-v0", preset="engine_paper", **override)
    with pytest.raises(AssertionError):
        replay(env, MAZE[211])
    env.close()


def test_maze_default_models_drift_from_the_engine():
    """Why the preset exists: the default maze is close to the engine's, not it.

    Replaying the engine's outputs for genome 211 with only the turn rate
    matched, the robot ends tens of units from where the engine put it.
    """
    env = _unwrapped("HardMaze-v0", turn_rate="paper")
    env.reset(seed=0)
    for row in MAZE[211]["steps"]:
        env.step(np.array(row[0:3], dtype=np.float32))
    x, y = MAZE[211]["steps"][-1][12:14]
    assert np.hypot(env.env.robot.location[0] - x, env.env.robot.location[1] - y) > 1.0
    env.close()


# ---------------------------------------------------------------------------
# The dual task
# ---------------------------------------------------------------------------


def dual_env():
    return gym.make(
        "DualTask-v0",
        preset="engine_paper",
        food_positions=TRACES["food_positions"],
    )


@pytest.mark.parametrize("genome, scenario", sorted(DUAL))
def test_dual_task_follows_the_engine_step_for_step(genome, scenario):
    episode = DUAL[genome, scenario]
    env = dual_env()
    taken, total, terminated, truncated = replay(
        env, episode, options={"scenario": scenario}
    )
    assert total == pytest.approx(episode["fitness"], abs=FITNESS_TOLERANCE)
    if terminated:
        # The engine does not stop on success: it keeps stepping with the
        # fitness pinned at 1. The rest of its episode has nothing to compare.
        assert episode["fitness"] == 1.0
        assert all(row[16] == 1.0 for row in episode["steps"][taken - 1 :])
    else:
        assert truncated and taken == len(episode["steps"]) == 455
    env.close()


def test_dual_task_fitness_is_the_engines_average():
    """A genome's fitness is the mean of its two scenarios, as the engine scores it."""
    env = dual_env()
    for genome in sorted({genome for genome, _ in DUAL}):
        scores = [
            replay(env, DUAL[genome, scenario], options={"scenario": scenario})[1]
            for scenario in ("navigation", "food_gathering")
        ]
        expected = DUAL[genome, "navigation"]["genome_fitness"]
        assert sum(scores) / 2 == pytest.approx(expected, abs=FITNESS_TOLERANCE)
    env.close()


def test_dual_task_fixture_covers_eating_and_finishing():
    foods_eaten = {
        genome: max(int(row[16] * 4 + 1e-9) for row in episode["steps"])
        for (genome, scenario), episode in DUAL.items()
        if scenario == "food_gathering"
    }
    assert foods_eaten == {247: 4, 309: 3}
    # navigation keeps the pie slices dark; food gathering lights exactly one
    for (_, scenario), episode in DUAL.items():
        lit = {sum(row[8:12]) for row in episode["steps"]}
        assert lit == ({0.0} if scenario == "navigation" else {1.0})


@pytest.mark.parametrize(
    "override",
    [
        {"radar_model": "corrected"},
        {"turn_rate": "reference"},
        {"arithmetic": "corrected"},
        {"max_steps": 454},
        {"env_file": "dualtask_env.xml", "food_positions": None},
    ],
    ids=["radar_model", "turn_rate", "arithmetic", "max_steps", "env_file"],
)
def test_dual_task_needs_every_engine_option(override):
    options = {"preset": "engine_paper", "food_positions": TRACES["food_positions"]}
    options.update(override)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the default world file warns
        env = gym.make("DualTask-v0", **options)
    with pytest.raises(AssertionError):
        episode = DUAL[309, "food_gathering"]
        taken, total, _, _ = replay(
            env, episode, options={"scenario": "food_gathering"}
        )
        assert taken == len(episode["steps"])
    env.close()


def test_dual_task_needs_the_runs_own_food():
    """The circuit is the C# run's draw; another circuit is another task."""
    env = gym.make("DualTask-v0", preset="engine_paper")
    with pytest.raises(AssertionError):
        replay(env, DUAL[309, "food_gathering"], options={"scenario": "food_gathering"})
    env.close()
