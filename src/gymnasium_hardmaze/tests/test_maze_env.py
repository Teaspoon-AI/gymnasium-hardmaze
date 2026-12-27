"""Basic tests for the maze environment."""

from typing import Any

import gymnasium as gym
import numpy as np
import pytest  # noqa: F401

import gymnasium_hardmaze  # noqa: F401


def _unwrapped(*args: Any, **kwargs: Any) -> Any:
    """Make an environment and return it unwrapped, untyped for attribute access."""
    return gym.make(*args, **kwargs).unwrapped


def test_environment_creation():
    """Test that the environment can be created."""
    env = gym.make("HardMaze-v0")
    assert env is not None
    env.close()


def test_reset_and_step():
    """Test that reset and step functions work properly."""
    env = gym.make("HardMaze-v0")
    observation, info = env.reset(seed=42)

    # Check observation shape
    assert observation.shape == env.observation_space.shape

    # Take a random action
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

    # Check return values
    assert observation.shape == env.observation_space.shape
    assert isinstance(reward, (int, float))
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)

    env.close()


def test_determinism():
    """Test that the environment is deterministic with a fixed seed."""
    env1 = gym.make("HardMaze-v0")
    env2 = gym.make("HardMaze-v0")

    # Reset both environments with the same seed
    obs1, _ = env1.reset(seed=123)
    obs2, _ = env2.reset(seed=123)

    # Check that initial observations are the same
    np.testing.assert_array_equal(obs1, obs2)

    # Take the same actions and check for same results
    for _ in range(10):
        action = np.array([0.1, 0.2, 0.3], dtype=np.float32)

        obs1, reward1, term1, trunc1, info1 = env1.step(action)
        obs2, reward2, term2, trunc2, info2 = env2.step(action)

        np.testing.assert_array_equal(obs1, obs2)
        assert reward1 == reward2
        assert term1 == term2
        assert trunc1 == trunc2

    env1.close()
    env2.close()


def test_pickling_roundtrip():
    import pickle

    import gymnasium as gym

    env = gym.make("HardMaze-v0")
    dumped = pickle.dumps(env)  # should not raise
    loaded = pickle.loads(dumped)
    obs1, _ = env.reset(seed=123)
    obs2, _ = loaded.reset(seed=123)
    np.testing.assert_array_equal(obs1, obs2)
    env.close()
    loaded.close()


# -- options and presets -------------------------------------------------------


def test_default_options_are_the_corrected_models():
    env = _unwrapped("HardMaze-v0")
    assert (env.radar_model, env.turn_rate, env.arithmetic, env.max_steps) == (
        "corrected",
        "reference",
        "corrected",
        None,
    )
    assert env.env.robot.radar_model == "corrected"
    env.close()


def test_default_trajectory_is_unchanged():
    """Pinned from the release before the options existed (commit 3977bed)."""
    env = _unwrapped("HardMaze-v0")
    rng = np.random.default_rng(12345)
    env.reset(seed=0)
    total = 0.0
    for _ in range(300):
        _, reward, _, _, _ = env.step(rng.random(3).astype(np.float32))
        total += float(reward)
    assert env.env.robot.location == (236.09187724333034, 245.23111675537334)
    assert env.env.robot.heading == -0.5455148653712018
    assert total == 0.8305503000070229
    env.close()


def test_options_reach_the_robot_and_survive_reset():
    """Environment.reset() rebuilds the robot, so the models must persist."""
    env = _unwrapped(
        "HardMaze-v0",
        radar_model="reference_radians",
        turn_rate="paper",
        arithmetic="reference",
    )
    for _ in range(2):
        env.reset(seed=0)
        robot = env.env.robot
        assert (robot.radar_model, robot.turn_rate, robot.arithmetic) == (
            "reference_radians",
            "paper",
            "reference",
        )
        assert robot.heading == -4.71
    env.close()


def test_never_truncates_without_max_steps():
    env = gym.make("HardMaze-v0")
    env.reset(seed=0)
    idle = np.zeros(3, dtype=np.float32)
    assert not any(env.step(idle)[3] for _ in range(600))
    env.close()


def test_max_steps_truncates_on_that_step():
    env = gym.make("HardMaze-v0", max_steps=5)
    for _ in range(2):  # the count restarts with the episode
        env.reset(seed=0)
        idle = np.zeros(3, dtype=np.float32)
        flags = [env.step(idle)[3] for _ in range(5)]
        assert flags == [False, False, False, False, True]
    env.close()


def test_info_reports_the_fitness_the_rewards_sum_to():
    env = gym.make("HardMaze-v0")
    env.reset(seed=0)
    total = 0.0
    for _ in range(50):
        _, reward, _, _, info = env.step(np.array([0.2, 1.0, 0.4], dtype=np.float32))
        total += float(reward)
        assert info["fitness"] == pytest.approx(total, abs=1e-12)
    assert info["steps"] == 50
    env.close()


def test_engine_preset_sets_the_engine_options():
    env = _unwrapped("HardMaze-v0", preset="engine_paper")
    assert (env.radar_model, env.turn_rate, env.arithmetic, env.max_steps) == (
        "reference_radians",
        "paper",
        "reference",
        455,
    )
    env.close()


def test_an_explicit_option_overrides_the_preset():
    env = _unwrapped(
        "HardMaze-v0", preset="engine_paper", radar_model="corrected", max_steps=100
    )
    assert (env.radar_model, env.turn_rate, env.arithmetic, env.max_steps) == (
        "corrected",
        "paper",
        "reference",
        100,
    )
    env.close()


@pytest.mark.parametrize(
    "option, value",
    [
        ("preset", "engine"),
        ("radar_model", "ultrasound"),
        ("turn_rate", "fast"),
        ("arithmetic", "approximate"),
        ("max_steps", 0),
    ],
)
def test_rejects_unknown_options(option, value):
    with pytest.raises(ValueError, match=option):
        gym.make("HardMaze-v0", **{option: value})


def test_pickling_keeps_the_options():
    import pickle

    env = gym.make("HardMaze-v0", preset="engine_paper", max_steps=7)
    loaded = pickle.loads(pickle.dumps(env))
    assert loaded.unwrapped.arithmetic == "reference"
    assert loaded.unwrapped.max_steps == 7
    obs1, _ = env.reset(seed=1)
    obs2, _ = loaded.reset(seed=1)
    np.testing.assert_array_equal(obs1, obs2)
    env.close()
    loaded.close()


if __name__ == "__main__":
    test_environment_creation()
    test_reset_and_step()
    test_determinism()
    print("All tests passed!")
