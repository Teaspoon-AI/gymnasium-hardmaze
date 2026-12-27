"""Dual task environment: navigation and food gathering with one body.

The dual task of Risi & Stanley, *An Enhanced Hypercube-Based Encoding for
Evolving the Placement, Density, and Connectivity of Neurons* (Artificial Life
18(4), 2012, Section 6; also GECCO 2011), pairs two independent scenarios that
share the maze robot:

* **Navigation** -- drive from a start point to a goal point through a small
  walled corridor, sensing only with the five rangefinders. The pie-slice
  radars stay dark: in this domain they are food sensors, and there is no
  food. Fitness is ``f_nav = 1 - d_g``, where ``d_g`` is the distance to the
  goal at the end of the evaluation, scaled into [0, 1]; reaching the goal
  scores exactly 1.0.
* **Food gathering** -- start at the centre of a walled room in which one
  piece of food exists at a time, up to four in sequence. The radars act as a
  compass toward the current food item; the rangefinders see only the room's
  boundary. Fitness is ``f_food = (n + (1 - d_f)) / 4`` with ``n`` the number
  of food items collected and ``d_f`` the scaled distance to the next item at
  the end of the evaluation; collecting all four scores exactly 1.0.

The paper evaluates a controller on both scenarios and averages the two
fitness values; the domain is solved at a combined fitness of 1.0. This
environment exposes one scenario per episode -- select it with
``reset(options={"scenario": ...})`` or the constructor -- and reports the
scenario's fitness components in ``info`` so callers can combine them.

Where the geometry comes from
-----------------------------

``ENV_dual_task.xml`` was provided by Sebastian Risi, but it is **scenario 1
only**. Its own ``<name>`` field records it as
``...\\SeperateTasks_COMBINED\\commandline\\bin\\Debug\\LEFT_RIGHT.xml`` and its
``<fitness_function>`` is ``SingleGoalPoint`` -- pure navigation. It carries
the nine corridor walls and **no room walls at all**. The food scenario's world
was never released.

So the corridor, start and goal points are his; the room is not. Earlier
versions of this module took the file's ``AOIRectangle`` (479 x 350) to be the
room and synthesised four walls around it. That was an inference, not a reading
of the source: in Risi's engine ``AOIRectangle`` is a general area-of-interest
rectangle -- draggable in the visualiser, read by ``SpreadFitness`` and
``WallCoverageFitness``, and above all the thing ``Environment.loadEnvironment``
derives ``maxDistance`` from, recomputing it as the rectangle's diagonal on
every load and discarding whatever the file stored. It is a distance
normaliser, not a room.

The room is recoverable from the papers' figures instead. Figure 6b (ALife) and
Figure 5.4b (thesis) both draw it, and the robot in the same panel is a known
21 units across (``defaultRobotSize`` 10.5). The two panels are *not* drawn at a
common scale, so each must be calibrated by its own agent icon: the ALife figure
gives 184 units square, the thesis 186 x 192. The same method recovers this
file's corridor to within 5%, which is what licenses it. A world file states the
room explicitly as ``<FoodRoom>``; ``dualtask_env_figure_room.xml`` is
``ENV_dual_task.xml`` plus that element at 190 x 190.

Two consequences worth knowing:

* **Each scenario normalises by its own rectangle**, mirroring
  ``loadEnvironment`` running once per environment file: navigation by the
  world's ``AOIRectangle`` diagonal (593.246), food gathering by the room's
  (268.701). Sharing one normaliser -- which a single world file invites --
  collapses the navigation gradient to zero beyond the room's diagonal.
* The file's ``POIPosition`` list holds four in-room positions plus a copy of
  the navigation goal. Those four are ``food_placement="fixed"``, which keeps
  evaluations reproducible; the paper states food "is placed at another random
  location once consumed by the agent", which ``food_placement="random"``
  implements by drawing uniformly inside the room.

Reconstructed values, stated as such because the original experiment
configuration was never released: the evaluation time reuses the platform's
shipped maze default (45 s at a 0.099 s timestep, 454 steps per scenario);
the goal radius is 15 units, from the ``SingleGoalPoint`` fitness function
the environment file names; the food radius is 20 units, the platform's
point-of-interest radius.
"""

import warnings
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils.ezpickle import EzPickle

from .components.point_of_interest import PointOfInterest
from .components.wall import Wall
from .environment import Environment

# Where each episode's food comes from: the world file's four positions, or
# a fresh uniform draw inside the room (the paper's stated rule).
FOOD_PLACEMENTS = ("fixed", "random")

# Keep randomly drawn food clear of the room walls, so the robot (radius 10.5)
# can centre itself on a food (radius 20) without touching one. Proportional
# rather than absolute, because an absolute 50 swallows a small room: at a
# 479 x 350 room this evaluates to 0.15 * 350 = 52.5, capped back to 50, which
# leaves every previously banked run unchanged.
FOOD_WALL_MARGIN = 50.0
FOOD_WALL_MARGIN_FRACTION = 0.15


def food_wall_margin(width: float, height: float) -> float:
    """Inset for randomly drawn food, for a room of this size."""
    return min(FOOD_WALL_MARGIN, FOOD_WALL_MARGIN_FRACTION * min(width, height))

# Radius within which the navigation goal counts as reached. From the
# SingleGoalPoint fitness function named by ENV_dual_task.xml.
GOAL_RADIUS = 15.0

# Radius within which a food item counts as eaten. The platform's
# point-of-interest radius; the food positions are the file's POIs.
FOOD_RADIUS = 20.0

# Steps per scenario: the platform's shipped evaluation time (45 s) over its
# timestep (0.099 s), as in the hard maze experiment configuration.
DEFAULT_EVALUATION_STEPS = int(45.0 / 0.099)

SCENARIOS = ("navigation", "food_gathering")


class DualTaskEnvV0(gym.Env, EzPickle):
    """The dual task: navigation or food gathering, one scenario per episode.

    ## Action Space

    `Box(0, 1, (3,), float32)`: `[left_motor, forward_thrust, right_motor]`,
    identical to `HardMaze-v0`. The robot moves ``20 * forward`` units per
    step and turns by ``(left - right) * 18`` degrees.

    ## Observation Space

    `Box(0, 1, (9,), float32)`: five rangefinders followed by four pie-slice
    radar wedges, identical in layout to `HardMaze-v0`. In the navigation
    scenario the radar wedges are always 0 (they sense food, and there is
    none); in the food-gathering scenario exactly one wedge is 1, pointing at
    the current food item.

    ## Rewards

    Per-step deltas of the scenario's fitness, so the episode's reward sum
    equals the paper's scenario fitness: ``1 - d_g`` (navigation, 1.0 on
    reaching the goal) or ``(n + (1 - d_f)) / 4`` (food gathering, 1.0 once
    all four items are collected). Combine the two scenarios' sums yourself --
    the paper averages them.

    ## Episode End

    `terminated` when the goal is reached (navigation) or the fourth food
    item is collected (food gathering); `truncated` after 454 steps (45 s at
    the 0.099 s timestep).

    ## Arguments

    - `scenario`: `"navigation"` or `"food_gathering"`; also selectable per
      episode via `reset(options={"scenario": ...})`.
    - `env_file`: World file; defaults to Risi's `dualtask_env.xml`.
    - `max_steps`: Steps per scenario before truncation.
    - `food_placement`: `"fixed"` (the file's four positions, reproducible)
      or `"random"` (uniform inside the room each episode, the paper's rule).
    - `radar_model`: `"corrected"` (a clean food compass) or `"reference"`
      (the original's scrambled pie-slice sensor).
    """

    metadata = {"render_modes": [], "render_fps": 30}

    def __init__(
        self,
        env_file: str = "dualtask_env.xml",
        scenario: str = "navigation",
        max_steps: int = DEFAULT_EVALUATION_STEPS,
        render_mode: Optional[str] = None,
        food_placement: str = "fixed",
        radar_model: str = "corrected",
    ):
        """Initialize the dual task environment.

        Args:
            env_file: Path to the XML environment file.
            scenario: Which scenario this episode runs, ``"navigation"`` or
                ``"food_gathering"``; also selectable per episode through
                ``reset(options={"scenario": ...})``.
            max_steps: Steps per scenario before truncation.
            render_mode: Rendering mode; not implemented for this env.
            food_placement: ``"fixed"`` replays the world file's four food
                positions; ``"random"`` draws them uniformly inside the room
                each episode, which is what the paper describes.
            radar_model: ``"corrected"`` (a clean food compass) or
                ``"reference"`` (the original's degrees-as-radians sensor,
                which the published champions were evolved against).

        Raises:
            ValueError: If ``scenario`` or ``food_placement`` is unknown, or
                the world file lacks the room rectangle or distance
                normaliser a dual-task world needs.
            NotImplementedError: If a render mode is requested.
        """
        EzPickle.__init__(
            self,
            env_file,
            scenario,
            max_steps,
            render_mode,
            food_placement,
            radar_model,
        )
        if scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenario!r}")
        if food_placement not in FOOD_PLACEMENTS:
            raise ValueError(
                f"food_placement must be one of {FOOD_PLACEMENTS}, "
                f"got {food_placement!r}"
            )
        if render_mode is not None:
            raise NotImplementedError("DualTask-v0 does not render yet")
        self.env_file = env_file
        self.scenario = scenario
        self.max_steps = int(max_steps)
        self.render_mode = render_mode
        self.food_placement = food_placement
        self.radar_model = radar_model

        self.env = Environment(self.env_file, radar_model=radar_model)
        if self.env.aoi_rectangle is None:
            raise ValueError(f"{env_file} has no AOIRectangle; not a dual-task world")
        if self.env.max_distance <= 0.0:
            raise ValueError(f"{env_file} has no maxDistance; not a dual-task world")

        # The food room. A world file states it as <FoodRoom>; older files do
        # not, and for those we fall back to the AOIRectangle, which is how
        # every result before 2026-08-27 was produced. That fallback is not a
        # reading of the source -- see the module docstring -- so it warns.
        self.food_room: Tuple[float, float, float, float]
        if self.env.food_room is not None:
            self.food_room = self.env.food_room
        else:
            self.food_room = self.env.aoi_rectangle
            warnings.warn(
                f"{env_file} states no <FoodRoom>; falling back to its "
                f"AOIRectangle {self.env.aoi_rectangle} as the food room. In "
                "Risi's engine the AOI is a distance normaliser, not a room, "
                "so this is a guess and it is 4.6x too large against the room "
                "his figures draw. Use dualtask_env_figure_room.xml for the "
                "measured room.",
                RuntimeWarning,
                stacklevel=2,
            )

        self.corridor_walls: List[Wall] = list(self.env.walls)
        self.room_walls: List[Wall] = self._room_boundary(self.food_room)
        self.foods: List[PointOfInterest] = self._food_sequence()
        if len(self.foods) != 4:
            raise ValueError(
                f"expected 4 food positions inside the room, found {len(self.foods)}"
            )

        x, y, w, h = self.food_room
        self.room_center: Tuple[float, float] = (x + w / 2.0, y + h / 2.0)

        # Each scenario normalises distance by its own rectangle's diagonal,
        # because that is what Environment.loadEnvironment does per environment
        # file: navigation by the world's AOIRectangle, food gathering by the
        # room. Sharing one normaliser across both -- which is what a single
        # world file invites -- makes the navigation gradient collapse to zero
        # beyond the room's diagonal.
        ax, ay, aw, ah = self.env.aoi_rectangle
        self._max_distance = {
            "navigation": float(np.hypot(aw, ah)),
            "food_gathering": float(np.hypot(w, h)),
        }

        self.action_space = spaces.Box(low=0, high=1, shape=(3,), dtype=np.float32)
        num_sensors = len(self.env.robot.rangefinders) + len(self.env.robot.radars)
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(num_sensors,), dtype=np.float32
        )

        self.time_step = 0.099
        self._steps = 0
        self._foods_eaten = 0
        self._reached_goal = False
        self._previous_fitness = 0.0

    # ------------------------------------------------------------------
    # World derivation
    # ------------------------------------------------------------------
    def _room_boundary(self, rect: Tuple[float, float, float, float]) -> List[Wall]:
        """The food room's four boundary walls.

        The environment file stores the room only as its AOIRectangle; figure
        6b of the paper draws it as a closed box, so the boundary is realised
        as four walls the rangefinders can see and the robot collides with.
        """
        x, y, w, h = rect
        return [
            Wall(x, y, x + w, y),
            Wall(x + w, y, x + w, y + h),
            Wall(x + w, y + h, x, y + h),
            Wall(x, y + h, x, y),
        ]

    def _draw_foods(self) -> List[PointOfInterest]:
        """This episode's four food positions.

        ``fixed`` replays the world file's sequence; ``random`` draws each
        position uniformly inside the room, inset by
        :data:`FOOD_WALL_MARGIN`. Drawing all four up front is equivalent to
        the paper's "placed at another random location once consumed":
        the agent only ever perceives the current one, and the draws are
        independent of where it happens to be when it eats.

        Randomness comes from ``self.np_random``, so a seeded ``reset``
        reproduces an episode exactly.
        """
        if self.food_placement == "fixed":
            return list(self.foods)

        x, y, w, h = self.food_room
        margin = food_wall_margin(w, h)
        return [
            PointOfInterest(
                float(self.np_random.uniform(x + margin, x + w - margin)),
                float(self.np_random.uniform(y + margin, y + h - margin)),
            )
            for _ in range(len(self.foods))
        ]

    def _food_sequence(self) -> List[PointOfInterest]:
        """The four food positions, in file order.

        The file's POI list also carries a copy of the navigation goal;
        membership in the room rectangle is what separates food from goal.
        """
        x, y, w, h = self.food_room
        return [
            poi for poi in self.env.pois if x <= poi.x <= x + w and y <= poi.y <= y + h
        ]

    # ------------------------------------------------------------------
    # Scenario state
    # ------------------------------------------------------------------
    @property
    def _walls(self) -> List[Wall]:
        if self.scenario == "navigation":
            return self.corridor_walls
        return self.room_walls

    @property
    def _current_food(self) -> Optional[PointOfInterest]:
        if self.scenario != "food_gathering" or self._foods_eaten >= len(
            self._episode_foods
        ):
            return None
        return self._episode_foods[self._foods_eaten]

    def _scenario_fitness(self) -> float:
        """The paper's fitness for the current scenario, at this instant."""
        max_distance = self._max_distance[self.scenario]
        rx, ry = self.env.robot.location
        if self.scenario == "navigation":
            if self._reached_goal:
                return 1.0
            goal = self.env.goal
            d = float(np.hypot(rx - goal.x, ry - goal.y))
            return max(0.0, 1.0 - d / max_distance)
        if self._foods_eaten >= len(self._episode_foods):
            return 1.0
        food = self._episode_foods[self._foods_eaten]
        d = float(np.hypot(rx - food.x, ry - food.y))
        return (self._foods_eaten + max(0.0, 1.0 - d / max_distance)) / 4.0

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to the start of a scenario.

        Args:
            seed: Random seed; also seeds the food draw under
                ``food_placement="random"``, so a seeded reset replays an
                episode exactly.
            options: Accepts ``{"scenario": "navigation" | "food_gathering"}``
                to switch scenario for this episode.

        Returns:
            Tuple[np.ndarray, Dict[str, Any]]: Initial observation and info.

        Raises:
            ValueError: If ``options["scenario"]`` is not a known scenario.
        """
        super().reset(seed=seed)
        if options and "scenario" in options:
            scenario = options["scenario"]
            if scenario not in SCENARIOS:
                raise ValueError(
                    f"scenario must be one of {SCENARIOS}, got {scenario!r}"
                )
            self.scenario = scenario

        self.env.reset()
        if self.scenario == "food_gathering":
            self.env.robot.location = self.room_center
            self.env.robot.old_location = self.room_center

        self._episode_foods = self._draw_foods()
        self._steps = 0
        self._foods_eaten = 0
        self._reached_goal = False
        self._previous_fitness = 0.0

        self._update_sensors()
        return self._get_observation(), self._info()

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step in the current scenario.

        Args:
            action: Action vector [left_motor, forward, right_motor].

        Returns:
            Tuple: (observation, reward, terminated, truncated, info). The
            reward is the step's change in the scenario's fitness, so an
            episode's rewards sum to that fitness.
        """
        action_clipped = np.clip(action, 0, 1)
        outputs = [float(v) for v in action_clipped.tolist()]

        self.env.robot.decide_action(outputs, self.time_step)
        self.env.robot.update_position()
        if self._check_collisions():
            self.env.robot.undo()

        self._steps += 1
        terminated = self._update_state()
        self._update_sensors()

        fitness = self._scenario_fitness()
        reward = fitness - self._previous_fitness
        self._previous_fitness = fitness

        truncated = not terminated and self._steps >= self.max_steps
        return self._get_observation(), reward, terminated, truncated, self._info()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _check_collisions(self) -> bool:
        from gymnasium_hardmaze.envs.utils import collide

        return any(collide(wall, self.env.robot) for wall in self._walls)

    def _update_state(self) -> bool:
        rx, ry = self.env.robot.location
        if self.scenario == "navigation":
            goal = self.env.goal
            if float(np.hypot(rx - goal.x, ry - goal.y)) < GOAL_RADIUS:
                self._reached_goal = True
            return self._reached_goal

        food = self._current_food
        if food is not None and float(np.hypot(rx - food.x, ry - food.y)) < FOOD_RADIUS:
            self._foods_eaten += 1
        return self._foods_eaten >= len(self._episode_foods)

    def _update_sensors(self) -> None:
        self.env.robot.update_rangefinders(self._walls)
        food = self._current_food
        if food is not None:
            self.env.robot.update_radars(food)
        else:
            # Navigation, or all food eaten: the food compass has nothing to
            # point at. "using only its rangefinder sensors" -- the radars
            # sense food in this domain, not the goal.
            for radar in self.env.robot.radars:
                radar.detecting = 0

    def _get_observation(self) -> np.ndarray:
        rangefinders = list(self.env.robot.get_rangefinder_observations())
        radars = list(self.env.robot.get_radar_observations())
        return np.array(rangefinders + radars, dtype=np.float32)

    def _info(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario,
            "fitness": self._scenario_fitness(),
            "foods_eaten": self._foods_eaten,
            "reached_goal": self._reached_goal,
            "robot_position": self.env.robot.location,
            "steps": self._steps,
        }

    def close(self) -> None:
        """Clean up resources; this environment holds none."""
