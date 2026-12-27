"""Named option sets for the environments.

A preset fills in every option the caller leaves unset; an option given
explicitly always wins. Without a preset the environments keep their usual
defaults.

``"engine_paper"``
    The C# engine (the ``Engine`` of Risi's ES-HyperNEAT release) reproduced
    step for step, as it runs with the paper's 18 degree turn rate
    (``TURNSPEED=paper``):

    * ``HardMaze-v0``: ``radar_model="reference_radians"`` (the engine's
      ``PIESLICE=corrected``), ``turn_rate="paper"``,
      ``arithmetic="reference"``, ``max_steps=455``.
    * ``DualTask-v0``: ``env_file="dualtask_env_figure_room.xml"``,
      ``radar_model="reference"`` (``PIESLICE=shipped``),
      ``turn_rate="paper"``, ``arithmetic="reference"``, ``max_steps=455``,
      ``food_placement="run"`` (``DUALTASK_FOOD=run``).

    With it, a controller that is given the engine's observations and returns
    the engine's motor outputs follows the engine's trajectory and scores the
    engine's fitness; ``tests/test_engine_parity.py`` replays trajectories
    recorded from the engine to check that. Three things stay with the
    caller, because they are not the environment's to decide:

    * The controller has to produce the engine's outputs, which for a neural
      network means handing over single-precision outputs as the engine's
      networks do, and applying no scaling of its own to the turn outputs.
    * The engine never stops an episode early. ``terminated`` is still raised
      on success here; the fitness at that point is already final (10 for
      the maze, 1 for a dual-task scenario).
    * Under ``DUALTASK_FOOD=run`` the dual task's food positions come from
      the C# run's random number generator. To score a controller as a
      given C# run did, pass that run's four positions as ``food_positions``.
"""

from typing import Any, Dict, Optional

#: Steps in one evaluation of the C# engine: its loop adds the 0.099 s
#: timestep to an elapsed time and runs while that is below the 45 s
#: evaluation time, so the step that crosses 45 s is still taken.
ENGINE_EVALUATION_STEPS = 455

PRESETS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "engine_paper": {
        "HardMaze": {
            "radar_model": "reference_radians",
            "turn_rate": "paper",
            "arithmetic": "reference",
            "max_steps": ENGINE_EVALUATION_STEPS,
        },
        "DualTask": {
            "env_file": "dualtask_env_figure_room.xml",
            "radar_model": "reference",
            "turn_rate": "paper",
            "arithmetic": "reference",
            "max_steps": ENGINE_EVALUATION_STEPS,
            "food_placement": "run",
        },
    },
}


def resolve_options(
    preset: Optional[str], env_name: str, defaults: Dict[str, Any], **given: Any
) -> Dict[str, Any]:
    """Settle each option: the caller's value, else the preset's, else the default.

    Args:
        preset: A key of :data:`PRESETS`, or None for no preset.
        env_name: ``"HardMaze"`` or ``"DualTask"``.
        defaults: The environment's own default for each option.
        **given: The options as the caller passed them; None means unset.

    Returns:
        Dict[str, Any]: A value for every option in ``defaults``.

    Raises:
        ValueError: If ``preset`` is not a known preset.
    """
    if preset is not None and preset not in PRESETS:
        raise ValueError(f"preset must be one of {tuple(PRESETS)}, got {preset!r}")
    chosen = PRESETS[preset][env_name] if preset is not None else {}
    resolved = {}
    for name, default in defaults.items():
        value = given.get(name)
        if value is None:
            value = chosen.get(name, default)
        resolved[name] = value
    return resolved
