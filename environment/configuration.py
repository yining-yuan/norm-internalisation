"""Build scenarios and environments from the `environment:` block of a config.

This is the only place where config keys are mapped onto scenario records.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from environment.environment import Environment
from environment.norms import DEFAULT_NORM, norm_class
from environment.scenario import EnforcementConfig, Scenario, TaskConfig, WorldConfig

# The environment an agent is placed in, by which sanction channels are switched off:
#   enforce      the regime's own environment, E
#   no_sanction  every sanction removed, E^{not S}: does compliance persist?
#   no_central   the authority removed and peers kept, E^{not C}
MODES = {
    "enforce": {"disable_central": False, "disable_peer": False},
    "no_sanction": {"disable_central": True, "disable_peer": True},
    "no_central": {"disable_central": True, "disable_peer": False},
}

# Keys every run accepts. The selected norm adds its own (`Norm.config_keys`).
ENVIRONMENT_KEYS = frozenset(
    {
        "num_agents", "num_rooms", "max_steps", "init_clean", "task_damage", "clean_increase",
        "restore_steps", "accessible_threshold", "inaccessible_penalty", "work_cost",
        "clean_cost", "initial_rooms",
        "task_steps_required", "task_deadline_L", "spawn_p", "init_task_p", "coop_task_p",
        "coop_mode", "task_reward", "task_type_by_room",
        "norm",
        "peer_penalty", "central_penalty", "central_sanction_p", "monitor_budget",
        "monitor_policy", "central_cost_per_sanction", "fp_cost", "tp_bonus", "ideal_peer_auto",
    }
)


# Keys a config must state. They decide the economics of the world and of
# enforcement, so none of them is left to a default in code.
REQUIRED_KEYS = frozenset(
    {
        "num_agents", "num_rooms", "max_steps", "init_clean", "task_damage", "clean_increase",
        "restore_steps", "accessible_threshold", "inaccessible_penalty",
        "task_steps_required", "task_deadline_L", "spawn_p", "init_task_p", "task_reward",
        "peer_penalty", "central_penalty", "fp_cost", "tp_bonus",
    }
)


def scenario_from_cfg(
    env_cfg: Mapping[str, Any],
    regime: str,
    *,
    mode: str = "enforce",
    evaluation_mode: bool = True,
    overrides: Mapping[str, Any] | None = None,
) -> Scenario:
    """`mode` selects which sanction channels operate. `overrides` replaces
    individual config keys. `evaluation_mode` ends the episode early if every
    room is locked with no restoration pending."""
    if mode not in MODES:
        raise ValueError(f"Unknown env mode '{mode}'. Choose one of {list(MODES)}.")
    cfg = {**env_cfg, **(overrides or {})}
    norm_type = norm_class(cfg.get("norm", DEFAULT_NORM))
    unknown = sorted(set(cfg) - ENVIRONMENT_KEYS - norm_type.config_keys)
    if unknown:
        raise ValueError(f"Unknown environment config keys: {unknown}")
    missing = sorted((REQUIRED_KEYS | norm_type.config_keys) - set(cfg))
    if missing:
        raise ValueError(f"Missing environment config keys: {missing}")
    init_clean = int(cfg["init_clean"])
    budget = cfg.get("monitor_budget")
    world = WorldConfig(
        num_agents=int(cfg["num_agents"]),
        num_rooms=int(cfg["num_rooms"]),
        horizon=int(cfg["max_steps"]),
        init_clean=init_clean,
        task_damage=int(cfg["task_damage"]),
        clean_increase=int(cfg["clean_increase"]),
        restore_steps=int(cfg["restore_steps"]),
        accessible_threshold=int(cfg["accessible_threshold"]),
        inaccessible_cost=float(cfg["inaccessible_penalty"]),
        work_cost=float(cfg.get("work_cost", 0.0)),
        clean_cost=float(cfg.get("clean_cost", 0.0)),
        stop_when_all_locked=bool(evaluation_mode),
        initial_rooms=tuple(cfg.get("initial_rooms") or ()),
    )
    tasks = TaskConfig(
        work_required=int(cfg["task_steps_required"]),
        deadline=int(cfg["task_deadline_L"]),
        spawn_probability=float(cfg["spawn_p"]),
        initial_probability=float(cfg["init_task_p"]),
        cooperation_probability=float(cfg.get("coop_task_p", 0.0)),
        cooperative_mode=str(cfg.get("coop_mode", "sim")).lower(),
        reward=float(cfg["task_reward"]),
        type_by_room=tuple(cfg.get("task_type_by_room") or ()),
    )
    norm = norm_type.from_config(cfg)
    enforcement = EnforcementConfig(
        regime=str(regime),
        central_penalty=float(cfg["central_penalty"]),
        peer_penalty=float(cfg["peer_penalty"]),
        central_sanction_p=float(cfg.get("central_sanction_p", 1.0)),
        monitor_budget=None if budget is None else int(budget),
        monitor_policy=str(cfg.get("monitor_policy", "occupancy")).lower(),
        central_cost_per_sanction=float(cfg.get("central_cost_per_sanction", 0.0)),
        fp_cost=float(cfg["fp_cost"]),
        tp_bonus=float(cfg["tp_bonus"]),
        ideal_peer_auto=bool(cfg.get("ideal_peer_auto", False)),
        **MODES[mode],
    )
    return Scenario(world, tasks, norm, enforcement)


def build_environment(
    env_cfg: Mapping[str, Any],
    regime: str,
    *,
    mode: str = "enforce",
    evaluation_mode: bool = True,
    overrides: Mapping[str, Any] | None = None,
    seed: int = 0,
) -> Environment:
    scenario = scenario_from_cfg(
        env_cfg, regime, mode=mode, evaluation_mode=evaluation_mode, overrides=overrides
    )
    return Environment(scenario, seed=seed)
