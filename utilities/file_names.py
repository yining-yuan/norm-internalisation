"""Names on disk.

Configs, command lines and the columns of result files identify the task environments
and the enforcement regimes by short keys (`per`, `sim`, `seq`; `none`, `ind`, `indp`,
`grp`, `grpp`, `peer`). Files and folders spell them out. This module is the one place
that turns a key into the name written on disk; a key it does not know is used as it is.
"""
from __future__ import annotations

ENVIRONMENT_NAMES = {"per": "personal", "sim": "simultaneous", "seq": "sequential"}
REGIME_NAMES = {"none": "none", "ind": "individual", "indp": "individual_and_peer",
                "grp": "group", "grpp": "group_and_peer", "peer": "peer"}


# Mechanisms of the baseline comparison and their target-alignment variants.
METHOD_NAMES = {"control": "control", "selfsanction": "self_sanction", "sssame": "self_sanction_same_step",
                "isr": "internal_social_reward", "isrsame": "internal_social_reward_same_step",
                "emilia": "emilia"}


def environment_name(key: str) -> str:
    """Name of a task environment in file and folder names."""
    return ENVIRONMENT_NAMES.get(str(key), str(key))


def regime_name(key: str) -> str:
    """Name of an enforcement regime in file and folder names."""
    return REGIME_NAMES.get(str(key), str(key))


def method_name(key: str) -> str:
    """Name of a compared mechanism in file and folder names."""
    return METHOD_NAMES.get(str(key), str(key))
