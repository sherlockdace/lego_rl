"""Zero-fork ``verl`` V1 adapter package (``LegoAgentLoopManager``, ``VerlPolicyClient``, converter)."""

from lego_rl.adapters.verl.converter import (
    PROMPT_FAILURE,
    PROMPT_FINISHED,
    PROMPT_PENDING,
    PROMPT_RUNNING,
    SESSION_FAILURE,
    SESSION_FINISHED,
    SESSION_RUNNING,
    VerlTrajectoryConverter,
    prompt_status_tag,
    session_key,
    session_tag,
    trajectory_key,
)
from lego_rl.adapters.verl.factory import (
    build_domain_rollout_configs_from_verl_config,
    build_env_registry_from_lego_config,
    build_rollout_configs_from_verl_config,
    build_rollout_debug_config_from_verl_config,
    create_verl_workers,
)
from lego_rl.adapters.verl.llm_client import (
    VerlContinuousTokenBuilder,
    VerlPolicyClient,
)
from lego_rl.adapters.verl.manager import (
    LegoAgentLoopManager,
    LegoRolloutWorker,
    prompt_dict_to_task_spec,
)
from lego_rl.adapters.verl.tq_backend import (
    InMemoryTransferQueueBackend,
    TransferQueueBackend,
    VerlTransferQueueBackend,
)

__all__ = [
    "InMemoryTransferQueueBackend",
    "LegoAgentLoopManager",
    "LegoRolloutWorker",
    "PROMPT_FAILURE",
    "PROMPT_FINISHED",
    "PROMPT_PENDING",
    "PROMPT_RUNNING",
    "SESSION_FAILURE",
    "SESSION_FINISHED",
    "SESSION_RUNNING",
    "TransferQueueBackend",
    "VerlContinuousTokenBuilder",
    "VerlPolicyClient",
    "VerlTrajectoryConverter",
    "VerlTransferQueueBackend",
    "build_domain_rollout_configs_from_verl_config",
    "build_env_registry_from_lego_config",
    "build_rollout_configs_from_verl_config",
    "build_rollout_debug_config_from_verl_config",
    "create_verl_workers",
    "prompt_dict_to_task_spec",
    "prompt_status_tag",
    "session_key",
    "session_tag",
    "trajectory_key",
]
