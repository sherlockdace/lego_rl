"""Unified SandboxProvider SPI and pluggable sandbox backend adapters."""

from lego_rl.sandbox.clean_room import (
    CleanRoomArtifactVerifier,
    CleanRoomCodingEnvironment,
)
from lego_rl.sandbox.code_pool import StatelessCodePoolProvider
from lego_rl.sandbox.harbor import (
    HarborEnvironmentBackend,
    HarborSandboxProvider,
    HarborTaskAdapter,
    HarborTaskEnvironment,
)
from lego_rl.sandbox.k8s import (
    K8sPodBackend,
    K8sSandboxProvider,
    build_hardened_pod_manifest,
)
from lego_rl.sandbox.shell import (
    BASH_TOOL_SCHEMA,
    execute_bash_tool_calls,
    upload_hidden_tests,
)
from lego_rl.sandbox.spi import (
    ExecResult,
    LocalSubprocessSandboxProvider,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
    truncate_output,
)
from lego_rl.sandbox.warm_pool import (
    WarmPoolBroker,
    WarmPoolMetrics,
    WarmPoolSandboxProvider,
)

__all__ = [
    "BASH_TOOL_SCHEMA",
    "CleanRoomArtifactVerifier",
    "CleanRoomCodingEnvironment",
    "ExecResult",
    "HarborEnvironmentBackend",
    "HarborSandboxProvider",
    "HarborTaskAdapter",
    "HarborTaskEnvironment",
    "K8sPodBackend",
    "K8sSandboxProvider",
    "LocalSubprocessSandboxProvider",
    "SandboxHandle",
    "SandboxProvider",
    "SandboxSpec",
    "StatelessCodePoolProvider",
    "WarmPoolBroker",
    "WarmPoolMetrics",
    "WarmPoolSandboxProvider",
    "build_hardened_pod_manifest",
    "execute_bash_tool_calls",
    "truncate_output",
    "upload_hidden_tests",
]
