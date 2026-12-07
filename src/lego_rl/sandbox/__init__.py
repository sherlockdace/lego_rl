"""Unified SandboxProvider SPI and pluggable sandbox backend adapters."""

from lego_rl.sandbox.clean_room import (
    CleanRoomArtifactVerifier,
    CleanRoomCodingEnvironment,
)
from lego_rl.sandbox.harbor import (
    BASH_TOOL_SCHEMA,
    HarborEnvironmentBackend,
    HarborSandboxProvider,
    HarborTaskAdapter,
    HarborTaskEnvironment,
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

__all__ = [
    "BASH_TOOL_SCHEMA",
    "CleanRoomArtifactVerifier",
    "CleanRoomCodingEnvironment",
    "ExecResult",
    "HarborEnvironmentBackend",
    "HarborSandboxProvider",
    "HarborTaskAdapter",
    "HarborTaskEnvironment",
    "LocalSubprocessSandboxProvider",
    "SandboxHandle",
    "SandboxProvider",
    "SandboxSpec",
    "execute_bash_tool_calls",
    "truncate_output",
    "upload_hidden_tests",
]
