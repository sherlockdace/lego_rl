"""Unified ``SandboxProvider`` SPI, sandbox environment bricks, and backend adapters."""

from lego_rl.sandbox.clean_room import (
    ArtifactValidator,
    CleanRoomApplyHook,
    CleanRoomOutcome,
    CleanRoomScorer,
    CleanRoomVerifier,
    CleanRoomVerifyHook,
    ParsedGitPatch,
    is_safe_relative_posix_path,
    parse_git_patch,
    unquote_git_path,
)
from lego_rl.sandbox.code_pool import StatelessCodePoolProvider
from lego_rl.sandbox.config import build_sandbox_provider
from lego_rl.sandbox.harbor import (
    HarborBackendFactory,
    HarborEnvironmentBackend,
    HarborSandboxProvider,
)
from lego_rl.sandbox.k8s import (
    K8sPodBackend,
    K8sSandboxProvider,
    build_hardened_pod_manifest,
)
from lego_rl.sandbox.shell import (
    BASH_TOOL_SCHEMA,
    SandboxEnvironment,
    SandboxSetupHook,
    execute_bash_tool_calls,
    format_exec_observation,
    upload_files,
)
from lego_rl.sandbox.spi import (
    ExecResult,
    LocalSubprocessSandboxProvider,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
    read_stream_bounded,
    scrub_sensitive_env,
    truncate_output,
)
from lego_rl.sandbox.warm_pool import (
    WarmPoolBroker,
    WarmPoolMetrics,
    WarmPoolSandboxProvider,
)

__all__ = [
    "ArtifactValidator",
    "BASH_TOOL_SCHEMA",
    "CleanRoomApplyHook",
    "CleanRoomOutcome",
    "CleanRoomScorer",
    "CleanRoomVerifier",
    "CleanRoomVerifyHook",
    "ExecResult",
    "HarborBackendFactory",
    "HarborEnvironmentBackend",
    "HarborSandboxProvider",
    "K8sPodBackend",
    "K8sSandboxProvider",
    "LocalSubprocessSandboxProvider",
    "ParsedGitPatch",
    "SandboxEnvironment",
    "SandboxHandle",
    "SandboxProvider",
    "SandboxSetupHook",
    "SandboxSpec",
    "StatelessCodePoolProvider",
    "WarmPoolBroker",
    "WarmPoolMetrics",
    "WarmPoolSandboxProvider",
    "build_hardened_pod_manifest",
    "build_sandbox_provider",
    "execute_bash_tool_calls",
    "format_exec_observation",
    "is_safe_relative_posix_path",
    "parse_git_patch",
    "read_stream_bounded",
    "scrub_sensitive_env",
    "truncate_output",
    "unquote_git_path",
    "upload_files",
]
