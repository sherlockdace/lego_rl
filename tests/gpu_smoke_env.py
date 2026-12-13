"""Test-only reward variation for the two-step verl GPU smoke test."""

from examples.environments.deepcoder.env import DeepCoderEnv
from lego_rl.env import RewardResult, TrajectorySummary, VerifyStatus


class ConciseDeepCoder(DeepCoderEnv):
    """Favor shorter correct answers so all-passing groups can still produce a GRPO signal."""

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        """Score the answer in trajectory_summary by length only if it passes the original tests."""
        score = await super().verify(trajectory_summary)
        if score.status != VerifyStatus.OK or not score.success:
            return score
        # Correctness earns half credit. A 150-character answer earns half the remaining bonus.
        length = len(trajectory_summary.final_text)
        return score.model_copy(update={"reward": 0.5 + 0.5 / (1 + length / 150)})
