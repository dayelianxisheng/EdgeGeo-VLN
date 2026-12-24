"""Failure recovery module for ETPNav.

Detects repetition/stalling and adjusts candidate rankings for recovery.
Based on experiments/etpnav/failure_recovery/README.md protocol.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import torch
from torch import nn


@dataclass
class RecoveryState:
    """Per-episode recovery tracking state."""
    visited_candidates: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    step_count: int = 0
    last_position: Optional[Tuple[float, float, float]] = None
    consecutive_same: int = 0
    progress_history: List[float] = field(default_factory=list)
    triggered: bool = False
    trigger_step: Optional[int] = None
    recovery_count: int = 0


class FailureRecovery(nn.Module):
    """Detection and recovery from navigation failures.

    Detects:
    - Short-cycle repetition (visiting same candidates repeatedly)
    - Candidate repeated failures (same candidate fails to progress)
    - Stalling (no progress over multiple steps)

    Recovery:
    - Adjusts candidate scores when failure is detected
    - Does NOT use true goal distance or final success/failure for triggering
    - Allows backing off via existing graph connections
    """

    def __init__(
        self,
        hidden_size: int = 256,
        failure_threshold: int = 3,
        stall_threshold: int = 5,
        recovery_boost: float = 2.0,
    ):
        super().__init__()
        self.failure_threshold = failure_threshold  # Repeated visit threshold
        self.stall_threshold = stall_threshold  # No progress threshold
        self.recovery_boost = recovery_boost  # Score adjustment strength

        # Learnable recovery scoring network
        self.recovery_mlp = nn.Sequential(
            nn.Linear(6, hidden_size),  # visit_count, step_count, progress, consecutive_same, triggered_count, recovery_count
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        nn.init.zeros_(self.recovery_mlp[-1].weight)
        nn.init.zeros_(self.recovery_mlp[-1].bias)

    def detect_failure(
        self,
        state: RecoveryState,
        current_candidates: List[int],
        position: Tuple[float, float, float],
    ) -> Tuple[bool, str]:
        """Detect if agent is in failure state.

        Returns: (is_failure, failure_type)
        """
        state.step_count += 1

        # Update position history
        if state.last_position is not None:
            dx = position[0] - state.last_position[0]
            dz = position[2] - state.last_position[2]
            progress = (dx**2 + dz**2) ** 0.5
            state.progress_history.append(progress)
            state.consecutive_same = state.consecutive_same + 1 if progress < 0.1 else 0
        state.last_position = position

        # Count candidate visits
        for cand in current_candidates:
            state.visited_candidates[cand] += 1

        # Check for short-cycle repetition
        for cand, count in state.visited_candidates.items():
            if count >= self.failure_threshold * 2:
                return True, "repetition"

        # Check for stalling (no progress for N steps)
        if state.consecutive_same >= self.stall_threshold:
            return True, "stalling"

        return False, ""

    def compute_recovery_scores(
        self,
        state: RecoveryState,
        candidate_ids: torch.Tensor,
        candidate_positions: torch.Tensor,
        candidate_scores: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute recovery-adjusted scores for candidates.

        Args:
            state: Per-episode recovery state
            candidate_ids: Candidate node IDs (batch_size, num_candidates)
            candidate_positions: Candidate positions (batch_size, num_candidates, 3)
            candidate_scores: Original candidate scores (batch_size, num_candidates)
            legal_mask: Legal move mask (batch_size, num_candidates)

        Returns:
            Adjusted scores with recovery bonus
        """
        batch_size, num_candidates = candidate_ids.shape
        device = candidate_ids.device

        # Build recovery features
        features = []
        for b in range(batch_size):
            row_features = []
            for c in range(num_candidates):
                if not legal_mask[b, c]:
                    row_features.append(torch.zeros(6, device=device))
                    continue

                cand_id = candidate_ids[b, c].item()
                visit_count = state.visited_candidates.get(cand_id, 0)

                # Features for recovery prediction
                feat = torch.tensor([
                    visit_count / (self.failure_threshold * 3),  # normalized visit count
                    state.step_count / 50.0,  # normalized step count
                    state.progress_history[-1] if state.progress_history else 0.0,
                    state.consecutive_same / self.stall_threshold,
                    state.recovery_count / 5.0,  # prior recovery attempts
                    1.0 if state.triggered else 0.0,  # already triggered
                ], device=device)
                row_features.append(feat)
            features.append(torch.stack(row_features))

        features = torch.stack(features)  # (batch, candidates, 6)

        # Get recovery adjustments
        with torch.cuda.amp.autocast(enabled=False):
            recovery_logits = self.recovery_mlp(features.float()).squeeze(-1)  # (batch, candidates)

        # Apply recovery adjustment only to legal candidates
        recovery_adjustment = torch.sigmoid(recovery_logits) * self.recovery_boost

        # Only apply to candidates that have been visited before (potential loops)
        for b in range(batch_size):
            for c in range(num_candidates):
                if not legal_mask[b, c]:
                    continue
                cand_id = candidate_ids[b, c].item()
                if state.visited_candidates.get(cand_id, 0) < self.failure_threshold:
                    recovery_adjustment[b, c] = 0.0

        adjusted_scores = candidate_scores + recovery_adjustment
        return adjusted_scores

    def reset_episode(self, state: RecoveryState):
        """Reset state for new episode."""
        state.visited_candidates.clear()
        state.step_count = 0
        state.last_position = None
        state.consecutive_same = 0
        state.progress_history.clear()
        state.triggered = False
        state.trigger_step = None
        state.recovery_count = 0


def create_recovery_module(config: dict) -> FailureRecovery:
    """Create failure recovery module from config."""
    return FailureRecovery(
        hidden_size=config.get("recovery_hidden", 256),
        failure_threshold=config.get("failure_threshold", 3),
        stall_threshold=config.get("stall_threshold", 5),
        recovery_boost=config.get("recovery_boost", 2.0),
    )