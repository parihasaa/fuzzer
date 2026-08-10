"""A small GraphSAGE network that learns to predict how valuable it is to
probe a given operation next, plus an online trainer that consumes
(state_before, action, reward, state_after) tuples emitted by the
orchestrator's probing loop and periodically takes gradient steps from a
replay buffer.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Any, Deque, NamedTuple

import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class FuzzerGNN(torch.nn.Module):
    """A stacked-SAGEConv network producing a per-node scalar value.

    Attributes:
        convs: The stack of SAGEConv layers.
        out_dim: Output dimensionality per node (1 for a scalar value
            estimate).
    """

    def __init__(
        self, in_dim: int, hidden_dim: int = 128, out_dim: int = 1, num_layers: int = 2
    ) -> None:
        """Initialize the network.

        Args:
            in_dim: Dimensionality of each input node feature vector.
            hidden_dim: Hidden layer width.
            out_dim: Output dimensionality per node.
            num_layers: Total number of SAGEConv layers (must be >= 2; the
                first maps in_dim -> hidden_dim, the last maps
                hidden_dim -> out_dim, and any in between stay at
                hidden_dim -> hidden_dim).
        """
        super().__init__()
        if num_layers < 2:
            raise ValueError("FuzzerGNN requires num_layers >= 2")

        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        self.convs.append(SAGEConv(hidden_dim, out_dim))
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute per-node output values.

        Args:
            x: Node feature matrix of shape [num_nodes, in_dim].
            edge_index: COO edge index tensor of shape [2, num_edges].

        Returns:
            Tensor of shape [num_nodes, out_dim] with the network's
            per-node predictions. All but the final layer are followed by
            a ReLU activation.
        """
        h = x
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            if i < len(self.convs) - 1:
                h = F.relu(h)
        return h


class _Transition(NamedTuple):
    """A single observed (state, action, reward, next_state) experience."""

    state_before: Any
    action_op_id: str
    reward: float
    state_after: Any


class OnlineTrainer:
    """Maintains a replay buffer of observed transitions and performs
    periodic gradient-descent updates on a FuzzerGNN.

    Attributes:
        model: The FuzzerGNN being trained.
        buffer: A bounded FIFO replay buffer of observed transitions.
        batch_size: Number of transitions sampled per train_step() call.
    """

    def __init__(
        self, model: FuzzerGNN, lr: float = 1e-3, buffer_size: int = 500, batch_size: int = 32
    ) -> None:
        """Initialize the trainer.

        Args:
            model: The FuzzerGNN to train in place.
            lr: Adam learning rate.
            buffer_size: Maximum number of transitions retained in the
                replay buffer (oldest evicted first).
            batch_size: Number of transitions sampled per train_step()
                call.
        """
        self.model = model
        self.buffer: Deque[_Transition] = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self._optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def observe(self, state_before: Any, action_op_id: str, reward: float, state_after: Any) -> None:
        """Record a new transition in the replay buffer.

        Args:
            state_before: Graph-state representation (node features +
                edge_index, as produced by the orchestrator) before the
                action was taken.
            action_op_id: The op_id of the operation that was probed.
            reward: Scalar reward computed from the orchestrator's reward
                function (new_edges * w1 + new_bugs * w2 + coverage_gain * w3,
                per config.gnn.reward_weights).
            state_after: Graph-state representation after the action was
                taken and its effects (new edges, bugs, coverage) observed.
        """
        self.buffer.append(_Transition(state_before, action_op_id, reward, state_after))

    def train_step(self) -> float:
        """Sample a batch from the replay buffer and take one gradient step.

        Uses a simple TD(0)-style regression target: the model is trained
        to predict `reward` directly for the node corresponding to
        action_op_id in state_before's graph (a simplified value-function
        fit, appropriate for the short, single-run episodes this fuzzer
        operates over -- there is no long-horizon discounted return to
        bootstrap across separate fuzzing runs).

        Returns:
            The scalar MSE loss for this training step, or 0.0 if the
            buffer does not yet contain at least one full batch.
        """
        if len(self.buffer) < self.batch_size:
            return 0.0

        batch = random.sample(self.buffer, self.batch_size)
        total_loss = torch.tensor(0.0)
        num_valid = 0

        self._optimizer.zero_grad()
        for transition in batch:
            x, edge_index, node_index = transition.state_before
            if node_index is None:
                continue
            predictions = self.model(x, edge_index)
            predicted_value = predictions[node_index].squeeze()
            target = torch.tensor(transition.reward, dtype=predicted_value.dtype)
            loss = F.mse_loss(predicted_value, target)
            total_loss = total_loss + loss
            num_valid += 1

        if num_valid == 0:
            return 0.0

        mean_loss = total_loss / num_valid
        mean_loss.backward()
        self._optimizer.step()
        return float(mean_loss.item())