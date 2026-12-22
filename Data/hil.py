"""Group-local, bidirectional exchange (Eqs. 11–16 and Supplement S4)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class WarpGate(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.state_projection = nn.Linear(dimension, dimension, bias=False)
        self.message_projection = nn.Linear(dimension, dimension, bias=False)

    def forward(self, state, message):
        gate = torch.sigmoid(
            self.state_projection(state) + self.message_projection(message)
        )
        return (1.0 - gate) * message + gate * state


def _group_sum(values, groups, count):
    return values.new_zeros(count, values.size(-1)).index_add_(0, groups, values)


class _BidirectionalHierarchyInteraction(nn.Module):
    """One shared set of directional operators per channel and hierarchy."""

    def __init__(
        self,
        num_steps,
        dimension,
        temperature=1.0,
        negative_slope=0.2,
        use_checkpoint=True,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("attention temperature must be positive")
        self.num_steps = num_steps
        self.temperature = float(temperature)
        self.use_checkpoint = use_checkpoint
        self.activation = nn.LeakyReLU(negative_slope)
        self.warp_gate = WarpGate(dimension)
        # Eqs. 13 and 15 use the same W_msg. Eqs. S8–S9 specify two
        # separate projections for the reverse path.
        self.message_projection = nn.Linear(dimension, dimension, bias=False)
        self.inter_to_bridge = nn.Linear(dimension, dimension, bias=False)
        self.bridge_to_intra = nn.Linear(dimension, dimension, bias=False)
        self.bridge_gru = nn.GRUCell(dimension, dimension)
        self.node_gru = nn.GRUCell(dimension, dimension)
        self.reverse_bridge_gru = nn.GRUCell(dimension, dimension)
        self.intra_gru = nn.GRUCell(dimension, dimension)

    def _gather(self, source, bridge, groups, projection):
        """Cosine softmax over the members of each group, never over a batch."""
        scores = F.cosine_similarity(source, bridge[groups], dim=-1) / self.temperature
        count = bridge.size(0)
        maxima = scores.new_full((count,), -torch.inf)
        maxima.scatter_reduce_(0, groups, scores.detach(), reduce="amax")
        weights = torch.exp(scores - maxima[groups]).unsqueeze(-1)
        weights = weights / _group_sum(weights, groups, count)[groups]
        return self.activation(_group_sum(weights * projection(source), groups, count))

    def _forward_impl(self, intra, inter, group_ids):
        ids, groups, counts = torch.unique(
            group_ids, sorted=True, return_inverse=True, return_counts=True
        )
        bridge = _group_sum(inter, groups, ids.numel()) / counts.unsqueeze(-1)
        for _ in range(self.num_steps):
            # Eqs. 12–15: h -> b -> z.
            msg = self._gather(intra, bridge, groups, self.message_projection)
            bridge = self.bridge_gru(msg, self.warp_gate(bridge, msg))
            msg = self.activation(self.message_projection(bridge))[groups]
            inter = self.node_gru(self.warp_gate(inter, msg), inter)

            # Eqs. S8–S9 use the just-updated z and b. The reverse bridge
            # persists into the next iteration, with no reinitialization.
            msg = self._gather(inter, bridge, groups, self.inter_to_bridge)
            bridge = self.reverse_bridge_gru(msg, self.warp_gate(bridge, msg))
            msg = self.activation(self.bridge_to_intra(bridge))[groups]
            intra = self.intra_gru(self.warp_gate(intra, msg), intra)
        return inter, intra

    def forward(self, intra_states, inter_states, group_ids):
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(
                self._forward_impl,
                intra_states,
                inter_states,
                group_ids,
                use_reentrant=False,
            )
        return self._forward_impl(intra_states, inter_states, group_ids)


class SubstructureReturn(nn.Module):
    """Eq. 16: each atom receives its parent's context on both tracks."""

    def __init__(self, sub_dim, atom_dim):
        super().__init__()
        self.intra_projection = nn.Linear(sub_dim, atom_dim, bias=False)
        self.inter_projection = nn.Linear(sub_dim, atom_dim, bias=False)
        self.warp_gate = WarpGate(atom_dim)
        self.intra_gru = nn.GRUCell(atom_dim, atom_dim)
        self.inter_gru = nn.GRUCell(atom_dim, atom_dim)

    def forward(self, atom_h, atom_z, sub_h, sub_z, groups):
        msg_h = self.intra_projection(sub_h)[groups]
        msg_z = self.inter_projection(sub_z)[groups]
        updated_h = self.intra_gru(self.warp_gate(atom_h, msg_h), atom_h)
        updated_z = self.inter_gru(self.warp_gate(atom_z, msg_z), atom_z)
        return updated_h, updated_z


class AtomLevelInteractiveLigand(_BidirectionalHierarchyInteraction):
    pass


class AtomLevelInteractiveProtein(_BidirectionalHierarchyInteraction):
    pass


class SubstructureLevelInteractiveLigand(_BidirectionalHierarchyInteraction):
    pass


class SubstructureLevelInteractiveProtein(_BidirectionalHierarchyInteraction):
    pass
