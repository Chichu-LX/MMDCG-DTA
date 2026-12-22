"""Compare the vectorized model with small direct evaluations of the equations."""

import unittest

import dgl
import torch
import torch.nn.functional as F

from Data.channels import GATLayer
from Data.hil import AtomLevelInteractiveLigand, SubstructureReturn
from Data.mechanics import IntraPhysicalGate
from Data.training import _combined_edge_loss, _edge_targets, regression_metrics


def warp(gate, state, message):
    g = torch.sigmoid(
        F.linear(state, gate.state_projection.weight)
        + F.linear(message, gate.message_projection.weight)
    )
    return (1 - g) * message + g * state


def reference_step(module, h, z, bridge):
    """A literal one-group, one-iteration implementation of Eqs. 11–15, S8–S9."""

    def gather(states, hub, matrix):
        similarity = F.cosine_similarity(states, hub, dim=1)
        beta = torch.softmax(similarity / module.temperature, dim=0)
        return F.leaky_relu(beta @ F.linear(states, matrix.weight), 0.2)[None, :]

    u = gather(h, bridge, module.message_projection)
    bridge = module.bridge_gru(u, warp(module.warp_gate, bridge, u))
    u = F.leaky_relu(F.linear(bridge, module.message_projection.weight), 0.2)
    z = module.node_gru(warp(module.warp_gate, z, u), z)
    u = gather(z, bridge, module.inter_to_bridge)
    bridge = module.reverse_bridge_gru(u, warp(module.warp_gate, bridge, u))
    u = F.leaky_relu(F.linear(bridge, module.bridge_to_intra.weight), 0.2)
    h = module.intra_gru(warp(module.warp_gate, h, u), h)
    return h, z, bridge


class PaperEquationsTest(unittest.TestCase):
    def test_intra_gate_uses_distances_and_both_endpoint_means(self):
        graph = dgl.graph(([0, 1], [1, 2]))
        graph.ndata["pos"] = torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 3.0, 4.0], [0.0, 3.0, 6.0]]
        )
        gate = IntraPhysicalGate(4)
        hidden = torch.randn(3, 4)

        def simulate(mlp, x):
            return mlp[2](F.silu(mlp[0](x)))

        bond = simulate(gate.bond_simulator.mlp, torch.tensor([[5.0], [2.0]]))
        terms = [bond]
        nodes = gate.angle_torsion_simulator
        for mlp in (nodes.angle_mlp, nodes.torsion_mlp):
            values = simulate(mlp, hidden)
            terms.append((values[:-1] + values[1:]) / 2)
        expected = torch.sigmoid(gate.channel_fusion(torch.cat(terms, -1)))
        torch.testing.assert_close(gate(graph, hidden), expected)

    def test_group_recurrence_and_checkpointed_gradients(self):
        torch.manual_seed(7)
        module = AtomLevelInteractiveLigand(2, 8, temperature=0.7, use_checkpoint=True)
        intra = torch.randn(6, 8, requires_grad=True)
        inter = torch.randn(6, 8, requires_grad=True)
        groups = torch.tensor([3, 7, 3, 7, 7, 12])
        actual_z, actual_h = module(intra, inter, groups)
        for k in groups.unique():
            mask = groups == k
            h, z = intra[mask], inter[mask]
            b = z.mean(0, keepdim=True)
            for _ in range(2):
                h, z, b = reference_step(module, h, z, b)
            torch.testing.assert_close(actual_h[mask], h)
            torch.testing.assert_close(actual_z[mask], z)
        (actual_z.sum() + actual_h.sum()).backward()
        for name, param in module.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_parent_return_uses_only_assigned_parent_on_each_track(self):
        layer = SubstructureReturn(6, 4)
        groups = torch.tensor([1, 0, 1, 2])
        h, z = torch.randn(2, 4, 4)
        sh, sz = torch.randn(2, 3, 6)
        out_h, out_z = layer(h, z, sh, sz, groups)
        u_h = F.linear(sh[groups], layer.intra_projection.weight)
        u_z = F.linear(sz[groups], layer.inter_projection.weight)
        torch.testing.assert_close(
            out_h, layer.intra_gru(warp(layer.warp_gate, h, u_h), h)
        )
        torch.testing.assert_close(
            out_z, layer.inter_gru(warp(layer.warp_gate, z, u_z), z)
        )
        changed = sz.clone()
        changed[1] += 10
        new_h, new_z = layer(h, z, sh, changed, groups)
        torch.testing.assert_close(out_h, new_h)
        torch.testing.assert_close(out_z[groups != 1], new_z[groups != 1])
        self.assertFalse(torch.allclose(out_z[groups == 1], new_z[groups == 1]))

    def test_post_softmax_gating_without_additive_node_bias(self):
        layer = GATLayer(2, 2)
        graph = dgl.graph(([0, 1], [2, 2]), num_nodes=3)
        h = torch.tensor([[1.0, 1.0], [2.0, -1.0], [3.0, 0.0]])
        gates = torch.tensor([[0.1], [1.4]])
        projected = F.linear(h, layer.node_projection.weight)
        scores = F.leaky_relu(
            (projected[:2] * layer.attn_src + projected[2] * layer.attn_dst).sum(1),
            0.2,
        )
        expected = torch.zeros_like(h)
        weights = scores.softmax(dim=0).unsqueeze(1) * gates
        expected[2] = F.leaky_relu((weights * projected[:2]).sum(0), 0.2)
        torch.testing.assert_close(layer(graph, h, gates), expected)
        self.assertIsNone(layer.node_projection.bias)
        self.assertNotIn("bias", dict(layer.named_parameters()))

    def test_edge_label_boundaries_count_undirected_pairs(self):
        graph = dgl.graph(([0, 1] * 4, [1, 0] * 4))
        graph.edata["pair_id"] = torch.arange(4).repeat_interleave(2)
        graph.edata["dist"] = torch.tensor([3.49, 3.5, 5.99, 6.0]).repeat_interleave(2)
        self.assertEqual(_edge_targets(graph).tolist(), [2, 1, 1, 0])

    def test_joint_loss_weights_unique_contacts_equally_across_levels(self):
        def pairs(distances):
            n = len(distances)
            g = dgl.graph(([0, 1] * n, [1, 0] * n))
            g.edata["dist"] = torch.tensor(distances).repeat_interleave(2)
            g.edata["pair_id"] = torch.arange(n).repeat_interleave(2)
            return g

        batch = {
            "atom_candidate_graph": pairs([2.0, 4.0, 7.0]),
            "substructure_interaction_graph": pairs([5.0]),
        }
        logits = torch.eye(3)[[2, 1, 0, 2]]
        aux = {"atom": {"logits": logits[:3]}, "substructure": {"logits": logits[3:]}}
        loss, labels = _combined_edge_loss(aux, batch, torch.nn.CrossEntropyLoss())
        truth = torch.tensor([2, 1, 0, 1])
        expected = -logits.log_softmax(-1)[torch.arange(4), truth].mean()
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(labels, logits.argmax(-1))

    def test_residual_sd_has_intercept_and_n_minus_one_denominator(self):
        # y = 3 + 2p + (1, -2, 1), with residual orthogonal to p and 1.
        scores = regression_metrics([4, 3, 8], [0, 1, 2])
        self.assertAlmostEqual(scores["SD"], 3**0.5)
        self.assertAlmostEqual(scores["RMSE"], (56 / 3) ** 0.5)
        self.assertAlmostEqual(scores["MAE"], 4)
        self.assertAlmostEqual(scores["PCC"], (4 / 7) ** 0.5)
        self.assertIsNone(regression_metrics([3], [1])["SD"])
        with self.assertRaises(ValueError):
            regression_metrics([1, 2], [1])


if __name__ == "__main__":
    unittest.main()
