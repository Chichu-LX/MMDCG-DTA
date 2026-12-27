import unittest

import dgl
import torch

from Data.MMDCG_DTA_Stage1 import MMDCGDTAModel_Stage1
from Data.MMDCG_DTA_Stage2 import MMDCGDTAModel_Stage2
from Data.MMDCG_DTA_Stage3 import MMDCGDTAModel_Stage3
from Data.graphs import (
    build_atom_interaction_graph,
    build_substructure_interaction_graph,
)
from Data.hil import AtomLevelInteractiveLigand
from Data.training import _combined_edge_loss, _set_stage2_trainable, collate_samples


CONFIG = {
    "embedding_dim": 64,
    "substructure_embedding_dim": 64,
    "raw_atom_dim": 5,
    "sub_x_dim": 5,
    "prot_res_dim": 1,
    "l_intra": 2,
    "l_inter": 2,
    "l_atom": 2,
    "l_sub": 2,
    "inter_negative_slope": 0.2,
    "hil_temperature": 1.0,
    "use_checkpoint": False,
    "covalent_hidden_dim": 32,
    "noncovalent_hidden_dim": 64,
    "edge_reconstructor_hidden_dim": 64,
    "readout_hidden_dim": 64,
}


def intra_graph(features, positions, groups=None, residue=False):
    num_nodes = len(positions)
    src = []
    dst = []
    for node in range(num_nodes - 1):
        src.extend((node, node + 1))
        dst.extend((node + 1, node))
    graph = dgl.graph((src, dst), num_nodes=num_nodes)
    graph.ndata["h"] = torch.tensor(features, dtype=torch.float32)
    graph.ndata["pos"] = torch.tensor(positions, dtype=torch.float32)
    if groups is not None:
        graph.ndata["group"] = torch.tensor(groups, dtype=torch.long)
    if residue:
        graph.edata["dist"] = torch.linalg.norm(
            graph.ndata["pos"][torch.tensor(src, dtype=torch.long)]
            - graph.ndata["pos"][torch.tensor(dst, dtype=torch.long)],
            dim=-1,
            keepdim=True,
        )
    return graph


def sample(offset, ligand_groups, protein_groups, num_fragments, num_residues):
    ligand_positions = [[offset + i * 0.8, 0.0, 0.0] for i in range(len(ligand_groups))]
    protein_positions = [
        [offset + i * 0.8, 2.8, 0.0] for i in range(len(protein_groups))
    ]
    ligand_atom = intra_graph(
        [[6, 0, 0, 2, 0.0]] * len(ligand_groups), ligand_positions, ligand_groups
    )
    protein_atom = intra_graph(
        [[6, 0, 0, 2, 0.0]] * len(protein_groups), protein_positions, protein_groups
    )
    fragment_positions = []
    for group_id in range(num_fragments):
        member_positions = [
            ligand_positions[i]
            for i, value in enumerate(ligand_groups)
            if value == group_id
        ]
        fragment_positions.append(torch.tensor(member_positions).mean(0).tolist())
    residue_positions = []
    for group_id in range(num_residues):
        member_positions = [
            protein_positions[i]
            for i, value in enumerate(protein_groups)
            if value == group_id
        ]
        residue_positions.append(torch.tensor(member_positions).mean(0).tolist())
    ligand_fragment = intra_graph(
        [[30, 1, 10, 0, 0]] * num_fragments, fragment_positions
    )
    protein_residue = intra_graph(
        [[12]] * num_residues, residue_positions, residue=True
    )
    atom_initial = build_atom_interaction_graph(ligand_atom, protein_atom, 4.0)
    atom_candidate = build_atom_interaction_graph(ligand_atom, protein_atom, 8.0)
    substructure = build_substructure_interaction_graph(
        ligand_fragment, protein_residue, 8.0
    )
    return {
        "compound_id": f"sample-{offset}",
        "ligand_atom_graph": ligand_atom,
        "protein_atom_graph": protein_atom,
        "atom_interaction_graph": atom_initial,
        "atom_candidate_graph": atom_candidate,
        "ligand_fragment_graph": ligand_fragment,
        "protein_residue_graph": protein_residue,
        "substructure_interaction_graph": substructure,
        "label": 7.0 + offset,
    }


class ModelSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = collate_samples(
            [
                sample(0.0, [0, 0, 1], [0, 0, 1, 1], 2, 2),
                sample(10.0, [0, 0], [0, 1, 1], 1, 2),
            ]
        )

    def test_stage1_batch_forward_and_backward(self):
        model = MMDCGDTAModel_Stage1(CONFIG)
        prediction = model(self.batch)
        self.assertEqual(tuple(prediction.shape), (2, 1))
        torch.nn.functional.mse_loss(prediction, self.batch["label"]).backward()
        self.assertEqual(model.readout_gru.hidden_size, 64)
        for hierarchy_gate in (
            model.atom_intra_physics,
            model.substructure_intra_physics,
        ):
            self.assertIsNotNone(hierarchy_gate.bond_simulator.mlp[0].weight.grad)
            self.assertIsNotNone(
                hierarchy_gate.angle_torsion_simulator.angle_mlp[0].weight.grad
            )
            self.assertIsNotNone(
                hierarchy_gate.angle_torsion_simulator.torsion_mlp[0].weight.grad
            )
            self.assertIsNotNone(hierarchy_gate.channel_fusion.weight.grad)
        for inter_encoder in (
            model.inter_atom_encoder,
            model.inter_substructure_encoder,
        ):
            self.assertIsNotNone(inter_encoder.mechanics.vdw_simulator[0].weight.grad)
            self.assertIsNotNone(
                inter_encoder.mechanics.electrostatic_simulator[0].weight.grad
            )
            self.assertIsNotNone(
                inter_encoder.mechanics.hydrogen_bond_simulator[0].weight.grad
            )
            self.assertIsNotNone(inter_encoder.energy_fusion.weight.grad)

    def test_two_scale_reconstruction(self):
        model = MMDCGDTAModel_Stage2(CONFIG)
        prediction, auxiliary = model(self.batch)
        self.assertEqual(tuple(prediction.shape), (2, 1))
        self.assertEqual(
            auxiliary["atom"]["logits"].shape[0],
            self.batch["atom_candidate_graph"].num_edges() // 2,
        )
        self.assertEqual(
            auxiliary["substructure"]["logits"].shape[0],
            self.batch["substructure_interaction_graph"].num_edges() // 2,
        )
        self.assertEqual(
            auxiliary["atom"]["stats"]["total"],
            self.batch["atom_candidate_graph"].num_edges() // 2,
        )
        atom_parameter_ids = {
            id(parameter) for parameter in model.atom_edge_reconstructor.parameters()
        }
        substructure_parameter_ids = {
            id(parameter)
            for parameter in model.substructure_edge_reconstructor.parameters()
        }
        self.assertTrue(atom_parameter_ids.isdisjoint(substructure_parameter_ids))
        prediction.sum().backward()

    def test_stage1_checkpoint_has_only_reconstructor_keys_missing_in_stage2(self):
        stage1 = MMDCGDTAModel_Stage1(CONFIG)
        stage2 = MMDCGDTAModel_Stage2(CONFIG)
        incompatible = stage2.load_state_dict(stage1.state_dict(), strict=False)
        self.assertFalse(incompatible.unexpected_keys)
        self.assertTrue(incompatible.missing_keys)
        self.assertTrue(
            all("edge_reconstructor" in key for key in incompatible.missing_keys)
        )

    def test_stage2_inner_and_outer_parameter_isolation(self):
        model = MMDCGDTAModel_Stage2(CONFIG)
        reconstructor_parameters = [
            parameter
            for reconstructor in model.reconstructors
            for parameter in reconstructor.parameters()
        ]
        reconstructor_ids = {id(parameter) for parameter in reconstructor_parameters}
        backbone_parameters = [
            parameter
            for parameter in model.parameters()
            if id(parameter) not in reconstructor_ids
        ]

        _set_stage2_trainable(model, reconstructors=True)
        _prediction, auxiliary = model(self.batch)
        edge_loss, _classes = _combined_edge_loss(
            auxiliary, self.batch, torch.nn.CrossEntropyLoss()
        )
        edge_loss.backward()
        self.assertTrue(
            any(parameter.grad is not None for parameter in reconstructor_parameters)
        )
        self.assertTrue(
            all(parameter.grad is None for parameter in backbone_parameters)
        )

        model.zero_grad(set_to_none=True)
        _set_stage2_trainable(model, reconstructors=False)
        prediction, _auxiliary = model(self.batch)
        torch.nn.functional.mse_loss(prediction, self.batch["label"]).backward()
        self.assertTrue(
            all(parameter.grad is None for parameter in reconstructor_parameters)
        )
        self.assertTrue(
            any(parameter.grad is not None for parameter in backbone_parameters)
        )

    def test_cross_hierarchy_paths_do_not_share_parameters(self):
        model = MMDCGDTAModel_Stage1(CONFIG)
        modules = (
            model.ligand_atom_interactive,
            model.protein_atom_interactive,
            model.ligand_substructure_interactive,
            model.protein_substructure_interactive,
        )
        parameter_sets = [
            {id(parameter) for parameter in module.parameters()} for module in modules
        ]
        for left in range(len(parameter_sets)):
            for right in range(left + 1, len(parameter_sets)):
                self.assertTrue(parameter_sets[left].isdisjoint(parameter_sets[right]))

    def test_cross_hierarchy_broadcast_is_group_local(self):
        torch.manual_seed(7)
        module = AtomLevelInteractiveLigand(
            num_steps=2,
            dimension=8,
            temperature=1.0,
            negative_slope=0.2,
            use_checkpoint=False,
        )
        intra = torch.randn(4, 8)
        inter = torch.randn(4, 8)
        groups = torch.tensor([0, 0, 1, 1])
        reference = module(intra, inter, groups)
        changed_intra = intra.clone()
        changed_intra[:2] += 100.0
        changed = module(changed_intra, inter, groups)
        self.assertTrue(torch.allclose(reference[0][2:], changed[0][2:]))
        self.assertTrue(torch.allclose(reference[1][2:], changed[1][2:]))

    def test_static_and_dynamic_gates_are_mutually_exclusive(self):
        for model_type in (MMDCGDTAModel_Stage1, MMDCGDTAModel_Stage2):
            model = model_type(CONFIG)
            for level, encoder in (
                ("atom", model.inter_atom_encoder),
                ("substructure", model.inter_substructure_encoder),
            ):
                # Reverse the first arc to verify ligand/protein feature ordering.
                graph = dgl.graph(([1, 0], [0, 1]))
                graph.ndata["side"] = torch.tensor([0, 1])
                graph.edata["pair_id"] = torch.tensor([0, 0])
                graph.edata["dist"] = torch.tensor([[3.0], [3.0]])
                ligand, protein = torch.randn(2, 1, 64)
                weights, sums, _ = model._contact_terms(
                    level, encoder, graph, ligand, protein, [1], [1]
                )
                d = graph.edata["dist"][:1]
                terms = torch.cat(encoder.mechanics(ligand, protein, d), dim=-1)
                if model_type is MMDCGDTAModel_Stage1:
                    expected = torch.sigmoid(encoder.energy_fusion(terms))
                else:
                    scorer = getattr(model, f"{level}_edge_reconstructor")
                    probs = scorer(ligand, protein, d, terms).softmax(-1)
                    expected = probs[:, 1:2] + 2 * probs[:, 2:3]
                torch.testing.assert_close(weights, expected.repeat(2, 1))
                if level == "atom":
                    torch.testing.assert_close(sums, terms)
                else:
                    self.assertIsNone(sums)

    def test_input_channels_dynamic_weights_and_readout(self):
        torch.manual_seed(4)
        model = MMDCGDTAModel_Stage2(CONFIG)
        captured = {}

        def capture(key):
            def hook(module, args, result):
                captured[key] = (args, result)

            return hook

        for name, module in model.named_modules():
            if name in {
                "atom_edge_reconstructor",
                "substructure_edge_reconstructor",
                "inter_atom_encoder.mechanics",
                "inter_substructure_encoder.mechanics",
                "ligand_substructure_interactive",
                "protein_substructure_interactive",
                "readout_gru",
            }:
                module.register_forward_hook(capture(name))

        prediction, aux, states = model.forward_with_states(self.batch)
        for level in ("atom", "substructure"):
            name = f"{level}_edge_reconstructor"
            encoder = f"inter_{level}_encoder"
            args, logits = captured[name]
            mechanics_args, energy = captured[encoder + ".mechanics"]
            for actual, expected in zip(args[:3], mechanics_args):
                torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(args[3], torch.cat(energy, -1))
            self.assertEqual(getattr(model, name).network[0].in_features, 132)
            expected = getattr(model, name).network(torch.cat(args, dim=-1))
            torch.testing.assert_close(logits, expected)
            weights = expected.softmax(-1) @ torch.tensor([0.0, 1.0, 2.0])
            torch.testing.assert_close(aux[level]["weights"].flatten(), weights)

        summary = []
        for track in (1, 0):
            for side, graph in (
                ("ligand", "ligand_fragment_graph"),
                ("protein", "protein_residue_graph"),
            ):
                streams = captured[f"{side}_substructure_interactive"][1]
                counts = self.batch[graph].batch_num_nodes().tolist()
                per_molecule = []
                atoms = self.batch[side + "_atom_graph"]
                sizes = atoms.batch_num_nodes().tolist()
                for sub, z, group in zip(
                    streams[track].split(counts),
                    states[side][1].split(sizes),
                    atoms.ndata["group"].split(sizes),
                ):
                    if track == 0:
                        within = torch.stack(
                            [z[group == k].mean(0) for k in range(len(sub))]
                        )
                        sub = (sub + within) / 2
                    per_molecule.append(sub.mean(0))
                summary.append(torch.stack(per_molecule))
        torch.testing.assert_close(states["graph_summary"], torch.cat(summary, dim=1))

        n_pairs = (self.batch["atom_candidate_graph"].batch_num_edges() // 2).tolist()
        energy = captured["atom_edge_reconstructor"][0][3]
        pair_sum = torch.stack([e.sum(0) for e in energy.split(n_pairs)])
        bonded = []
        for side in ("ligand", "protein"):
            graph = self.batch[side + "_atom_graph"]
            h, z = states[side]
            self.assertEqual(h.shape, z.shape)
            bonded.extend(model.atom_intra_physics.graph_summaries(graph, h))
        expected_physics = torch.cat([*bonded, pair_sum], dim=1)
        torch.testing.assert_close(states["physics_summary"], expected_physics)
        self.assertEqual(expected_physics.shape, (2, 9))
        x = model.physics_projection(expected_physics)
        prior = model.graph_projection(states["graph_summary"])
        torch.testing.assert_close(captured["readout_gru"][0], (x, prior))
        torch.testing.assert_close(
            prediction, model.affinity_regressor(model.readout_gru(x, prior))
        )

    def test_frozen_scorers_still_differentiate_all_physical_inputs(self):
        model = MMDCGDTAModel_Stage3({**CONFIG, "use_checkpoint": True})
        prediction, aux = model(self.batch)
        for level, encoder in (
            ("atom", model.inter_atom_encoder),
            ("substructure", model.inter_substructure_encoder),
        ):
            simulators = encoder.mechanics
            params = [
                m[0].weight
                for m in (
                    simulators.vdw_simulator,
                    simulators.electrostatic_simulator,
                    simulators.hydrogen_bond_simulator,
                )
            ]
            gradients = torch.autograd.grad(
                aux[level]["weights"].sum(), params, retain_graph=True
            )
            for grad in gradients:
                self.assertGreater(grad.abs().sum().item(), 0)
        prediction.sum().backward()
        for layer in (model.ligand_return, model.protein_return):
            self.assertIsNotNone(layer.intra_projection.weight.grad)
            self.assertIsNotNone(layer.inter_projection.weight.grad)
            self.assertIsNotNone(layer.inter_gru.weight_ih.grad)

    def test_activation_functions_follow_supplement_s1(self):
        model = MMDCGDTAModel_Stage2(CONFIG)
        # Each resolution has three intramolecular and three contact simulators.
        sims = [
            model.atom_intra_physics,
            model.substructure_intra_physics,
            model.inter_atom_encoder.mechanics,
            model.inter_substructure_encoder.mechanics,
        ]
        for group in sims:
            hidden = [m for m in group.modules() if isinstance(m, torch.nn.SiLU)]
            self.assertEqual(len(hidden), 3)
        for scorer in model.reconstructors:
            self.assertIsInstance(scorer.network[1], torch.nn.ReLU)
            self.assertIsInstance(scorer.network[3], torch.nn.ReLU)
        for module in model.modules():
            if hasattr(module, "activation"):
                self.assertIsInstance(module.activation, torch.nn.LeakyReLU)
                self.assertEqual(module.activation.negative_slope, 0.2)

    def test_parent_normalized_readout_jacobian(self):
        model = MMDCGDTAModel_Stage1(CONFIG)
        graph = dgl.batch([dgl.graph(([], []), num_nodes=k) for k in (2, 1)])
        group = torch.tensor([0, 0, 1, 2, 2, 2])
        z = torch.randn(6, 64, requires_grad=True)
        sub = torch.randn(3, 64, requires_grad=True)
        pooled = model._pool_inter(graph, sub, z, group)
        # One complex with parents of sizes two and one. The second complex
        # must have zero derivative with respect to this first output.
        dz, ds = torch.autograd.grad(pooled[0].sum(), (z, sub))
        atom = torch.tensor([1 / 8, 1 / 8, 1 / 4, 0, 0, 0])[:, None]
        parent = torch.tensor([1 / 4, 1 / 4, 0])[:, None]
        torch.testing.assert_close(dz, atom.expand_as(z))
        torch.testing.assert_close(ds, parent.expand_as(sub))

    def test_return_z_is_trained_in_every_affinity_step(self):
        for cls in (MMDCGDTAModel_Stage1, MMDCGDTAModel_Stage2, MMDCGDTAModel_Stage3):
            with self.subTest(stage=cls.__name__):
                torch.manual_seed(17)
                model = cls({**CONFIG, "use_checkpoint": True}).train()
                if cls is MMDCGDTAModel_Stage2:
                    _set_stage2_trainable(model, reconstructors=False)
                optimizer = torch.optim.Adam(
                    [p for p in model.parameters() if p.requires_grad],
                    lr=5e-5 if cls is MMDCGDTAModel_Stage2 else 1e-4,
                )
                prediction, _, states = model.forward_with_states(self.batch)
                tracked = {}
                for side in ("ligand", "protein"):
                    z = states[side][1]
                    z.retain_grad()
                    layer = getattr(model, side + "_return")
                    tracked[side] = [
                        z,
                        layer.inter_projection.weight,
                        *layer.inter_gru.parameters(),
                    ]
                loss = torch.nn.functional.mse_loss(prediction, self.batch["label"])
                loss.backward()
                before = {}
                for side, tensors in tracked.items():
                    for tensor in tensors:
                        self.assertIsNotNone(tensor.grad)
                        self.assertTrue(torch.isfinite(tensor.grad).all())
                        self.assertGreater(tensor.grad.norm().item(), 0)
                    before[side] = [t.detach().clone() for t in tensors[1:]]
                optimizer.step()
                for side, weights in before.items():
                    for w, param in zip(weights, tracked[side][1:]):
                        self.assertFalse(torch.equal(w, param))

    def test_empty_contact_graph_and_mixed_batch(self):
        empty = sample(2.0, [0, 0], [0, 0], 1, 1)
        for key in ("protein_atom_graph", "protein_residue_graph"):
            empty[key].ndata["pos"][:, 1] += 100
        for key, cutoff in (
            ("atom_interaction_graph", 4.0),
            ("atom_candidate_graph", 8.0),
        ):
            empty[key] = build_atom_interaction_graph(
                empty["ligand_atom_graph"], empty["protein_atom_graph"], cutoff
            )
        empty["substructure_interaction_graph"] = build_substructure_interaction_graph(
            empty["ligand_fragment_graph"], empty["protein_residue_graph"], 8.0
        )
        other = sample(0.0, [0, 0, 1], [0, 1], 2, 2)
        model = MMDCGDTAModel_Stage2(CONFIG).eval()
        alone, aux, states = model.forward_with_states(collate_samples([empty]))
        self.assertEqual(aux["atom"]["weights"].shape, (0, 1))
        self.assertEqual(states["physics_summary"][0, 6:].abs().sum().item(), 0)
        mixed, _ = model(collate_samples([other, empty]))
        torch.testing.assert_close(alone[0], mixed[1], rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.isfinite(mixed).all())

    def test_stage3_freezes_both_reconstructors(self):
        model = MMDCGDTAModel_Stage3(CONFIG)
        self.assertTrue(
            all(
                not parameter.requires_grad
                for reconstructor in model.reconstructors
                for parameter in reconstructor.parameters()
            )
        )
        prediction, _auxiliary = model(self.batch)
        prediction.sum().backward()
        self.assertIsNotNone(model.ligand_atom_embedding.weight.grad)
        self.assertTrue(
            all(
                parameter.grad is None
                for reconstructor in model.reconstructors
                for parameter in reconstructor.parameters()
            )
        )


if __name__ == "__main__":
    unittest.main()
