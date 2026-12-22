"""Stage-2 two-scale dynamic contact reconstruction model."""

from __future__ import annotations

import torch.nn.functional as F

from .MMDCG_DTA_Stage1 import MMDCGDTAModel_Stage1
from .edge_reconstructor import EdgeReconstructor


class MMDCGDTAModel_Stage2(MMDCGDTAModel_Stage1):
    dynamic_contacts = True

    def __init__(self, config):
        super().__init__(config)
        self.atom_edge_reconstructor = EdgeReconstructor(
            self.d_atom_hidden,
            hidden_dim=int(config.get("edge_reconstructor_hidden_dim", 64)),
        )
        self.substructure_edge_reconstructor = EdgeReconstructor(
            self.d_sub_hidden,
            hidden_dim=int(config.get("edge_reconstructor_hidden_dim", 64)),
        )

    @property
    def reconstructors(self):
        return (self.atom_edge_reconstructor, self.substructure_edge_reconstructor)

    def _reconstruct_contacts(
        self, hierarchy, ligand_features, protein_features, distances, mechanics
    ):
        if hierarchy == "atom":
            reconstructor = self.atom_edge_reconstructor
        elif hierarchy == "substructure":
            reconstructor = self.substructure_edge_reconstructor
        else:
            raise ValueError(f"unknown hierarchy: {hierarchy}")

        pair_logits = reconstructor(
            ligand_features, protein_features, distances, mechanics
        )
        pair_probabilities = F.softmax(pair_logits, dim=-1)
        pair_weights = (
            pair_probabilities[:, 1] + 2.0 * pair_probabilities[:, 2]
        ).unsqueeze(-1)
        labels = pair_probabilities.argmax(dim=-1)
        stats = {
            "total": int(labels.numel()),
            "remove": int((labels == 0).sum().item()),
            "keep": int((labels == 1).sum().item()),
            "add": int((labels == 2).sum().item()),
        }
        return pair_weights, {
            "weights": pair_weights,
            "logits": pair_logits,
            "probabilities": pair_probabilities,
            "stats": stats,
        }

    def forward(self, sample):
        prediction, auxiliary, _ = self._forward_backbone(sample)
        return prediction, auxiliary
