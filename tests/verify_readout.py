"""Reproduce the Eq. 17 gradient check on synthetic graphs, without data files.

From the repository root run: PYTHONPATH=. python tests/verify_readout.py
"""

import csv
import sys
from unittest.mock import patch

import torch

from test_model_smoke import CONFIG, ModelSmokeTest
from Data.MMDCG_DTA_Stage1 import MMDCGDTAModel_Stage1
from Data.MMDCG_DTA_Stage2 import MMDCGDTAModel_Stage2
from Data.MMDCG_DTA_Stage3 import MMDCGDTAModel_Stage3
from Data.training import _set_stage2_trainable


def sub_only(graph, sub_z, atom_z, groups):
    return MMDCGDTAModel_Stage1._mean_pool(graph, sub_z)


def gradient_norm(tensor):
    if tensor.grad is None:
        return "disconnected"
    return tensor.grad.norm().item()


def main():
    torch.set_num_threads(1)
    ModelSmokeTest.setUpClass()
    batch = ModelSmokeTest.batch
    writer = csv.writer(sys.stdout)
    writer.writerow(["pool", "stage", "side", "z", "W", "gru_ih", "gru_hh"])
    stages = (MMDCGDTAModel_Stage1, MMDCGDTAModel_Stage2, MMDCGDTAModel_Stage3)
    for stage, model_type in enumerate(stages, start=1):
        torch.manual_seed(17)
        model = model_type({**CONFIG, "use_checkpoint": True}).train()
        if stage == 2:
            _set_stage2_trainable(model, reconstructors=False)
        # Compare the two readouts at exactly the same parameters, before Adam.
        for name, pool in (("sub_only", sub_only), ("parent_mean", model._pool_inter)):
            model.zero_grad(set_to_none=True)
            with patch.object(model, "_pool_inter", pool):
                pred, _, states = model.forward_with_states(batch)
                for side in ("ligand", "protein"):
                    states[side][1].retain_grad()
                torch.nn.functional.mse_loss(pred, batch["label"]).backward()
            for side in ("ligand", "protein"):
                layer = getattr(model, side + "_return")
                tensors = (
                    states[side][1],
                    layer.inter_projection.weight,
                    layer.inter_gru.weight_ih,
                    layer.inter_gru.weight_hh,
                )
                writer.writerow([name, stage, side, *map(gradient_norm, tensors)])


if __name__ == "__main__":
    main()
