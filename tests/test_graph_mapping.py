import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from Data import build_graph_dataset, loader, training
from Data.graphs import (
    build_atom_interaction_graph,
    build_ligand_atom_graph,
    build_ligand_fragment_graph,
    build_protein_atom_graph,
    build_protein_residue_graph,
)


PROTEIN_PDB = """\
ATOM      1  N   ALA A   1       0.000   3.000   0.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       1.450   3.000   0.000  1.00 20.00           C
ATOM      3  C   ALA A   1       2.100   4.300   0.000  1.00 20.00           C
ATOM      4  O   ALA A   1       1.500   5.350   0.000  1.00 20.00           O
ATOM      5  N   GLY A   2       3.350   4.250   0.000  1.00 20.00           N
ATOM      6  CA  GLY A   2       4.100   5.450   0.000  1.00 20.00           C
ATOM      7  C   GLY A   2       5.550   5.100   0.000  1.00 20.00           C
ATOM      8  O   GLY A   2       6.350   6.000   0.000  1.00 20.00           O
TER
END
"""


class GraphMappingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        molecule = Chem.AddHs(Chem.MolFromSmiles("CCOC(=O)NCC"))
        AllChem.EmbedMolecule(molecule, randomSeed=42)
        cls.sdf = Chem.MolToMolBlock(molecule)

    def test_brics_memberships_cover_ligand_atoms(self):
        atoms = build_ligand_atom_graph(self.sdf)
        fragments = build_ligand_fragment_graph(self.sdf)
        groups = atoms.ndata["group"]
        self.assertEqual(groups.shape[0], atoms.num_nodes())
        self.assertEqual(int(groups.min()), 0)
        self.assertEqual(int(groups.max()) + 1, fragments.num_nodes())
        self.assertEqual(len(groups.unique()), fragments.num_nodes())

    def test_pdb_memberships_match_residue_nodes(self):
        atoms = build_protein_atom_graph(PROTEIN_PDB)
        residues = build_protein_residue_graph(PROTEIN_PDB, cutoff=8.0)
        groups = atoms.ndata["group"]
        self.assertEqual(atoms.num_nodes(), 8)
        self.assertEqual(residues.num_nodes(), 2)
        self.assertEqual(set(groups.tolist()), {0, 1})
        self.assertTrue(
            ((atoms.ndata["h"][:, 3] >= 0) & (atoms.ndata["h"][:, 3] <= 4)).all()
        )
        self.assertTrue(atoms.ndata["h"][:, 4].abs().sum() > 0)

    def test_candidate_graph_contains_initial_contacts(self):
        ligand = build_ligand_atom_graph(self.sdf)
        protein = build_protein_atom_graph(PROTEIN_PDB)
        initial = build_atom_interaction_graph(ligand, protein, 4.0)
        candidate = build_atom_interaction_graph(ligand, protein, 8.0)
        self.assertGreaterEqual(candidate.num_edges(), initial.num_edges())
        self.assertEqual(candidate.num_edges() % 2, 0)
        self.assertTrue(
            (candidate.edata["pair_id"][0::2] == candidate.edata["pair_id"][1::2]).all()
        )

    def test_valid_test_structures_require_affinity_labels(self):
        config = yaml.safe_load(
            (Path(__file__).resolve().parents[1] / "default.yaml").read_text()
        )
        raw = {"test": {"ligand": self.sdf, "pocket": PROTEIN_PDB}}
        with (
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "missing affinity labels"),
        ):
            build_graph_dataset.build_sample_graphs(
                raw, {}, config, require_labels=True
            )

    def test_three_stage_pipeline_and_held_out_panels(self):
        # Exercise the public preprocessing and training paths with synthetic IDs.
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            raw, cache, out = root / "raw", root / "graphs", root / "run"
            panels = {
                "casf-2013": ["a013", "both", "fail"],
                "casf-2016": ["a016", "both"],
                "refined-set": ["A013", "a016", "both", "fail", "r001", "r002", "r003"],
            }
            for panel, ids in panels.items():
                for i, key in enumerate(ids):
                    folder = raw / panel / key
                    folder.mkdir(parents=True)
                    if panel == "casf-2013" and key == "fail":
                        continue  # Must remain held out even if missing here.
                    (folder / f"{key}_pocket.pdb").write_text(PROTEIN_PDB)
                    ligand = Chem.MolFromMolBlock(self.sdf, removeHs=False)
                    conformer = ligand.GetConformer()
                    for atom in range(ligand.GetNumAtoms()):
                        pos = conformer.GetAtomPosition(atom)
                        pos.x += 0.5 * i
                        conformer.SetAtomPosition(atom, pos)
                    (folder / f"{key}_ligand.sdf").write_text(
                        Chem.MolToMolBlock(ligand)
                    )
            index = root / "index"
            index.write_text(
                "".join(
                    f"{key} x x {5 + i / 2}\n"
                    for i, key in enumerate(panels["refined-set"])
                )
            )
            cfg_path = Path(__file__).resolve().parents[1] / "default.yaml"
            config = yaml.safe_load(cfg_path.read_text())
            config.update(
                device="cpu", stage1_epochs=1, stage2_epochs=1, stage3_epochs=1
            )
            with patch(
                "sys.argv",
                [
                    "loader",
                    "--dataset-dir",
                    str(raw),
                    "--output-dir",
                    str(root),
                    "--config",
                    str(cfg_path),
                ],
            ):
                loader.main()
            (root / "casf_2013_index.txt").write_text("a013 x x 4.5\nboth x x 5.0\n")
            with patch(
                "sys.argv",
                [
                    "build",
                    "--input-dir",
                    str(root),
                    "--output-dir",
                    str(cache),
                    "--config",
                    str(cfg_path),
                    "--index-file",
                    str(index),
                ],
            ):
                build_graph_dataset.main()

            results = training.run_pipeline(config, cache, out)
            splits = json.loads((out / "split_ids.json").read_text())
            self.assertCountEqual(
                splits["train"] + splits["validation"], ["r001", "r002", "r003"]
            )
            for name, expected in (
                ("casf_2013", {"a013": 4.5, "both": 5.0}),
                ("casf_2016", {"a016": 5.5, "both": 6.0}),
            ):
                with (out / f"{name}_predictions.csv").open() as handle:
                    rows = list(csv.DictReader(handle))
                truth = [float(row["Experimental_pK"]) for row in rows]
                preds = [float(row["Predicted_pK"]) for row in rows]
                self.assertEqual(
                    dict(zip((r["PDB_ID"] for r in rows), truth)), expected
                )
                self.assertEqual(
                    training.regression_metrics(truth, preds), results[name]
                )
                self.assertEqual(
                    json.loads((out / f"{name}_test_metrics.json").read_text()),
                    results[name],
                )

            previous, final = [
                torch.load(out / f"stage{i}_best.pt", map_location="cpu")["model_state"]
                for i in (2, 3)
            ]
            for key, value in previous.items():
                if "_edge_reconstructor." in key:
                    self.assertTrue(torch.equal(value, final[key]))
            readout = "affinity_regressor.weight"
            self.assertFalse(torch.equal(previous[readout], final[readout]))
            # Old readouts have identical widths. Shapes alone cannot identify them.
            torch.save({"model_state": previous}, out / "stage2_best.pt")
            with self.assertRaisesRegex(ValueError, "incompatible affinity readout"):
                training.run_pipeline(config, cache, out, "3")
            (out / "split_ids.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed checkpoint splits"):
                training.run_pipeline(config, cache, out, "3")


if __name__ == "__main__":
    unittest.main()
