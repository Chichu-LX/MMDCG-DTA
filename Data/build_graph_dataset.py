"""Build paper-aligned graph caches from the parsed PDBbind dictionaries."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import yaml

from .loader import benchmark_names
from .graphs import (
    build_atom_interaction_graph,
    build_ligand_atom_graph,
    build_ligand_fragment_graph,
    build_protein_atom_graph,
    build_protein_residue_graph,
    build_substructure_interaction_graph,
)


def load_affinity_labels(index_file: Path) -> dict[str, float]:
    labels: dict[str, float] = {}
    for line in index_file.read_text().splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[0].startswith("#"):
            continue
        try:
            value = float(fields[3])
        except ValueError:
            continue
        if math.isfinite(value):
            labels[fields[0].lower()] = value
    if not labels:
        raise ValueError(f"no valid affinity labels in {index_file}")
    return labels


def process_single_complex(compound_id, raw, labels, config):
    # Preserve all structure lines. Let RDKit parse and sanitize the full record.
    ligand = raw["ligand"]
    pocket = raw["pocket"]
    ligand_atom = build_ligand_atom_graph(ligand, compound_id)
    protein_atom = build_protein_atom_graph(pocket, compound_id)
    ligand_fragment = build_ligand_fragment_graph(ligand, compound_id)
    protein_residue = build_protein_residue_graph(pocket, config["d_res"], compound_id)
    graphs = (ligand_atom, protein_atom, ligand_fragment, protein_residue)
    if any(graph.num_nodes() == 0 for graph in graphs):
        raise ValueError("one or more intra-molecular graphs are empty")

    if ligand_atom.ndata["group"].max().item() >= ligand_fragment.num_nodes():
        raise ValueError("ligand atom-to-fragment mapping is out of range")
    if protein_atom.ndata["group"].max().item() >= protein_residue.num_nodes():
        raise ValueError("protein atom-to-residue mapping is out of range")

    atom_initial = build_atom_interaction_graph(
        ligand_atom, protein_atom, config["d_atom_initial"], compound_id
    )
    atom_candidate = build_atom_interaction_graph(
        ligand_atom, protein_atom, config["d_atom_candidate"], compound_id
    )
    substructure = build_substructure_interaction_graph(
        ligand_fragment, protein_residue, config["d_sub"], compound_id
    )
    return {
        "compound_id": compound_id,
        "ligand_atom_graph": ligand_atom,
        "protein_atom_graph": protein_atom,
        "atom_interaction_graph": atom_initial,
        "atom_candidate_graph": atom_candidate,
        "ligand_fragment_graph": ligand_fragment,
        "protein_residue_graph": protein_residue,
        "substructure_interaction_graph": substructure,
        "label": labels.get(compound_id.lower()),
    }


def build_sample_graphs(dataset, labels, config, *, require_labels=False):
    samples = {}
    missing_labels = []
    failed = 0
    for index, (compound_id, raw) in enumerate(dataset.items(), start=1):
        try:
            sample = process_single_complex(compound_id, raw, labels, config)
            if sample["label"] is None:
                missing_labels.append(compound_id)
                raise ValueError("missing affinity label")
            samples[compound_id] = sample
        except Exception as exc:
            failed += 1
            print(f"[{compound_id}] skipped: {exc}")
        if index % 100 == 0:
            print(f"Processed {index}/{len(dataset)} complexes")
    if require_labels and missing_labels:
        raise ValueError(
            f"missing affinity labels for {len(missing_labels)} valid test structures: "
            + ", ".join(missing_labels[:10])
        )
    print(f"Built {len(samples)} labeled samples; skipped {failed}")
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("Data"))
    parser.add_argument("--index-file", type=Path, default=Path("Data/INDEX_data.2016"))
    parser.add_argument("--config", type=Path, default=Path("default.yaml"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    labels = load_affinity_labels(args.index_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panels = benchmark_names(config)
    for split in (*panels, "refined_set"):
        source = args.input_dir / f"{split}.pkl"
        if not source.exists():
            raise FileNotFoundError(
                f"Missing {source}; run `python -m Data.loader` first"
            )
        with source.open("rb") as handle:
            raw_dataset = pickle.load(handle)
        # Optional per-panel indices preserve panel-specific labels for shared IDs.
        panel_index = args.input_dir / f"{split}_index.txt"
        split_labels = (
            load_affinity_labels(panel_index)
            if split in panels and panel_index.exists()
            else labels
        )
        samples = build_sample_graphs(
            raw_dataset, split_labels, config, require_labels=split in panels
        )
        if not samples:
            raise ValueError(f"no valid labeled complexes for {split}")
        if split in panels:
            manifest = args.input_dir / f"{split}_ids.json"
            ids = json.loads(manifest.read_text())
            if not {key.lower() for key in raw_dataset}.issubset(ids):
                raise ValueError(f"{manifest} does not cover the raw panel")
            (args.output_dir / manifest.name).write_text(json.dumps(ids) + "\n")
        destination = args.output_dir / f"{split}_graphs.pkl"
        with destination.open("wb") as handle:
            pickle.dump(samples, handle)
        print(f"Saved {destination}")


if __name__ == "__main__":
    main()
