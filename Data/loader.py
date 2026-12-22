"""Parse PDBbind Core/Refined directories into raw structure dictionaries."""

import argparse
import json
import pickle
from pathlib import Path

import yaml


def benchmark_names(config):
    """The paper holds out both panels together. Retain explicit legacy mode."""
    if config.get("legacy_single_core", False):
        return ("core_set",)
    return ("casf_2013", "casf_2016")


def load_complex_data(dataset_path):
    data = {}
    for complex_path in sorted(dataset_path.iterdir()):
        if not complex_path.is_dir():
            continue
        compound_id = complex_path.name
        paths = {
            "pocket": complex_path / f"{compound_id}_pocket.pdb",
            "ligand": complex_path / f"{compound_id}_ligand.sdf",
        }
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            print(f"[{compound_id}] skipped; missing {missing}")
            continue
        data[compound_id] = {
            key: path.read_text(errors="replace") for key, path in paths.items()
        }
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("Data/PDBbind_dataset")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("Data"))
    parser.add_argument("--config", type=Path, default=Path("default.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panels = benchmark_names(config)
    for split in (*panels, "refined_set"):
        source = args.dataset_dir / split.replace("_", "-")
        if not source.exists():
            raise FileNotFoundError(source)
        if split in panels:
            # Keep the original membership even for missing or unparseable entries.
            ids = sorted(
                path.name.lower() for path in source.iterdir() if path.is_dir()
            )
            if not ids or len(ids) != len(set(ids)):
                raise ValueError(f"empty or duplicate test IDs in {source}")
            (args.output_dir / f"{split}_ids.json").write_text(json.dumps(ids) + "\n")
        data = load_complex_data(source)
        destination = args.output_dir / f"{split}.pkl"
        with destination.open("wb") as handle:
            pickle.dump(data, handle)
        print(f"Saved {len(data)} complexes to {destination}")


if __name__ == "__main__":
    main()
