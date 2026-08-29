"""
Adapt data/original_source/{dataset}/{scenario}/ into the per-model input
formats expected by DRUM, SimKGC, and (eventually) NBFNet.

Supersedes build_drum_simkgc.py and convert_to_json.py, which are kept
around for reference but should no longer be run.
"""

import json
import shutil
from pathlib import Path

BASE = Path(__file__).parent / "original_source"
DRUM_DST = Path(__file__).parent / "drum"
SIMKGC_DST = Path(__file__).parent / "simkgc"


DATASETS = ["yago", "db"]
SCENARIOS = ["transductive", "inductive"]

Triplet = tuple[str, str, str]


# ---------------------------------------------------------------------------
# Shared I/O helpers (module-level: stateless, used by more than one adapter)
# ---------------------------------------------------------------------------

def read_triplets(path: Path) -> list[Triplet]:
    triplets: list[Triplet] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                triplets.append((parts[0], parts[1], parts[2]))
    return triplets


def unique_ordered(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_triplets(path: Path, triplets: list[Triplet]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for h, r, t in triplets:
            f.write(f"{h} {r} {t}\n")


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# DRUM
# ---------------------------------------------------------------------------

class DRUMAdapter:
    def adapt_transductive(self, dataset: str) -> dict:
        src = BASE / dataset / "transductive"
        dst = DRUM_DST / dataset / "transductive"

        for fname in ["train.txt", "valid.txt", "test.txt"]:
            copy_file(src / fname, dst / fname)

        for fname in ["type.txt", "onto.txt"]:
            if (src / fname).exists():
                copy_file(src / fname, dst / fname)

        all_triplets: list[Triplet] = []
        for fname in ["train.txt", "valid.txt", "test.txt"]:
            all_triplets.extend(read_triplets(src / fname))

        entities = unique_ordered(
            [h for h, r, t in all_triplets] + [t for h, r, t in all_triplets]
        )
        write_lines(dst / "entities.txt", entities)

        relations = unique_ordered([r for h, r, t in all_triplets])
        write_lines(dst / "relations.txt", relations)

        facts = unique_ordered(all_triplets)
        write_triplets(dst / "facts.txt", facts)

        return {
            "entities": len(entities),
            "relations": len(relations),
            "facts": len(facts),
        }

    def adapt_inductive(self, dataset: str) -> dict:
        src = BASE / dataset / "inductive"
        dst = DRUM_DST / dataset / "inductive"

        for fname in ["train.txt", "valid.txt", "test.txt"]:
            copy_file(src / fname, dst / fname)

        for fname in ["type.txt", "type_test.txt", "onto.txt", "onto_test.txt"]:
            if (src / fname).exists():
                copy_file(src / fname, dst / fname)

        train_triplets = read_triplets(src / "train.txt")
        valid_triplets = read_triplets(src / "valid.txt")
        test_triplets = read_triplets(src / "test.txt")

        ents_train = unique_ordered(
            [h for h, r, t in train_triplets] + [t for h, r, t in train_triplets]
        )
        write_lines(dst / "entities_train.txt", ents_train)

        ents_test = unique_ordered(
            [h for h, r, t in test_triplets] + [t for h, r, t in test_triplets]
        )
        write_lines(dst / "entities_test.txt", ents_test)

        all_triplets = train_triplets + valid_triplets + test_triplets
        relations = unique_ordered([r for h, r, t in all_triplets])
        write_lines(dst / "relations.txt", relations)

        facts_train = unique_ordered(train_triplets)
        write_triplets(dst / "facts_train.txt", facts_train)

        facts_test = unique_ordered(test_triplets)
        write_triplets(dst / "facts_test.txt", facts_test)

        return {
            "entities_train": len(ents_train),
            "entities_test": len(ents_test),
            "relations": len(relations),
            "facts_train": len(facts_train),
            "facts_test": len(facts_test),
        }


# ---------------------------------------------------------------------------
# SimKGC
# ---------------------------------------------------------------------------

class SimKGCAdapter:
    def _triplet_to_json(self, head: str, relation: str, tail: str) -> dict:
        return {
            "head_id": head,
            "head": head.replace("_", " "),
            "relation": relation,
            "tail_id": tail,
            "tail": tail.replace("_", " "),
        }

    def _entity_to_json(self, entity_id: str) -> dict:
        return {
            "entity_id": entity_id,
            "entity": entity_id.replace("_", " "),
            "entity_desc": entity_id.replace("_", " "),
        }

    def _entity_ids_from_triplets(self, triplets: list[Triplet]) -> list[str]:
        # Walk (head, tail) per triplet rather than all-heads-then-all-tails,
        # so entity order matches the order entities first appear in the data.
        ids = []
        for h, _, t in triplets:
            ids.append(h)
            ids.append(t)
        return unique_ordered(ids)

    def adapt_transductive(self, dataset: str) -> dict:
        src = BASE / dataset / "transductive"
        dst = SIMKGC_DST / dataset / "transductive"

        splits: dict[str, list[Triplet]] = {}
        for split in ("train", "valid", "test"):
            triplets = read_triplets(src / f"{split}.txt")
            splits[split] = triplets
            write_json(
                dst / f"{split}.json",
                [self._triplet_to_json(h, r, t) for h, r, t in triplets],
            )

        all_triplets = splits["train"] + splits["valid"] + splits["test"]
        entity_ids = self._entity_ids_from_triplets(all_triplets)
        entities = [self._entity_to_json(e) for e in entity_ids]
        write_json(dst / "entities.json", entities)

        return {
            "train": len(splits["train"]),
            "valid": len(splits["valid"]),
            "test": len(splits["test"]),
            "entities": len(entities),
        }

    def adapt_inductive(self, dataset: str) -> dict:
        src = BASE / dataset / "inductive"
        dst = SIMKGC_DST / dataset / "inductive"

        splits: dict[str, list[Triplet]] = {}
        for split in ("train", "valid", "test"):
            triplets = read_triplets(src / f"{split}.txt")
            splits[split] = triplets
            write_json(
                dst / f"{split}.json",
                [self._triplet_to_json(h, r, t) for h, r, t in triplets],
            )

        ents_train_ids = self._entity_ids_from_triplets(splits["train"])
        ents_test_ids = self._entity_ids_from_triplets(splits["test"])
        entities_train = [self._entity_to_json(e) for e in ents_train_ids]
        entities_test = [self._entity_to_json(e) for e in ents_test_ids]
        write_json(dst / "entities_train.json", entities_train)
        write_json(dst / "entities_test.json", entities_test)

        return {
            "train": len(splits["train"]),
            "valid": len(splits["valid"]),
            "test": len(splits["test"]),
            "entities_train": len(entities_train),
            "entities_test": len(entities_test),
        }



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    drum = DRUMAdapter()
    simkgc = SimKGCAdapter()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for dataset in DATASETS:
        src_dir = BASE / dataset
        if not src_dir.exists():
            print(f"\nSkipping dataset '{dataset}': no source at {src_dir}")
            continue

        print(f"\n{'-' * 50}")
        print(f"  Dataset: {dataset.upper()}")
        print(f"{'-' * 50}")

        for scenario in SCENARIOS:
            if not (src_dir / scenario).exists():
                print(f"  {scenario}: skipped — no source at {src_dir / scenario}")
                continue

            print(f"  {scenario}:")

            drum_fn = drum.adapt_transductive if scenario == "transductive" else drum.adapt_inductive
            drum_stats = drum_fn(dataset)
            print(f"    DRUM   : {drum_stats}")

            simkgc_fn = simkgc.adapt_transductive if scenario == "transductive" else simkgc.adapt_inductive
            simkgc_stats = simkgc_fn(dataset)
            print(f"    SimKGC : {simkgc_stats}")

        
    print("\n" + "=" * 60)
    print("Done.")
    print("=" * 60 + "\n")
