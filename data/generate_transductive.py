import random
from pathlib import Path

SEED = 42
DATA_ROOT = Path(__file__).parent 
DATASETS = ["yago", "db"]


def read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def merge_unique(*paths: Path) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for p in paths:
        for line in read_lines(p):
            if line not in seen:
                seen.add(line)
                result.append(line)
    return result


def split_triplets(
    triplets: list[str], seed: int
) -> tuple[list[str], list[str], list[str]]:
    rng = random.Random(seed)
    shuffled = triplets[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * 0.8)
    n_valid = int(n * 0.1)
    train = shuffled[:n_train]
    valid = shuffled[n_train : n_train + n_valid]
    test = shuffled[n_train + n_valid :]
    return train, valid, test


def unique_entities(triplets: list[str]) -> set[str]:
    entities: set[str] = set()
    for line in triplets:
        parts = line.split()
        if len(parts) >= 2:
            entities.add(parts[0])
            entities.add(parts[2])
    return entities


def process_dataset(dataset: str) -> None:
    ind = DATA_ROOT / "original_source" / dataset / "inductive"
    tra = DATA_ROOT / "original_source" / dataset / "transductive"

    # Step 1 — merge triplet files, deduplicate, shuffle, split
    all_triplets = merge_unique(ind / "train.txt", ind / "valid.txt", ind / "test.txt")
    train, valid, test = split_triplets(all_triplets, SEED)
    write_lines(tra / "train.txt", train)
    write_lines(tra / "valid.txt", valid)
    write_lines(tra / "test.txt", test)

    # Step 2 — merge type files
    all_types = merge_unique(ind / "type.txt", ind / "type_valid.txt", ind / "type_test.txt")
    write_lines(tra / "type.txt", all_types)

    # Step 3 — merge ontology files
    all_onto = merge_unique(ind / "onto.txt", ind / "onto_valid.txt", ind / "onto_test.txt")
    write_lines(tra / "onto.txt", all_onto)

    # Summary
    entities = unique_entities(train + valid + test)
    print(f"\n[{dataset.upper()}]")
    print(f"  Total unique triplets : {len(all_triplets)}")
    print(f"  Train                 : {len(train)}")
    print(f"  Valid                 : {len(valid)}")
    print(f"  Test                  : {len(test)}")
    print(f"  Unique entities       : {len(entities)}")
    print(f"  Unique type entries   : {len(all_types)}")
    print(f"  Unique onto entries   : {len(all_onto)}")


if __name__ == "__main__":
    for ds in DATASETS:
        process_dataset(ds)
    print("\nDone. Inductive data was not modified.")
