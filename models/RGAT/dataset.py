import torch
from pathlib import Path

BASE = Path(__file__).parent.parent.parent / "data" / "drum"

def build_vocab(path):
    vocab = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = line.strip()
            if item and item not in vocab:
                vocab[item] = len(vocab)
    return vocab

def read_triples(path, entity_vocab, relation_vocab):
    triples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                head_idx = entity_vocab.get(parts[0])
                relation_idx = relation_vocab.get(parts[1])
                tail_idx = entity_vocab.get(parts[2])
                triples.append((head_idx, relation_idx, tail_idx))
    return triples

def build_edge_index(triplets, num_relations):
    heads = [h for h, r, t in triplets]
    tails = [t for h, r, t in triplets]
    relations = [r for h, r, t in triplets]

    inv_heads = tails
    inv_tails = heads
    inv_relations = [r + num_relations for r in relations]

    all_heads = heads + inv_heads
    all_tails = tails + inv_tails
    all_relations = relations + inv_relations

    edge_index = torch.tensor([all_heads, all_tails], dtype=torch.long)
    edge_type = torch.tensor(all_relations, dtype=torch.long)

    return edge_index, edge_type


class KGCDataset:
    def __init__(self, dataset: str, scenario: str):
        data_dir = BASE / dataset / scenario

        if scenario == "inductive":
            train_entities = build_vocab(data_dir / "entities_train.txt")
            test_entities_raw = []
            with open(data_dir / "entities_test.txt", encoding="utf-8") as f:
                test_entities_raw = [line.strip() for line in f if line.strip()]

            # combina os dois vocabulários num único espaço de índices
            self.entity_vocab = dict(train_entities)
            for ent in test_entities_raw:
                if ent not in self.entity_vocab:
                    self.entity_vocab[ent] = len(self.entity_vocab)
        else:
            self.entity_vocab = build_vocab(data_dir / "entities.txt")

        self.relation_vocab = build_vocab(data_dir / "relations.txt")

        self.num_entities = len(self.entity_vocab)
        num_relations_original = len(self.relation_vocab)

        self.train_triplets = read_triples(data_dir / "train.txt", self.entity_vocab, self.relation_vocab)
        self.valid_triplets = read_triples(data_dir / "valid.txt", self.entity_vocab, self.relation_vocab)
        self.test_triplets = read_triples(data_dir / "test.txt", self.entity_vocab, self.relation_vocab)

        self.edge_index, self.edge_type = build_edge_index(self.train_triplets, num_relations_original)
        self.num_relations = num_relations_original * 2


if __name__ == "__main__":
    data = KGCDataset("yago", "transductive")
    print(f"Entidades: {data.num_entities}")
    print(f"Relações: {data.num_relations}")
    print(f"Triplas de treino: {len(data.train_triplets)}")
    print(f"Arestas no grafo (com inversas): {data.edge_index.shape[1]}")

