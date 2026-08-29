import torch
import torch.nn.functional as F
from pathlib import Path

from dataset import KGCDataset
from model import RGATRotatE

OUTPUT_BASE = Path(__file__).parent.parent.parent / "results" / "rgat" 


def negative_sampling(triplets, num_entities, num_negatives):
    """
    For each positive triplet, generate `num_negatives` corrupted versions.
    Half corrupt the tail, half corrupt the head.
    """
    h = torch.tensor([t[0] for t in triplets], dtype=torch.long)
    r = torch.tensor([t[1] for t in triplets], dtype=torch.long)
    t = torch.tensor([t[2] for t in triplets], dtype=torch.long)

    batch_size = len(triplets)

    # repeat each positive num_negatives times
    h_neg = h.repeat_interleave(num_negatives)
    r_neg = r.repeat_interleave(num_negatives)
    t_neg = t.repeat_interleave(num_negatives)

    # random replacement entities
    random_entities = torch.randint(0, num_entities, (batch_size * num_negatives,))

    # decide which half corrupts head vs tail
    corrupt_tail_mask = torch.rand(batch_size * num_negatives) < 0.5

    t_neg = torch.where(corrupt_tail_mask, random_entities, t_neg)
    h_neg = torch.where(~corrupt_tail_mask, random_entities, h_neg)

    return h, r, t, h_neg, r_neg, t_neg


def train(dataset_name: str, scenario: str,
          entity_dim=64, relation_dim=64, num_channels=8,
          num_negatives=20, batch_size=256, num_epochs=40,
          lr=5e-3, device="cuda"):

    data = KGCDataset(dataset_name, scenario)
    edge_index = data.edge_index.to(device)
    edge_type = data.edge_type.to(device)

    model = RGATRotatE(
        num_entities=data.num_entities,
        num_relations=data.num_relations,
        entity_dim=entity_dim,
        relation_dim=relation_dim,
        num_channels=num_channels,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_triplets = data.train_triplets
    num_batches = (len(train_triplets) + batch_size - 1) // batch_size

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        perm = torch.randperm(len(train_triplets))
        shuffled = [train_triplets[i] for i in perm]

        for b in range(num_batches):
            batch = shuffled[b * batch_size: (b + 1) * batch_size]
            if not batch:
                continue

            h, r, t, h_neg, r_neg, t_neg = negative_sampling(batch, data.num_entities, num_negatives)
            h, r, t = h.to(device), r.to(device), t.to(device)
            h_neg, r_neg, t_neg = h_neg.to(device), r_neg.to(device), t_neg.to(device)

            entity_emb = model.encode(edge_index, edge_type)

            pos_score = model.score(entity_emb, h, r, t)
            neg_score = model.score(entity_emb, h_neg, r_neg, t_neg)

            scores = torch.cat([pos_score, neg_score])
            labels = torch.cat([
                torch.ones_like(pos_score),
                torch.zeros_like(neg_score)
            ])

            loss = F.binary_cross_entropy_with_logits(scores, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{num_epochs} — loss: {avg_loss:.4f}")

    output_dir = OUTPUT_BASE / dataset_name / scenario / "abox"
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "model.pt")
    print(f"Model saved to {output_dir / 'model.pt'}")

    return model, data


if __name__ == "__main__":
    print("Datasets disponíveis: yago, db")
    dataset = input("Escolha o dataset: ").strip().lower()

    print("Cenários disponíveis: transductive, inductive")
    scenario = input("Escolha o cenário: ").strip().lower()

    if dataset not in ("yago", "db"):
        print(f"Dataset '{dataset}' inválido. Escolha 'yago' ou 'db'.")
    elif scenario not in ("transductive", "inductive"):
        print(f"Cenário '{scenario}' inválido. Escolha 'transductive' ou 'inductive'.")
    else:
        print(f"\n=== Treinando RGAT | {dataset} | {scenario} ===")
        train(dataset, scenario, entity_dim=64, relation_dim=64, num_channels=8,
          num_negatives=20, batch_size=256,num_epochs=40, lr=5e-3, device="cuda")
      