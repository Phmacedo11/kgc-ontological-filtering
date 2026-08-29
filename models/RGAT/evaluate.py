import json
import torch
from pathlib import Path

from dataset import KGCDataset
from model import RGATRotatE

OUTPUT_BASE = Path(__file__).parent.parent.parent / "results" / "rgat" 


def build_known_triplets(all_triplets):
    """
    For filtered setting: map (h, r) -> set of all known valid tails,
    and (t, r) -> set of all known valid heads.
    """
    known_tails = {}
    known_heads = {}
    for h, r, t in all_triplets:
        known_tails.setdefault((h, r), set()).add(t)
        known_heads.setdefault((t, r), set()).add(h)
    return known_tails, known_heads


@torch.no_grad()
def evaluate(dataset_name: str, scenario: str,
            entity_dim=64, relation_dim=64, num_channels=4,
            device="cuda"):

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

    model_path = OUTPUT_BASE / dataset_name / scenario / "abox" / "model.pt"
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    idx_to_entity = {idx: name for name, idx in data.entity_vocab.items()}
    idx_to_relation = {idx: name for name, idx in data.relation_vocab.items()}

    all_triplets = data.train_triplets + data.valid_triplets + data.test_triplets
    known_tails, known_heads = build_known_triplets(all_triplets)

    entity_emb = model.encode(edge_index, edge_type)  # computed once, reused for all queries
    num_entities = data.num_entities
    all_entity_idx = torch.arange(num_entities, device=device)

    forward_results = []
    backward_results = []

    mean_rank_f, mrr_f, hit1_f, hit3_f, hit10_f = 0, 0.0, 0, 0, 0
    mean_rank_b, mrr_b, hit1_b, hit3_b, hit10_b = 0, 0.0, 0, 0, 0

    for h, r, t in data.test_triplets:

        # ---------- forward: predict tail ----------
        h_batch = torch.full((num_entities,), h, dtype=torch.long, device=device)
        r_batch = torch.full((num_entities,), r, dtype=torch.long, device=device)
        scores = model.score(entity_emb, h_batch, r_batch, all_entity_idx)

        true_score = scores[t].item()
        known = known_tails.get((h, r), set()) - {t}
        mask_scores = scores.clone()
        for known_t in known:
            mask_scores[known_t] = float("-inf")

        rank = (mask_scores > true_score).sum().item() + 1
        blockers_idx = (mask_scores > true_score).nonzero(as_tuple=True)[0].tolist()

        mean_rank_f += rank
        mrr_f += 1.0 / rank
        hit1_f += 1 if rank <= 1 else 0
        hit3_f += 1 if rank <= 3 else 0
        hit10_f += 1 if rank <= 10 else 0

        forward_results.append({
            "head": idx_to_entity[h],
            "relation": idx_to_relation[r],
            "tail": idx_to_entity[t],
            "rank": rank,
            "blockers": [idx_to_entity[b] for b in blockers_idx]
        })

        # ---------- backward: predict head ----------
        t_batch = torch.full((num_entities,), t, dtype=torch.long, device=device)
        r_batch = torch.full((num_entities,), r, dtype=torch.long, device=device)
        scores_b = model.score(entity_emb, all_entity_idx, r_batch, t_batch)

        true_score_b = scores_b[h].item()
        known_h = known_heads.get((t, r), set()) - {h}
        mask_scores_b = scores_b.clone()
        for known_hh in known_h:
            mask_scores_b[known_hh] = float("-inf")

        rank_b = (mask_scores_b > true_score_b).sum().item() + 1
        blockers_idx_b = (mask_scores_b > true_score_b).nonzero(as_tuple=True)[0].tolist()

        mean_rank_b += rank_b
        mrr_b += 1.0 / rank_b
        hit1_b += 1 if rank_b <= 1 else 0
        hit3_b += 1 if rank_b <= 3 else 0
        hit10_b += 1 if rank_b <= 10 else 0

        backward_results.append({
            "head": idx_to_entity[h],
            "relation": idx_to_relation[r],
            "tail": idx_to_entity[t],
            "rank": rank_b,
            "blockers": [idx_to_entity[b] for b in blockers_idx_b]
        })

    n = len(data.test_triplets)
    metrics = {
        "forward": {
            "mean_rank": mean_rank_f / n, "mrr": mrr_f / n,
            "hit@1": hit1_f / n, "hit@3": hit3_f / n, "hit@10": hit10_f / n
        },
        "backward": {
            "mean_rank": mean_rank_b / n, "mrr": mrr_b / n,
            "hit@1": hit1_b / n, "hit@3": hit3_b / n, "hit@10": hit10_b / n
        }
    }
    metrics["average"] = {
        k: (metrics["forward"][k] + metrics["backward"][k]) / 2
        for k in metrics["forward"]
    }

    output_dir = OUTPUT_BASE / dataset_name / scenario / "abox"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "eval_forward.json", "w", encoding="utf-8") as f:
        json.dump(forward_results, f, ensure_ascii=False, indent=2)

    with open(output_dir / "eval_backward.json", "w", encoding="utf-8") as f:
        json.dump(backward_results, f, ensure_ascii=False, indent=2)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    print("Datasets disponíveis: yago, db")
    dataset = input("Escolha o dataset: ").strip().lower()

    print("Cenários disponíveis: transductive, inductive")
    scenario = input("Escolha o cenário: ").strip().lower()

    num_channels = int(input("Número de canais (K) usado no treino: ").strip())
    entity_dim = int(input("Dimensão dos embeddings usada no treino: ").strip())

    if dataset not in ("yago", "db"):
        print(f"Dataset '{dataset}' inválido. Escolha 'yago' ou 'db'.")
    elif scenario not in ("transductive", "inductive"):
        print(f"Cenário '{scenario}' inválido. Escolha 'transductive' ou 'inductive'.")
    else:
        print(f"\n=== RGAT | {dataset} | {scenario} ===")
        evaluate(dataset, scenario, entity_dim=entity_dim, relation_dim=entity_dim, num_channels=num_channels)