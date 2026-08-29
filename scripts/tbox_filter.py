import json
from pathlib import Path
import ontology_data_structure as ods

dataset_path_base = Path(__file__).parent.parent / "data" / "original_source"
triple_pool_path_base = Path(__file__).parent.parent / "results"  #...results/model/dataset/scenario/ontology_scenario

class DRUM:
    def __init__(self, dataset: str, scenario: str):
        entity_types = ods.build_entity_types(dataset, scenario)
        isa_hierarchy = ods.build_isa_hierarchy(dataset, scenario)
        self.all_types = ods.get_all_types(isa_hierarchy, entity_types)
        self.rel_range, self.rel_domain = ods.relations_range(dataset, scenario, entity_types)
        self.prediction_file = triple_pool_path_base / "drum" / dataset / scenario / "abox" / "test_predictions.txt"
        self.predictions = self.read_predictions(self.prediction_file)

    def read_predictions(self, path):
        predictions = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 3:
                    continue
                relation = parts[0]
                head = parts[1]
                true_tail = parts[2]        # ← the right answer, always the last element in DRUM's candidate list
                blockers = parts[3:-1]      # ← blockers, all ranked above the true answer
                predictions.append((relation, head, true_tail, blockers))
        return predictions

    def compute_violation(self) -> tuple[int, int, float]:

        total_violations = 0
        total_predictions = 0

        for relation, head, true_tail, blockers in self.predictions:

            if relation.startswith("inv_"):
                actual_relation = relation[4:]
                direction = "head"
            else:
                actual_relation = relation
                direction = "tail"

            # se não há bloqueadores, o modelo acertou de primeira — top-1 é a própria resposta certa
            top_1 = blockers[0] if blockers else true_tail

            total_predictions += 1

            if not ods.is_valid(top_1, actual_relation, direction,
                                self.all_types, self.rel_range, self.rel_domain):
                total_violations += 1

        violation_rate = total_violations / total_predictions if total_predictions > 0 else 0.0
        return total_predictions, total_violations, violation_rate

    def filter_and_recompute(self) -> dict:

        total_queries = 0
        mean_rank = 0
        mrr = 0.0
        hit1 = 0
        hit3 = 0
        hit10 = 0

        for relation, head, true_tail, blockers in self.predictions:

            if relation.startswith("inv_"):
                actual_relation = relation[4:]
                direction = 'head'
            else:
                actual_relation = relation
                direction = 'tail'

            valid_blockers = [
                c for c in blockers
                if ods.is_valid(c, actual_relation, direction, self.all_types, self.rel_range, self.rel_domain)
            ]

            rank = len(valid_blockers) + 1

            total_queries += 1
            mean_rank += rank
            mrr += 1.0 / rank
            hit1 += 1 if rank <= 1 else 0
            hit3 += 1 if rank <= 3 else 0
            hit10 += 1 if rank <= 10 else 0

        metrics = {
            "total_queries": total_queries,
            "mean_rank": mean_rank / total_queries if total_queries > 0 else 0.0,
            "mrr": mrr / total_queries if total_queries > 0 else 0.0,
            "hit@1": hit1 / total_queries if total_queries > 0 else 0.0,
            "hit@3": hit3 / total_queries if total_queries > 0 else 0.0,
            "hit@10": hit10 / total_queries if total_queries > 0 else 0.0,
        }

        return metrics


class SimKGC:
    def __init__(self, dataset: str, scenario: str):
        entity_types = ods.build_entity_types(dataset, scenario)
        isa_hierarchy = ods.build_isa_hierarchy(dataset, scenario)
        self.all_types = ods.get_all_types(isa_hierarchy, entity_types)
        self.rel_range, self.rel_domain = ods.relations_range(dataset, scenario, entity_types)

        forward_path = triple_pool_path_base / "simkgc" / dataset / scenario / "abox" / "eval_test.json_forward_model_best.mdl.json"
        backward_path = triple_pool_path_base / "simkgc" / dataset / scenario / "abox" / "eval_test.json_backward_model_best.mdl.json"

        self.forward_predictions = self.read_predictions(forward_path)
        self.backward_predictions = self.read_predictions(backward_path)

    def read_predictions(self, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data

    def compute_violation(self, predictions: list, direction: str) -> tuple[int, int, float]:

        total_violations = 0
        total_predictions = 0

        for query in predictions:
            relation = query["relation"]
            pred_tail = query["pred_tail"]

            total_predictions += 1
            if not ods.is_valid(pred_tail, relation, direction, self.all_types, self.rel_range, self.rel_domain):
                total_violations += 1

        violation_rate = total_violations / total_predictions if total_predictions > 0 else 0.0
        return total_predictions, total_violations, violation_rate

    def filter_and_recompute(self, predictions: list, direction: str) -> dict:

        total_queries = 0
        mean_rank = 0
        mrr = 0.0
        hit1 = 0
        hit3 = 0
        hit10 = 0

        for query in predictions:
            relation = query["relation"]
            blockers = query["blockers"]

            valid_blockers = [
                c for c in blockers
                if ods.is_valid(c, relation, direction, self.all_types, self.rel_range, self.rel_domain)
            ]

            rank = len(valid_blockers) + 1

            total_queries += 1
            mean_rank += rank
            mrr += 1.0 / rank
            hit1 += 1 if rank <= 1 else 0
            hit3 += 1 if rank <= 3 else 0
            hit10 += 1 if rank <= 10 else 0

        metrics = {
            "total_queries": total_queries,
            "mean_rank": mean_rank / total_queries if total_queries > 0 else 0.0,
            "mrr": mrr / total_queries if total_queries > 0 else 0.0,
            "hit@1": hit1 / total_queries if total_queries > 0 else 0.0,
            "hit@3": hit3 / total_queries if total_queries > 0 else 0.0,
            "hit@10": hit10 / total_queries if total_queries > 0 else 0.0,
        }

        return metrics

    def run(self) -> dict:
        forward_violation = self.compute_violation(self.forward_predictions, "tail")
        backward_violation = self.compute_violation(self.backward_predictions, "head")

        forward_metrics = self.filter_and_recompute(self.forward_predictions, "tail")
        backward_metrics = self.filter_and_recompute(self.backward_predictions, "head")

        final_metrics = {
            k: (forward_metrics[k] + backward_metrics[k]) / 2
            for k in forward_metrics if k != "total_queries"
        }
        final_metrics["total_queries"] = forward_metrics["total_queries"] + backward_metrics["total_queries"]

        final_metrics["forward_violation_rate"] = forward_violation[2]
        final_metrics["backward_violation_rate"] = backward_violation[2]

        return final_metrics
                    
    
class RGAT:
    def __init__(self, dataset: str, scenario: str):
        entity_types = ods.build_entity_types(dataset, scenario)
        isa_hierarchy = ods.build_isa_hierarchy(dataset, scenario)
        self.all_types = ods.get_all_types(isa_hierarchy, entity_types)
        self.rel_range, self.rel_domain = ods.relations_range(dataset, scenario, entity_types)

        forward_path = triple_pool_path_base / "rgat" / dataset / scenario / "abox" / "eval_forward.json"
        backward_path = triple_pool_path_base / "rgat" / dataset / scenario / "abox" / "eval_backward.json"

        self.forward_predictions = self.read_predictions(forward_path)
        self.backward_predictions = self.read_predictions(backward_path)

    def read_predictions(self, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data

    def compute_violation(self, predictions: list, direction: str) -> tuple[int, int, float]:
        total_violations = 0
        total_predictions = 0

        for query in predictions:
            relation = query["relation"]
            blockers = query["blockers"]
            top_1 = blockers[0] if blockers else query["tail"]

            total_predictions += 1
            if not ods.is_valid(top_1, relation, direction, self.all_types, self.rel_range, self.rel_domain):
                total_violations += 1

        violation_rate = total_violations / total_predictions if total_predictions > 0 else 0.0
        return total_predictions, total_violations, violation_rate

    def filter_and_recompute(self, predictions: list, direction: str) -> dict:
        total_queries = 0
        mean_rank = 0
        mrr = 0.0
        hit1 = 0
        hit3 = 0
        hit10 = 0

        for query in predictions:
            relation = query["relation"]
            blockers = query["blockers"]

            valid_blockers = [
                c for c in blockers
                if ods.is_valid(c, relation, direction, self.all_types, self.rel_range, self.rel_domain)
            ]

            rank = len(valid_blockers) + 1

            total_queries += 1
            mean_rank += rank
            mrr += 1.0 / rank
            hit1 += 1 if rank <= 1 else 0
            hit3 += 1 if rank <= 3 else 0
            hit10 += 1 if rank <= 10 else 0

        return {
            "total_queries": total_queries,
            "mean_rank": mean_rank / total_queries if total_queries > 0 else 0.0,
            "mrr": mrr / total_queries if total_queries > 0 else 0.0,
            "hit@1": hit1 / total_queries if total_queries > 0 else 0.0,
            "hit@3": hit3 / total_queries if total_queries > 0 else 0.0,
            "hit@10": hit10 / total_queries if total_queries > 0 else 0.0,
        }

    def run(self) -> dict:
        forward_violation = self.compute_violation(self.forward_predictions, "tail")
        backward_violation = self.compute_violation(self.backward_predictions, "head")

        forward_metrics = self.filter_and_recompute(self.forward_predictions, "tail")
        backward_metrics = self.filter_and_recompute(self.backward_predictions, "head")

        final_metrics = {
            k: (forward_metrics[k] + backward_metrics[k]) / 2
            for k in forward_metrics if k != "total_queries"
        }
        final_metrics["total_queries"] = forward_metrics["total_queries"] + backward_metrics["total_queries"]
        final_metrics["forward_violation_rate"] = forward_violation[2]
        final_metrics["backward_violation_rate"] = backward_violation[2]

        return final_metrics

        

       