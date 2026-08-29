# KGC TBox Filter — Ontological Constraint Violations Across KGC Paradigms

> Companion repository for the paper *"Ontological Constraint Violations Across Knowledge Graph Completion Paradigms: A Comparative Study of Rule-Based, Language Model-Based, and Graph Neural Network Approaches"*
>
> Pedro Macedo — Programa de Pós-Graduação em Ciência da Computação, UNIFESP-SJC

---

## Overview

This repository contains the full experimental pipeline for a comparative study of three Knowledge Graph Completion (KGC) paradigms under a shared, post-hoc ontological filtering procedure. The core question investigated is: **do different KGC architectures violate ontological type constraints at different rates, and does enforcing those constraints post-hoc affect their ranking performance differently?**

Three paradigms are compared:

| Model | Paradigm | Reference |
|---|---|---|
| **DRUM** | Rule-based / NeSy | Sadeghian et al., NeurIPS 2019 |
| **SimKGC** | Language model-based | Wang et al., ACL 2022 |
| **RGAT + RotatE** | Graph Neural Network | Chen et al., arXiv 2021 + Sun et al., ICLR 2019 |

Datasets: **YAGO21K-610** and **DB45K-165** from the OEILP benchmark (Zhou et al., EMNLP 2023 Findings).

---

## Repository Structure

```
KGC Experiments/
├── data/
│   ├── original_source/        ← canonical source data (OEILP benchmark)
│   │   ├── yago/
│   │   │   ├── transductive/   ← train.txt, valid.txt, test.txt, type.txt, onto.txt
│   │   │   └── inductive/      ← train.txt, test.txt, type.txt, type_test.txt, onto.txt, onto_test.txt
│   │   └── db/
│   │       ├── transductive/
│   │       └── inductive/
│   ├── drum/                   ← data adapted for DRUM (TAB-separated)
│   │   ├── yago/{transductive,inductive}/
│   │   └── db/{transductive,inductive}/
│   └── simkgc/                 ← data adapted for SimKGC (JSON)
│       ├── yago/{transductive,inductive}/
│       └── db/{transductive,inductive}/
│
├── models/
│   ├── DRUM/                   ← original DRUM repository (adapted)
│   ├── SimKGC/                 ← original SimKGC repository (adapted)
│   └── RGAT/                   ← implemented from scratch
│       ├── dataset.py          ← vocabulary, triple reading, edge index construction
│       ├── model.py            ← RGATLayer, RGATEncoder, RotatEDecoder, RGATRotatE
│       ├── train.py            ← training loop with negative sampling and BCE loss
│       └── evaluate.py         ← ABox evaluation + blocker export for TBox filtering
│
├── scripts/
│   ├── ontology_data_structure.py   ← TBox pipeline: entity types, isa hierarchy, relation range/domain, is_valid()
│   ├── tbox_filter.py               ← filter classes per model (DRUM, SimKGC, RGAT)
│   └── main.py                      ← runs all filters and saves TBox metrics
│
├── results/
│   ├── drum/yago/transductive/{abox,tbox}/
│   ├── simkgc/{yago,db}/{transductive,inductive}/{abox,tbox}/
│   └── rgat/{yago,db}/transductive/{abox,tbox}/
│
└── data/adapt_data.py          ← converts original_source → drum/ and simkgc/ formats
```

---

## Environments

Three separate environments are required, one per model family.

### DRUM — WSL2 (Ubuntu), conda

```bash
conda create -n drum python=3.6
conda activate drum
pip install tensorflow==1.14.0 numpy
```

> DRUM uses TensorFlow 1.x and runs on **CPU only** — incompatible with modern CUDA.

### SimKGC — Windows, venv

```powershell
python -m venv envs\.simkgc
.\envs\.simkgc\Scripts\Activate.ps1
pip install torch==2.2.0+cu118 -f https://download.pytorch.org/whl/torch_stable.html
pip install transformers datasets "numpy<2"
```

### RGAT — Windows, venv

```powershell
python -m venv envs\.rgat
.\envs\.rgat\Scripts\Activate.ps1
pip install torch==2.2.0+cu118 -f https://download.pytorch.org/whl/torch_stable.html
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.2.0+cu118.html
pip install torch-geometric "numpy<2"
```

---

## Data Preparation

All data originates from the [OEILP benchmark](https://github.com/chasers-of-Qs/OEILP) (Zhou et al., EMNLP 2023). Place the raw files under `data/original_source/` following the structure above, then run:

```powershell
python data/adapt_data.py
```

This generates the model-specific formats under `data/drum/` and `data/simkgc/`. The RGAT implementation reads directly from `data/drum/` (same TAB-separated format).

---

## Running the Models

### DRUM

```bash
# WSL2, conda drum environment
cd models/DRUM
python src/main.py \
  --datadir=../../data/drum/yago/transductive \
  --exps_dir=../../results/drum/yago/transductive \
  --exp_name=abox \
  --seed=42 \
  --max_epoch=10
```

After training, evaluate:

```bash
python src/evaluate.py \
  --preds=../../results/drum/yago/transductive/abox/test_predictions.txt \
  --raw
```

### SimKGC

```powershell
# Windows, .simkgc environment
cd models/SimKGC/SimKGC

# Train
python train.py \
  --task yago \
  --train-path ..\..\..\data\simkgc\yago\transductive\train.json \
  --valid-path ..\..\..\data\simkgc\yago\transductive\valid.json \
  --model-dir ..\..\..\results\simkgc\yago\transductive\abox \
  --seed 42 --epochs 10 --batch-size 128

# Evaluate
python evaluate.py \
  --task yago --is-test \
  --train-path ..\..\..\data\simkgc\yago\transductive\train.json \
  --valid-path ..\..\..\data\simkgc\yago\transductive\test.json \
  --eval-model-path ..\..\..\results\simkgc\yago\transductive\abox\model_best.mdl
```

### RGAT

```powershell
# Windows, .rgat environment
cd models/RGAT

# Train (interactive menu)
python train.py

# Evaluate (interactive menu)
python evaluate.py
```

The interactive menus prompt for dataset (`yago`/`db`), scenario (`transductive`/`inductive`), and hyperparameters. Results are saved under `results/rgat/{dataset}/{scenario}/abox/`.

---

## TBox Filtering Pipeline

After generating predictions for all models, run the filtering pipeline:

```powershell
python scripts/main.py
```

This reads each model's prediction files, applies the ontological filter defined in `scripts/ontology_data_structure.py`, and saves TBox-filtered metrics under `results/{model}/{dataset}/{scenario}/tbox/metrics.json`.

### How the filter works

The filter is built from three components of the ontology:

- **entity\_type**: direct type annotations from `type.txt` / `type_test.txt`
- **isa\_hierarchy**: subsumption relations (`isa`, `instanceof`, `synonym`) from `onto.txt` / `onto_test.txt`
- **relation\_range / relation\_domain**: inferred from type-consistent entity co-occurrences in `train.txt`

A candidate entity `e` is valid for a relation `r` in direction `d` if and only if its expanded type set (direct types + one level of supertypes) intersects the observed range (or domain) of `r`. Candidates without type annotations, or relations without observed type constraints, are conservatively treated as valid.

---

## Key Results

### Transductive — YAGO21K-610

| Model | Condition | MRR | Hits@1 | Hits@10 | Mean Rank |
|---|---|---|---|---|---|
| DRUM | ABox | 0.4535 | — | 0.8029 | 51.43 |
| DRUM | TBox | 0.5587 | 0.4438 | 0.8055 | 47.28 |
| SimKGC | ABox | 0.0696 | 0.0411 | 0.1159 | 904.4 |
| SimKGC | TBox | 0.0696 | 0.0410 | 0.1161 | 903.7 |
| RGAT | ABox | 0.0619 | 0.0353 | 0.1093 | 2914.8 |
| RGAT | TBox | 0.0634 | 0.0367 | 0.1110 | 2586.9 |

### Transductive — DB45K-165

| Model | Condition | MRR | Hits@1 | Hits@10 | Mean Rank |
|---|---|---|---|---|---|
| DRUM | — | not evaluated (CPU memory) | | | |
| SimKGC | ABox | 0.1407 | 0.0731 | 0.2762 | 1501.3 |
| SimKGC | TBox | 0.1409 | 0.0731 | 0.2764 | 1475.6 |
| RGAT | ABox | 0.0742 | 0.0393 | 0.1384 | 4813.8 |
| RGAT | TBox | 0.0840 | 0.0452 | 0.1560 | 1827.3 |

### Top-1 Ontological Violation Rate

| Model | Dataset | Forward | Backward |
|---|---|---|---|
| DRUM | YAGO | 21.68% | — |
| SimKGC | YAGO | 0.03% | 0.00% |
| SimKGC | DB | 0.15% | 0.00% |
| RGAT | YAGO | 14.41% | 3.20% |
| RGAT | DB | 30.86% | 26.40% |

**Key finding:** SimKGC, despite relying purely on textual similarity with no explicit structural signal, exhibits by far the lowest violation rate. DRUM and RGAT, which reason over graph structure, show substantially higher rates — the opposite of the initial hypothesis. This suggests that the surface-level semantics of entity names already implicitly cluster entities by type, even without any ontological supervision.

---

## Known Limitations

- **TBox coverage**: 33.4% of YAGO entities have type annotations; reported violation rates are lower bounds on true violations.
- **DRUM on DB45K-165**: could not be evaluated due to CPU memory constraints imposed by TensorFlow 1.x incompatibility with modern CUDA.
- **RGAT inductive scenario**: the `nn.Embedding`-based encoder is not truly inductive — entities unseen at training time have unlearned embeddings. RGAT is therefore evaluated only in the transductive scenario.
- **SimKGC without text descriptions**: neither YAGO21K-610 nor DB45K-165 provides free-text entity descriptions; SimKGC entity representations are derived solely from entity identifiers, which may underestimate its typical performance on description-rich benchmarks.
- **RGAT hyperparameters**: K=4 (YAGO) and K=8 (DB) were chosen heuristically, not via grid search.

---

## Bugs Fixed During Development

Three non-trivial bugs were identified and fixed during the experimental phase:

1. **RotatEDecoder** was initialized with `relation_dim` instead of `num_relations` as the `nn.Embedding` size — caused a CUDA index error on DB45K-165 (where 460 relation indices exceeded the 64-entry table), but not on YAGO (60 indices happened to fit within a 64-entry table).

2. **SimKGC inductive evaluation** incorrectly filtered entity candidates through the training vocabulary (`dict_hub.py` pointed to `args.eval_model_path` instead of `entities_test_path`), causing trivially inflated MRR. Fixed in `dict_hub.py` and `triplet.py`.

3. **DB45K-165 encoding corruption**: Slavic characters (e.g., `Škoda` → `Å koda`) cause ~60 triplets to have 4+ tokens instead of 3 when split by whitespace. The `adapt_data.py` adapter silently discards these malformed lines (`if len(parts) == 3`), resulting in a consistent 230-relation vocabulary rather than the 245 suggested by naïve whitespace counting. Documented as a data quality limitation.

---

## Reproducibility

All experiments use `seed=42`. The RGAT model was trained with:
- `entity_dim=64`, `relation_dim=64`
- `num_channels=4` (YAGO), `num_channels=8` (DB)
- `lr=5e-3`, `num_epochs=40`, `batch_size=256`, `num_negatives=10`
- Hardware: NVIDIA RTX 3060 Ti (8GB VRAM)

---

## Citation

If you use this code or pipeline, please cite the companion paper and the datasets:

```bibtex
@inproceedings{zhou2023oeilp,
  title     = {Inductive Relation Inference of Knowledge Graph Enhanced by Ontology Information},
  author    = {Zhou, Wentao and Zhao, Jun and Gui, Tao and Zhang, Qi and Huang, Xuanjing},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2023},
  year      = {2023}
}

@inproceedings{sadeghian2019drum,
  title     = {{DRUM}: End-To-End Differentiable Rule Mining On Knowledge Graphs},
  author    = {Sadeghian, Ali and Armandpour, Mohammadreza and Ding, Patrick and Wang, Daisy Zhe},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2019}
}

@inproceedings{wang2022simkgc,
  title     = {{SimKGC}: Simple Contrastive Knowledge Graph Completion with Pre-trained Language Models},
  author    = {Wang, Liang and Zhao, Wei and Wei, Zhuoyu and Liu, Jingming},
  booktitle = {Proceedings of ACL 2022},
  year      = {2022}
}

@article{chen2021rgat,
  title   = {r-{GAT}: Relational Graph Attention Network for Multi-Relational Graphs},
  author  = {Chen, Meiqi and Zhang, Yuan and Kou, Xiaoyu and Li, Yuntao and Zhang, Yan},
  journal = {arXiv preprint arXiv:2109.05922},
  year    = {2021}
}
```

---

## License

Code written for this project (scripts/, models/RGAT/) is released under the MIT License. The DRUM and SimKGC subdirectories retain their respective original licenses.
