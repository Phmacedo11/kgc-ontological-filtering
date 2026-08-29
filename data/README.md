# Datasets

## Origem

Os dois datasets usados neste projecto — **YAGO21K-610** e **DB45K-165** — vêm do benchmark OEILP, publicado no paper:

> Zhou, W., Zhao, J., Gui, T., Zhang, Q., & Huang, X. (2023). *Inductive Relation Inference of Knowledge Graph Enhanced by Ontology Information*. In Findings of EMNLP 2023, pp. 6491–6502.

O repositório original está em: https://github.com/chasers-of-Qs/OEILP

Foram escolhidos porque já incluem splits inductive com entidades completamente disjuntas entre treino e inferência, e porque cada dataset vem acompanhado de informação ontológica de tipos de entidades — o que é central para os experimentos com filtro TBox deste trabalho.

Os ficheiros de cada dataset têm a seguinte estrutura:

```
train.txt       — triplas de treino (head  relação  tail)
valid.txt       — triplas de validação
test.txt        — triplas de teste (grafo de inferência)
type.txt        — mapeamento entidade → tipo ontológico
type_valid.txt  — tipos para entidades de validação
type_test.txt   — tipos para entidades de teste
onto.txt        — ontologia: relações entre tipos (TBox)
onto_valid.txt
onto_test.txt
```

---

## Conversão para JSON (SimKGC)

O SimKGC espera os dados em JSON. Os ficheiros `.txt` do OEILP seguem o formato:

```
Stuart_Thurgood    isAffiliatedTo    Southend_United_F.C.
```

e precisam de ser convertidos para:

```json
[
  {
    "head_id": "Stuart_Thurgood",
    "relation": "isAffiliatedTo",
    "tail_id": "Southend_United_F.C."
  }
]
```

Para além das triplas, o SimKGC precisa de um dicionário com todas as entidades únicas:

```json
[
  {
    "entity_id": "Stuart_Thurgood",
    "entity": "Stuart Thurgood",
    "entity_desc": "Stuart Thurgood"
  }
]
```

Como os datasets OEILP não incluem descrições textuais das entidades, o campo `entity_desc` é preenchido com o nome da própria entidade — os underscores são substituídos por espaços. Esta adaptação é documentada como decisão metodológica: o SimKGC opera sobre os nomes das entidades em vez de descrições longas.

O script de conversão está em `scripts/convert_to_json.py`.
