import json
from pathlib import Path

BASE = Path(__file__).parent.parent / "data" / "original_source"

def build_entity_types(data_set : str, scenario : str) -> dict[str, set[str]] :
     
    entity_types: dict[str, set[str]] = {}

    if scenario == "transductive" : 
        path = BASE / data_set / "transductive" / "type.txt"
    elif scenario == "inductive" :
        path = BASE / data_set / "inductive" / "type_test.txt"

    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                entity_types.setdefault(parts[0], set()).add(parts[2])

    return entity_types


def build_isa_hierarchy(data_set : str, scenario : str) -> dict[str, set[str]] :
    
    isa_hierarchy: dict[str, set[str]] = {}

    if scenario == "transductive":
        path = BASE / data_set / "transductive" / "onto.txt"
    elif scenario == "inductive":
        path = BASE / data_set / "inductive" / "onto_test.txt"

    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                if parts[1] in {"isa", "instanceof"}:
                    isa_hierarchy.setdefault(parts[0], set()).add(parts[2])
                if parts[1] == "synonym":
                    isa_hierarchy.setdefault(parts[0], set()).add(parts[2])
                    isa_hierarchy.setdefault(parts[2], set()).add(parts[0])
    
    return isa_hierarchy

def get_all_types(isa_hierarchy: dict[str, set[str]], entity_types: dict[str, set[str]]) -> dict[str, set[str]] :
    
    all_types: dict[str, set[str]] = {}

    for entity in entity_types:
        direct_types = entity_types.get(entity, set())
        expanded_types = direct_types.copy()

        for t in direct_types:
            super_types = isa_hierarchy.get(t, set())
            expanded_types.update(super_types)
        
        all_types[entity] = expanded_types

    return all_types


def relations_range(data_set : str, scenario : str, entity_types) -> dict[str, set[str]] :
    
    relations_range: dict[str, set[str]] = {} #tails type
    relations_domain: dict[str, set[str]] = {} #heads type

    if scenario == "transductive":
        path = BASE / data_set / "transductive" / "train.txt"
        
    elif scenario == "inductive":
        path = BASE / data_set / "inductive" / "train.txt"

    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                h, r, t = parts
                relations_range.setdefault(r, set()).update(entity_types.get(t, set()))
                relations_domain.setdefault(r, set()).update(entity_types.get(h, set()))

    return relations_range, relations_domain

def is_valid(entity, relation, direction, all_types, relations_range, relations_domain):

    tipos = all_types.get(entity, set())
    if not tipos:
        return True  
    if direction == "tail":
        validos = relations_range.get(relation, set())
    else:
        validos = relations_domain.get(relation, set())
    if not validos:
        return True   
    
    return bool(tipos & validos)
    