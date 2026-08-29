# Understanding `adapt_data.py`

This file explains *why* `adapt_data.py` is written the way it is, for
someone learning Python who already understands the basics (variables,
functions, loops) but wants to see how those pieces compose into a small,
real script.

## Why `pathlib.Path` instead of string concatenation

Old-style Python code builds paths like this:

```python
path = "data" + "/" + "original_source" + "/" + "yago" + "/" + "train.txt"
```

or with `os.path`:

```python
path = os.path.join("data", "original_source", "yago", "train.txt")
```

Both work, but they're clunky and `os.path.join` returns a plain string —
you can't ask a string "does this exist?" or "give me your parent
directory" without importing more functions from `os.path`.

`pathlib.Path` turns a path into an *object* with methods attached:

```python
from pathlib import Path
BASE = Path(__file__).parent / "original_source"
src = BASE / "yago" / "transductive"
```

The `/` operator is overloaded to join path segments — that's a deliberate,
readable design choice in the `pathlib` module, not a coincidence. Once you
have a `Path` object you get behavior for free:

```python
src.exists()              # True/False, no need to import anything else
(src / "type.txt").exists()
dst.parent.mkdir(parents=True, exist_ok=True)   # create the folder if missing
```

`Path(__file__).parent` also makes the script location-independent: it
always resolves paths relative to *where this file lives on disk*, not
relative to whatever directory you happened to run Python from.

## Why plain functions for I/O, but classes for model logic

Look at the top of the file:

```python
def read_triplets(path: Path) -> list[Triplet]: ...
def unique_ordered(seq): ...
def write_lines(path: Path, lines: list[str]) -> None: ...
```

These are **stateless**: give them an input, they give you an output, and
they don't care who calls them or in what order. `read_triplets` doesn't
need to remember anything about DRUM or SimKGC — it just reads a file. A
class would be overkill here; it would add a `self` and an `__init__` for
no reason. Plain functions are the right tool when there's no state to
carry between calls.

Compare that to `DRUMAdapter`:

```python
class DRUMAdapter:
    def adapt_transductive(self, dataset: str) -> dict: ...
    def adapt_inductive(self, dataset: str) -> dict: ...
```

`adapt_transductive` and `adapt_inductive` are two methods that belong
together — they're both "the rules for producing DRUM's input format,"
just for two different data layouts. Grouping them under one name
(`DRUMAdapter`) tells the reader "these two methods are related, they
implement the same contract for the same consumer." That's the principle:
**use a function when behavior is stateless and general-purpose; use a
class when several pieces of behavior are conceptually related and you
want a single name to refer to all of them.**

(In this particular file the classes don't actually hold any instance
state in `__init__` — no attributes are set. That's fine. The grouping
itself, not instance state, is the reason they're classes here.)

## Why one class per model, not one parameterized class or three files

You might ask: why not write `Adapter(model="drum")` and branch internally,
or `if model == "drum": ...`? Or why not split into `drum_adapter.py`,
`simkgc_adapter.py`, `nbfnet_adapter.py`?

**One class with a `model` parameter** would mean every method has to
branch on what kind of model it's building for:

```python
def adapt_transductive(self, dataset, model):
    if model == "drum":
        ...
    elif model == "simkgc":
        ...
```

That couples three unrelated formats into one block of logic, and adding a
fourth model means editing every method instead of adding one class.

**Three separate files** would work, but for a script this size (three
small classes, a handful of shared helpers) it adds friction: three
imports, three things to keep open while you read the code, more places to
remember where something lives. Splitting files pays off when each part
grows large enough that scrolling through one file becomes painful — that's
not the case yet here.

**One class per model** is the middle ground: each class is a self-contained
answer to "how do I turn the original source into format X," they share the
module-level helpers, and they all live in one file you can read top to
bottom in a few minutes. If `NBFNetAdapter` grows to 200 lines once its
format is decided, *that's* the point where pulling it into its own file
starts paying for itself.

## Why `NBFNetAdapter` exists as a stub

```python
class NBFNetAdapter:
    def adapt_transductive(self, dataset: str) -> dict:
        raise NotImplementedError("NBFNet data format not yet decided")
```

The format NBFNet needs depends on an undecided choice (TorchDrug-based
`DeepGraphLearning/NBFNet` vs. PyG-based `A*Net`), so there's nothing to
implement yet. But the *shape* of the class — same two methods,
`adapt_transductive` and `adapt_inductive`, same signature as the other two
adapters — is decided now. That's the point of writing the stub: when the
format question is settled, you fill in the method bodies and nothing else
in the file has to change. The `__main__` block already calls
`nbfnet.adapt_transductive(dataset)` and is ready to print real stats
instead of "skipped" the moment the method stops raising.

This is a common pattern: design the *interface* (what methods exist, what
they take, what they return) before you know the *implementation*. It lets
the rest of the codebase commit to a shape without waiting on the open
question.

## Why `unique_ordered()` instead of `set()`

If you only care about uniqueness, Python's built-in `set()` does it in one
line:

```python
unique_entities = set(all_entities)
```

But a `set` does not preserve order — iterating it can give you a different
order each time you run the script (or at least, an order you can't predict
just by reading the code). For this project, order matters because:

```python
entities = unique_ordered(...)
write_lines(dst / "entities.txt", entities)
```

`entities.txt` assigns each entity an implicit ID by its line number — line
0 is entity 0, line 1 is entity 1, etc. Several downstream tools (and any
code doing `random.seed(42)` for reproducible train/test splits or
negative sampling) depend on that mapping being **stable across runs**. If
re-running `adapt_data.py` produced entities in a different order each
time, every "reproducible" experiment seeded with 42 would silently use a
different entity-to-ID mapping than last time, breaking comparisons between
runs.

`unique_ordered` solves this with a manual loop and a `set` used only for
the *membership check*, not for storage:

```python
def unique_ordered(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
```

`seen` (a `set`) gives O(1) "have I seen this before?" lookups. `out` (a
`list`) preserves the exact order items first appeared in `seq`. You get
the speed of a set and the determinism of a list.

## Why type hints

```python
def read_triplets(path: Path) -> list[Triplet]:
```

`path: Path` and `-> list[Triplet]` don't change what the code *does* —
Python doesn't enforce them at runtime. They're documentation that your
editor and type checkers (like `mypy` or `pyright`) can verify for you. If
you accidentally call `read_triplets("some string")` instead of
`read_triplets(Path("some string"))`, a type checker can flag it before you
run the code. They also save the reader a trip into the function body just
to find out what kind of thing comes back — `-> list[Triplet]` tells you
immediately that you get back a list of `(head, relation, tail)` tuples.

`Triplet` itself is defined once:

```python
Triplet = tuple[str, str, str]
```

so every signature that deals with triplets says `list[Triplet]` instead of
repeating `list[tuple[str, str, str]]` everywhere — same idea as the `BASE`
constant, but for a *type* instead of a *value*.

## Walkthrough: `DRUMAdapter.adapt_transductive`

```python
def adapt_transductive(self, dataset: str) -> dict:
    src = BASE / dataset / "transductive"
    dst = DRUM_DST / dataset / "transductive"
```
Build the two paths we need: where the raw data lives (`src`) and where
DRUM's copy should go (`dst`). For `dataset="yago"` that's
`data/original_source/yago/transductive` and `data/drum/yago/transductive`.

```python
    for fname in ["train.txt", "valid.txt", "test.txt"]:
        copy_file(src / fname, dst / fname)
```
DRUM needs its own copy of the three splits sitting next to the files it
generates (rather than reading from `original_source` directly), so we copy
them byte-for-byte. `copy_file` creates `dst`'s parent folder first, in case
`data/drum/yago/transductive/` doesn't exist yet.

```python
    for fname in ["type.txt", "onto.txt"]:
        if (src / fname).exists():
            copy_file(src / fname, dst / fname)
```
These two files are optional extras (ontology / type information) — not
every dataset has them. The `if (src / fname).exists()` guard means "copy
it only if it's actually there," so the script doesn't crash on datasets
that don't include ontology data.

```python
    all_triplets: list[Triplet] = []
    for fname in ["train.txt", "valid.txt", "test.txt"]:
        all_triplets.extend(read_triplets(src / fname))
```
Read all three splits and pour every triplet into one flat list. We need
the full picture (train + valid + test combined) to know every entity and
relation that appears anywhere in the dataset — DRUM expects one shared
vocabulary across all splits, not three separate ones.

```python
    entities = unique_ordered(
        [h for h, r, t in all_triplets] + [t for h, r, t in all_triplets]
    )
    write_lines(dst / "entities.txt", entities)
```
`[h for h, r, t in all_triplets]` is a list comprehension — shorthand for
"loop over `all_triplets`, unpack each tuple into `h, r, t`, and collect
`h`." It's equivalent to:

```python
heads = []
for h, r, t in all_triplets:
    heads.append(h)
```
but in one line. We build the list of every head, then every tail,
concatenate them with `+`, and deduplicate with `unique_ordered` (in that
order — see the section above on why order matters). The result is written
to `entities.txt`, one entity per line.

```python
    relations = unique_ordered([r for h, r, t in all_triplets])
    write_lines(dst / "relations.txt", relations)
```
Same idea, but for the relation slot of each triplet — DRUM needs to know
every relation type that appears in the data.

```python
    facts = unique_ordered(all_triplets)
    write_triplets(dst / "facts.txt", facts)
```
`facts.txt` is the deduplicated union of all triplets across all three
splits — DRUM uses this as its full background knowledge graph during
training. `unique_ordered` works here too because tuples are hashable and
comparable, just like strings.

```python
    return {
        "entities": len(entities),
        "relations": len(relations),
        "facts": len(facts),
    }
```
Finally, return a small `dict` of counts so the caller (the `__main__`
block) can print a summary without having to re-derive these numbers
itself.

## Other Python idioms in this file

**f-strings** — `f"{h} {r} {t}\n"` embeds variable values directly inside a
string. It's the modern replacement for `"%s %s %s\n" % (h, r, t)` or
`"{} {} {}\n".format(h, r, t)` — same result, easier to read because the
variable sits exactly where its value will appear.

**`with open(...) as f:`** — a context manager. It guarantees the file gets
closed automatically once the indented block ends, even if an exception is
raised partway through writing. Without `with`, you'd have to remember to
call `f.close()` yourself, and a crash mid-write could leave the file open
or only partially flushed to disk.

**dicts as named return values** — `return {"entities": len(entities), ...}`
gives the caller `result["entities"]` instead of an ambiguous tuple like
`return (len(entities), len(relations), len(facts))` where you'd have to
remember the position-to-meaning mapping.

**sets for membership testing** — inside `unique_ordered`, `seen` is a
`set()` purely to answer "have I seen `x` before?" in constant time,
regardless of how many items have been seen so far. A `list` would also
work (`if x not in out`) but checking membership in a list gets slower as
the list grows; a set stays fast.
