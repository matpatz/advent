# Advent

AI-assisted local variable renamer for Luau and Lua source code. Advent takes scripts with decompiler-style local names (`v0`, `v1`, `v2`, ...) and predicts readable, idiomatic names—then applies them safely using a real Luau parser so your code is guaranteed to remain valid.

## What It Does

- **Scope-safe renaming:** Every suggested name is verified by reparsing the output and checking that the local-binding graph is unchanged. Invalid identifiers, keyword collisions, and accidental variable captures are automatically rejected or resolved.
- **CPU-friendly & local-first:** Runs completely offline on CPU—no GPU or cloud API required.
- **Compositional naming:** Automatically combines receiver and member names when confident (for example, `player.Backpack` → `playerBackpack`, `viewportSize:GetChildren()` → `viewportSizeChildren`).
- **Style control:** Output names in `auto`, `camelCase`, `PascalCase`, `snake_case`, or `SCREAMING_SNAKE_CASE`.

---

## Model & Architecture Details

Advent uses a **2-model Multi-View Context-Bag Ensemble** (`v2-mv`) trained on anonymized Luau token windows. Rather than generating arbitrary text, it hashes the local token context (surrounding tokens, syntax roles, and relative positions across 3 views) and scores a 20,000-name vocabulary shortlist.

| Model | Role & Weight | Parameters | Checkpoint Size | Hash Buckets | Embedding Dim | Hidden Dim | Views | Best Val Exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `context-bag-v2-mv-xl` | Primary (`0.60`) | **41.40M** (`41,403,808`) | ~158.6 MB | 262,144 | 128 (`384` total) | 384 | 3 | 42.76% |
| `context-bag-v2-mv-md` | Secondary (`0.40`) | **24.74M** (`24,738,752`) | ~95.0 MB | 196,608 | 96 (`288` total) | 288 | 3 | 42.17% |
| **Default Ensemble** | `0.60 XL + 0.40 MD` | **66.14M** (`66,142,560`) | ~253.7 MB | — | — | — | 3 | — |

**Layer structure per model (`ContextBagRenamer`):**
1. `EmbeddingBag(buckets, dim, mode="mean")` — sparse context hashing across 3 views (`feature_version=5`)
2. `LayerNorm(dim × 3)`
3. Residual MLP: `Linear(dim × 3 → hidden_dim)` → `LayerNorm(hidden_dim)` → `GELU` → `Dropout` (with residual skip connection)
4. `Linear(hidden_dim → 20,000)` — classification head over the 20,000-label shortlist

**Held-out test accuracy (378 files / 32,691 bindings):**
- **43.38%** raw top-1 exact match (**45.31%** case-insensitive)
- **42.60%** exact match after full-file validated rewrite (**44.49%** case-insensitive, **94.06%** bindings renamed, **378/378** files parse-valid)

---

## Quick Setup

### 1. Prerequisites

- **Python 3.11+** (tested on Python 3.13)
- **[Lune](https://lune.run) 0.10.5** — required for parsing Luau and validating renames. Make sure `lune` is on your `PATH`.

### 2. Clone & Install Python Dependencies

```powershell
git clone https://github.com/matpatz/advent.git
cd advent
```

Install PyTorch (CPU) and NumPy into `ai/.deps` (or your own virtual environment):

```powershell
python -m pip install --target ai\.deps torch numpy --index-url https://download.pytorch.org/whl/cpu
```

### 3. Add Model Weights

Model checkpoints (`.pt` files) are not stored directly in Git due to their size. Download the release checkpoints (or place your trained checkpoints) into:

```text
artifacts/models/context-bag-v2-mv-xl/best.pt
artifacts/models/context-bag-v2-mv-md/best.pt
```

> **Tip:** If you only want the faster single-model setup, you only need `context-bag-v2-mv-xl/best.pt` and can pass `--checkpoint artifacts/models/context-bag-v2-mv-xl/best.pt` at inference time.

---

## Usage

### Command Line

Set `PYTHONPATH` so Python can find `advent_ai` and `ai/.deps`, then run `advent_ai.inference.rename`:

**PowerShell (Windows):**
```powershell
$env:PYTHONPATH = "ai/src;ai/.deps"
python -m advent_ai.inference.rename path\to\script.luau --out path\to\renamed.luau
```

**Bash (macOS / Linux):**
```bash
export PYTHONPATH="ai/src:ai/.deps"
python -m advent_ai.inference.rename path/to/script.luau --out path/to/renamed.luau
```

#### Useful CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--out <file>` | *(required)* | Output path for the renamed `.luau`/`.lua` file |
| `--report <file>` | `None` | Save a JSON report with per-binding confidence scores and changes |
| `--style <style>` | `auto` | Naming style: `auto`, `camelCase`, `PascalCase`, `snake_case`, `SCREAMING_SNAKE_CASE` |
| `--min-confidence <0..1>` | `0.3` | Skip renaming bindings when top-1 probability is below this threshold (`0` = rename all) |
| `--no-compose-names` | compositions on | Disable receiver + member compositional naming |
| `--checkpoint <path>` | 2-model ensemble | Override model checkpoint(s); repeat for custom ensembles, pair with `--weight` |
| `--llm-param-fallback` | off | Optional slow local Ollama pass for used parameters/loop variables left unnamed |

**Fast single-model example:**
```powershell
python -m advent_ai.inference.rename input.luau --out output.luau --checkpoint artifacts/models/context-bag-v2-mv-xl/best.pt
```

**Stricter high-precision mode** (leaves uncertain bindings untouched):
```powershell
python -m advent_ai.inference.rename input.luau --out output.luau --min-confidence 0.5
```

---

## For Developers & Researchers

If you want to run tests, inspect the pipeline, or train models yourself:

- **Run the test suites:**
  ```powershell
  $env:PYTHONPATH = "ai/src;ai/.deps"
  python -m unittest discover -s ai/tests -v
  lune run Renamer/tests/run.luau
  ```
- **Documentation:**
  - [AI Pipeline & Training Guide](ai/README.md)
  - [Architecture](docs/architecture.md) & [Workflow](docs/workflow.md)
  - [Experiment Records](docs/experiments-v1-xl.md) & [Benchmark Notes](docs/benchmark.md)
  - [Project Handoff & Current State](HANDOFF.md)

## License

Advent's source code is licensed under the [MIT License](LICENSE). See [`Parser/README.md`](Parser/README.md) and [`docs/corpus.md`](docs/corpus.md) for provenance notes on the Luau parser and local experimentation corpora.
