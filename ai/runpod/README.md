# RunPod QLoRA experiment: Qwen2.5-Coder on Advent data

Status: **pipeline prepared locally; no GPU training or fine-tuned result yet.**
This is a new experiment beside the selected context-bag ensemble, not a
replacement or a claimed improvement.

## What this changes

The current ensemble chooses one name from a fixed top-20,000 training-name
shortlist. This experiment instead fine-tunes a pretrained code LLM to generate
identifiers token by token from the anonymized Luau source:

```text
system: task + output format
user:   anonymized Luau source (or a chunk of a large file)
assistant: {"v0":"player","v1":"character",...}
```

The model still only proposes placeholder -> name mappings. It does not edit
source. The existing parser-backed `safe_apply` path remains the place where
mappings are accepted, checked and applied.

## Prepared data

Input is the existing, already anonymized v1 cache
(`data/dataset-v1/cache/{train,val,test}.jsonl.gz`); original-named source is
not read by the exporter. `sft_common.py` uses the same Luau lexer kind as the
context-bag windows, so a `.v0` field is not mistaken for the local `v0`.

At `--max-seq-len 8192` the local export produced:

| Split | Files | SFT examples | Supervised bindings | Max tokens/example |
| --- | ---: | ---: | ---: | ---: |
| train | 8,490 | 10,048 | 499,911 | 8,186 |
| val | 400 | 528 | 36,736 | 8,170 |
| test | 378 | 485 | 32,691 | 8,163 |

Train has 32,849,769 tokens in total per epoch. 992 of 8,490 train files are
split into 2-5 examples because one full conversation would exceed 8,192
tokens. Every binding is supervised in exactly one chunk (the chunk containing
its first identifier occurrence). Chunks containing only references to earlier
bindings have no assistant turn and are omitted. 171 train mappings are
excluded for the same reason as the window dataset: 167 never occur as an
identifier and 4 labels exceed 48 characters. Val/test targets are unchanged.
Chunks are disjoint and do not overlap, so a large file's later chunk does not
see earlier chunks as context.

The data is local-only while corpus provenance/licensing remains unresolved.
Upload it to a private Pod and do not publish the dataset or adapter. The
vendored `qwen_tokenizer.json` is from
`Qwen/Qwen2.5-Coder-1.5B-Instruct` (Apache-2.0).

## Run it on RunPod

The bundle (`advent-lora-runpod.zip`, built by `build_bundle.py`) contains these
scripts, the minimal `advent_ai` code needed for the lexer/metrics, the v1
caches, and the Qwen tokenizer. It does not contain base-model weights; the Pod
downloads those from Hugging Face.

1. In RunPod, open **Pods**, choose a **GPU Cloud** Pod (not the welcome page's
   general create flow if it only offers CPU), and select a GPU with at least
   24 GB VRAM, e.g. RTX 4090 / RTX A5000 for the 1.5B model. Use a PyTorch
   template (PyTorch 2.4+) and enough container disk for the model plus checkpoints (30 GB+).
   A larger 40-80 GB GPU gives more headroom and makes the 3B option practical.
   Check the current hourly price; billing starts when the Pod starts.
2. Launch JupyterLab, upload `advent-lora-runpod.zip` into `/workspace`, and
   open a terminal.
3. Run the setup, which verifies CUDA, installs the pinned packages, and exports
   the SFT files inside the Pod:

   ```bash
   cd /workspace
   unzip advent-lora-runpod.zip   # or: python -m zipfile -e advent-lora-runpod.zip .
   cd advent-lora-runpod
   bash setup.sh
   ```

4. Run the short pipeline check first (20 optimizer steps; this is **not** a
   quality measurement):

   ```bash
   bash run_smoke.sh
   ```

5. If that finishes, run the full 1.5B fine-tune and evaluation:

   ```bash
   python train_qlora.py --output-dir out/qwen15-lora
   python predict_qlora.py --adapter out/qwen15-lora \
     --cache data/cache/test.jsonl.gz --output-dir out/eval-test --save-responses
   ```

   The train command uses 4-bit NF4 QLoRA, 8,192-token examples, 2 epochs,
   effective batch size 8 and learning rate 2e-4. The main guardrails are
   assistant-token-only loss, gradient checkpointing, and a clean error if a
   row exceeds the configured context. `train_qlora.py --help` lists the
   overrides (`--epochs`, `--learning-rate`, `--max-steps`, `--lora-r`, etc.).
   Save/checkpoint output is `out/qwen15-lora/adapter_model.safetensors` plus
   `adapter_config.json`; the tokenizer is saved alongside it.

   If the Pod restarts mid-run, resume from the last checkpoint:

   ```bash
   python train_qlora.py --output-dir out/qwen15-lora \
     --resume-from-checkpoint out/qwen15-lora/checkpoint-1500
   ```

6. Read `out/eval-test/summary.json` (`raw.exact_accuracy` and
   `raw_informative.informative_exact_accuracy`) and download the result files.
   To zip them:

   ```bash
   cd /workspace/advent-lora-runpod
   zip -r /workspace/advent-qlora-results.zip out
   ```

   Use JupyterLab's file browser to download the zip (or `runpodctl send` if
   available on the Pod). Then **stop or terminate the Pod** from RunPod so it
   stops billing.

## Interpreting and validating the result

`predict_qlora.py` is greedy decoding with no sampling. The source is split
using only prompt length (no gold answers) whenever a prompt would exceed
`--max-prompt-tokens`; chunk proposals are merged by placeholder. Generated
JSON is parsed, invalid identifiers are ignored, and unresolved placeholders
stay as `vN`. `summary.json` is a **raw name-recovery** score in the same
format as the existing raw metrics. It is not an end-to-end or official
Luaudit score.

Download `predictions.jsonl.gz` into the local repo and run the existing
validated evaluator (Lune must be on `PATH`; it applies the proven
`safe_apply` conflict handling):

```powershell
$env:PYTHONPATH = "ai/src;ai/.deps"
python -m advent_ai.evaluation.benchmark_style `
  --predictions artifacts\runpod\eval-test\predictions.jsonl.gz `
  --cache data\dataset-v1\cache\test.jsonl.gz `
  --out artifacts\runpod\eval-test\e2e.json
```

Compare against the locked test-split baseline in `docs/experiments-v1-xl.md`:
**42.59% raw top-1 exact and 42.28% validated exact** for the four-model XL
ensemble. Do not call it a breakthrough until a fine-tuned run beats that
baseline on the same 378 files and (separately) on the informative slice.
Earlier local base-model probes were 1/34 and 0/28 exact, so the base model
alone is not evidence for this idea either.

## Practical notes and likely failure modes

- **Time is not verified.** 32.85M train tokens x 2 epochs = 65.7M tokens.
  The "1-2 hours for a few dollars" estimate may be optimistic on a 24 GB
  consumer GPU. Use the wall time printed by the 20-step smoke run to estimate
  the full run before paying for it. An A100/H100-class Pod is the safer bet
  for a short wall time; a 4090 is cheaper per hour but slower.
- **VRAM.** 1.5B + 8k QLoRA is the intended 24 GB configuration. If it OOMs,
  re-export with a lower limit and train with the same limit, e.g.
  `python export_sft.py --max-seq-len 6144` and
  `python train_qlora.py --max-seq-len 6144`. For prediction use
  `--max-prompt-tokens 5600`. More chunks and less context are the tradeoff.
- **3B is an option, not the default.** Use
  `python train_qlora.py --model Qwen/Qwen2.5-Coder-3B-Instruct --output-dir out/qwen3b-lora`
  and pass the same base model to `predict_qlora.py --base-model ...`. Choose a
  40-80 GB GPU, or lower the sequence limit. A 3B base is ~6 GB in bf16 before
  activations and optimizer state.
- **Format failures.** The evaluation records `parse_failures`,
  `invalid_proposals` and `responses.jsonl.gz` (with `--save-responses`). A
  high parse-failure or invalid-identifier count means the fine-tune has not
  learned the JSON task reliably, regardless of exact-match score.
- **Context limit.** Training used 8,186-token examples at most; the model's
  native positional limit is 32,768. Inference chunks at 7,600 prompt tokens
  and reserves 2,560 new tokens. An answer can be 2,348 tokens on a train
  chunk (test max 1,815), so a smaller generation budget can truncate a valid
  answer.
- **Licensing.** Qwen2.5-Coder weights are Apache-2.0 (check the model card for
  the exact model you choose). The Advent corpus is still unverified; this
  experiment is local/private and not a release-cleared dataset or model.

## Files and local reproduction

| File | Purpose |
| --- | --- |
| `sft_common.py` | Prompt, ChatML rendering, binding selection, chunk planner |
| `export_sft.py` | Cache -> `data/sft/{train,val,test}.jsonl.gz` |
| `train_qlora.py` | 4-bit QLoRA SFT with assistant-only loss |
| `predict_qlora.py` | Greedy test inference, raw metrics, predictions |
| `build_bundle.py` | Assemble the self-contained Pod upload zip |
| `requirements.txt` / `setup.sh` | Pinned packages and Pod setup |
| `run_smoke.sh` | 20-step train + tiny prompt generation check |
| `qwen_tokenizer.json` | Slow-tokenizer file needed by the exporter |

Local export command (the Pod bundle defaults to these paths):

```powershell
$env:PYTHONPATH = "ai/src;ai/runpod;.tmp_tok/v021"
python ai\runpod\export_sft.py `
  --cache-dir data\dataset-v1\cache --out-dir data\sft\v1-qlora `
  --tokenizer ai\runpod\qwen_tokenizer.json --max-seq-len 8192
```

Local bundle:

```powershell
python ai\runpod\build_bundle.py
```

Unit tests (standard library only):

```powershell
$env:PYTHONPATH = "ai/src;ai/.deps"
python -m unittest ai.tests.test_runpod_sft -v
```
