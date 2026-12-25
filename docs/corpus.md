# Corpus notes

## terrificluau / opensource

This is the first local bootstrap corpus. It was supplied locally from `terrificluau/opensource`.

Registry entry: [ai/configs/corpora.toml](../ai/configs/corpora.toml)

| Field | Value |
| --- | --- |
| Upstream | [matpatz/terrificluau](https://github.com/matpatz/terrificluau) |
| Revision checked | `cca15fc120dfcb88093393d6d1c333536fa137db` |
| Folder | `opensource/` — 588 plain `.lua` files, 1,687,991 bytes |
| Project license | GPL-3.0-only |
| Corpus license | **Unverified** |
| Proposed use for now | Local evaluation and experimentation only |

### What the audit found

A read-only audit was run on the supplied folder. Full per-file data is written to an
ignored local report, not committed.

- 588 files, 1,687,991 bytes; no exact duplicate files.
- 542 files use CRLF line endings; 98 contain non-ASCII bytes; all decode as UTF-8.
- 49 files are a single line, and 39 have a longest line over 1,000 bytes.
- The scripts are Roblox-heavy: 339 mention `game:GetService`, 196 mention
  `Instance.new`, 224 mention `loadstring`, and 52 mention `getgenv`.
- A syntax-only `luau.compile` pass under Lune 0.10.5 accepted 559 files and rejected
  29. This says they compile in that Luau runtime; it does not mean the Roblox APIs
  they call exist. The rejected files should stay out of the first usable set until
  the parser adapter classifies why they failed.
- The existing parser accepted the same 559 files and the validated rename pass
  succeeded on all of them: 12,582 local bindings and 47,593 local occurrences. The
  29 rejected files are excluded; nothing from the corpus is executed.

Reproduce the metadata audit from the repository root:

```powershell
$env:PYTHONPATH = "ai/src"
python -m advent_ai.corpus.audit <path-to-terrificluau>/opensource `
  --extensions .lua --out artifacts/corpus/terrificluau-opensource
```

### Licensing and safety

The upstream README says its code is GPL-3.0-only. More importantly, its
`CONTRIBUTING.md` says the `opensource/` label is "a dataset category ... not a
statement about their license" and that individual sample origins are not documented.
Do not copy these scripts into the repository, redistribute them, or call the dataset
legally cleared training data yet. Use them locally to check the pipeline; replace
them with well-licensed sources or establish provenance before releasing data or a
model derived from them.

The files are untrusted source text. Never execute them, and never run tooling that
resolves or invokes their globals. Parse-only inspection is the rule.

## Collected sample pool (audited 2026-12-23)

The two collector `accepted.jsonl` pools were also audited parse-only. Together:
10,711 rows, 10,411 parser-accepted (97.20%), 300 parse failures, 133,211,309
bytes, 717,685 local bindings (715,403 renamable), 3,158,063 occurrences. No
candidate was missing and no declared SHA-256 mismatched; actual hashes are
unique across both pools. This is a parsing/data-integrity result, not license
clearance. The accepted rows have URLs and collector fields but no individual
license records, so they remain local-experimentation-only.

Curated grouped v0 splits and the full audit/provenance notes are in
[pool-audit.md](pool-audit.md). Reports: `artifacts/corpus/sample-pool*/` (ignored).
