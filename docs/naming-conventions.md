# Naming conventions

## Decision

Use **one name model plus a naming-style renderer**, not one model per convention.
Casing does not change which variable is being named. Separate models would
duplicate training, evaluation, and deployment costs and let the semantic
suggestions drift between conventions.

The model should work in **words or a canonical spelling** for a binding. The
selected style then renders those words deterministically. Changing the dropdown
should be a cheap formatting choice, not a model retrain.

## Supported styles

Implemented in [naming.py](../ai/src/advent_ai/naming.py). Values are both API
and UI labels:

| Value | Example | Notes |
| --- | --- | --- |
| `auto` | model's spelling unchanged | Default for matching the source/benchmark style |
| `camelCase` | `playerHealth` | Requested |
| `PascalCase` | `PlayerHealth` | Requested |
| `snake_case` | `player_health` | Included because it is the same renderer |
| `SCREAMING_SNAKE_CASE` | `PLAYER_HEALTH` | Included because it is the same renderer |

The formatter accepts a word sequence directly:

```python
from advent_ai.naming import render_identifier

render_identifier(["player", "health"], "camelCase")   # playerHealth
render_identifier(["player", "health"], "PascalCase")  # PlayerHealth
```

It can also re-case an identifier the model already produced in another style:

```python
from advent_ai.naming import restyle_identifier

restyle_identifier("get_http_response", "PascalCase")  # GetHttpResponse
restyle_identifier("HTTPServer", "camelCase")          # httpServer
```

## Rules and guardrails

- Splits on underscores/spaces/hyphens, lower/digit-to-upper camel boundaries,
  and acronym-to-word boundaries (`HTTPServer` → `HTTP`, `Server`).
- Normalizes words to lowercase before applying style capitalization. Acronyms
  are not preserved as uppercase; that can become an option if wanted.
- Style rendering is purely formatting. It can produce an invalid result:
  words `["end"]` in camelCase give the reserved word `end`; words starting with
  a digit are not valid identifiers. Call `is_valid_luau_identifier` or let
  `Rename.plan` reject it. The model decoder should try its next candidate.
- Selection applies to the local-variable suggestions only. It does not rename
  fields, globals, or protected implicit `self`/exported bindings.

## Model integration

- **No separate model per style.** The default `auto` path is the one scored
  against Luaudit, where original spelling and accepted alternatives matter.
- A future style-conditioned token is optional if forced styles turn out to
  pick different words or need better casing prediction. Start with the cheap
  formatter and measure; add it only if forced-style outputs are poor.
- Keep the selected style in the request/report metadata so two runs with the
  same raw prediction and different styles can be compared.
- Luaudit's overall score is defined against original names. A forced convention
  is a product option and should not be used to claim a better official score
  unless that convention's output is what was submitted.

