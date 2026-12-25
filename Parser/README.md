# Parser

These files are the Luau parser and syntax definitions used as the basis for source
analysis. Leave parser behavior unchanged unless a parser fix is the task.

| File | Role |
| --- | --- |
| `init.module.lua` | Friendly entry point: wraps the raw parser result and errors. |
| `Raw.module.lua` | Lexer, parser, and AST/CST construction. |
| `Syntax.module.lua` | Type definitions for AST, CST, source locations, and results. |
| `Confusables.module.lua` | Unicode confusable table used by diagnostics. |

Integration notes:

- It runs locally under [Lune](https://lune.run) 0.10.5, which provides the `vector`,
  `buffer`, and `bit32` APIs the parser uses.
- The three module imports were changed from Roblox's `@self/...` form to relative
  Lune paths:
  - `init.module.lua`: `./Raw.module`
  - `Raw.module.lua`: `./Confusables.module` and `./Syntax.module`

  If Roblox/Rojo becomes a target, those imports need an adapter or revert. No Rojo
  project is configured.
- Python never embeds Luau. It asks [Renamer/tools/describe.luau](../Renamer/tools/describe.luau)
  for JSON through [luau_bridge.py](../ai/src/advent_ai/luau_bridge.py).
- The parser is not the Cloudflare runtime. An edge strategy is still undecided.
- Treat its output as the authority for source positions and syntax. Product logic
  belongs in [Renamer](../Renamer/).
- No provenance or license file accompanied the parser when the scaffold was created.
  Confirm both before redistributing it.

Smoke test through the product layers:

```powershell
lune run Renamer/tests/run.luau
```
