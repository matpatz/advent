# Cloudflare app

Reserved for the future browser UI and API. **Nothing here is deployable yet.** There
is deliberately no Worker entry point, dependency file, or Wrangler/Cloudflare config.

Planned, in order:

1. Measure the exported model and decide where inference should run.
2. Add the smallest Worker-backed API and UI that exercises the validated rename path.
3. Add only the storage, rate limiting, or inference services the product actually needs.

Training stays in `ai/`; this app never becomes the source of truth for model weights or
the dataset. See [architecture](../../docs/architecture.md) for the open hosting
decisions.

