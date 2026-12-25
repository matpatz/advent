# Benchmark notes

The release reference is the [Luaudit renamer benchmark](https://luaudit.pages.dev/renamers),
checked while writing this scaffold. The site is the source of truth; its corpus,
formula, and leaderboard can change.

## What the public page describes

- The benchmark supplies programs in which every local name has been replaced by
  `v0`, `v1`, and so on.
- **Name accuracy:** match each variable to its original name. The original name or an
  accepted alternative earns full credit; shared words earn partial credit.
- **Exact names:** share of variables that got the original name (or an equally good
  accepted alternative).
- **Renamed:** share of variables that no longer have a `v0`-style name.
- **Overall:** mostly name accuracy, reduced when output no longer compiles, reads
  badly, or keeps `v0`-style names. The page does not publish the exact weights in the
  visible text, so we should not invent a local formula and call it official.
- **Speed:** a separate score derived from average, p95, p99, and slowest time. The
  page says 100 ms or less scores 100 and 60 seconds scores 0. Speed does not count
  toward overall.
- The evaluation programs are private so they cannot leak into training data.

## Release target

The brief says to aim for at least 20% overall before releasing. Treat that as the
first gate, not the finished product.

Before submitting, record:

- commit and model/dataset version
- official benchmark version or date
- overall, name accuracy, exact names, and renamed
- latency distribution and the hardware it was measured on
- any cases that failed to parse or needed manual correction

## Local evaluation

Build an internal harness for fast iteration. It should report valid-parse rate, name
quality on our own held-out split, determinism, latency, and peak memory. Include
trivial baselines (leave `v0` alone; simple convention-based naming) so a model has to
earn its place.

Local numbers are for development. Only the official Luaudit result can support a
"20% overall" claim. Public examples may be used for training when their licenses
allow it; never train on the private evaluation set or on feedback that encodes its
answers.

