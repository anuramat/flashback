# To do

## Second-stage outputs

An aesthetic score, composition, colour, noise and subject sharpness,
following Facet's set. Each is a new output name with its own producer.
Adding one MUST NOT require changing existing rows or the best-shot
rule.

## UI

A separate consumer of the CLI. Planned: a darktable Lua panel that
shells out to `flashback`, shows results in darktable's own grid, and
leaves rating to darktable.

## Open points

- The embedding checkpoint: so400m is the quality choice; a smaller
  one may be needed if scanning on CPU is too slow.
- Untested guesses, to be tuned on real data:
  - the burst defaults, `--max-gap` 2 and `--min-similarity` 0.85;
  - the exposure-outlier thresholds of the best-shot rule, 0.02 and
    0.15;
  - the similarity a face needs to take a name, 0.45, and the distance
    at which unnamed faces are grouped, 0.55.

## Gaps

- Only JPEG and Nikon NEF are accepted. Other RAW formats may work if
  the preview extractor handles them, but their files are skipped.
- `people` and `clusters` take about 0.19 s for one photo, barely inside
  the 200 ms a query SHOULD answer in; `info` and `bursts` take 0.07 s.
- No test runs a query while a scan is running.
