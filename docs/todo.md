# To do

## Second-stage outputs

An aesthetic score, composition, colour, noise and subject sharpness,
following Facet's set. Each is a new output name with its own producer.
Adding one MUST NOT require changing existing rows or the best-shot
rule.

## UI

A separate consumer of the CLI. Planned: a darktable Lua panel that
shells out to `flashback`, shows results in darktable's own grid, and
leaves rating to darktable. Faces are labelled in the
[window](window.md).

## Open points

- The embedding checkpoint: so400m is the quality choice; a smaller
  one may be needed if scanning on CPU is too slow.
- Untested guesses, to be tuned on real data:
  - the burst defaults, `--max-gap` 2 and `--min-similarity` 0.85;
  - the exposure-outlier thresholds of the best-shot rule, 0.02 and
    0.15;
  - the similarity a face needs to take a name, 0.45, and the distance
    at which unnamed faces are grouped, 0.55.

- The face labelling window:
  - opening the whole library at once needs faster grouping in
    `flashback`;
  - making the crops during `scan` would show them at once, at the
    cost of a larger store, a derived output and a rescan;
  - the constants: 256 pixels and the factor 1.5 of a crop, 2048
    pixels of a preview, 32 faces per `crops` call.

## Gaps

- Only JPEG and Nikon NEF are accepted. Other RAW formats may work if
  the preview extractor handles them, but their files are skipped.
- `people` and `clusters` take about 0.19 s for one photo, barely inside
  the 200 ms a query SHOULD answer in; `info` and `bursts` take 0.07 s.
- No test runs a query while a scan is running.
