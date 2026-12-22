# Reanalyse a saved benchmark

Run inside the data boundary with the paper environment. Use the original input,
reviewed bundle and predictions from the same run. Use public model aliases only.
Saved-run analysis requires no inference or transfer. Review all aggregates
for small cells and local permissions before sharing. Output files must be new.

## Start here for each Dutch site

Use a separate checkout with the paper environment and the matching
deid-schema revision (see [paper dependencies](paper_reproducibility.md)).
The root argument is the old deployment containing input.jsonl,
evaluation_bundle/ and out/runs/. No data needs to be placed in this checkout.

```bash
python -m deid_battery.study_site --site primary-care --root /approved/battery
python -m deid_battery.study_site --site primary-care --root /approved/battery \
  --output out/primary-first
```

Use `--site hospital` or `--site synthetic` for the other 300-note sets. The
first command checks only for files. Presence does not imply usable or
permitted weights. The second runs offline from saved data. No model is
loaded. Every completed run ends with summary.json listing available analyses,
absent systems and whether the original estimates were verified. A partial
folder without summary.json indicates failure. Resolve discrepancies locally.
Confirm the expected cohort and reproduce the original table before using
new estimates. With only a quantity payload, retrieve the original files first.
Never infer complete predictions from truncated detail exports.

- estimates.json covers every available final machine run. Add --family-size 9
  only for the exploratory Dutch contrast described below.
- stages.json requires raw detections. replacements.json requires both Dutch
  final systems. Missing final outputs can be reconstructed from raw detections
  in temporary private storage. matched.json compares a new matched-size run.
- For curves, capture scores separately in a protected path per site. Use
  subfolders synthetic, uza and optionally matched, then add
  `--scores-root /approved/scores --curve` with a **new** --output directory.
  The original raw or final spans must agree if present. No external service,
  VM management or weight transfer is part of these commands.

For stability, the existing aggregated stability_degradation.csv already has
mean_original and mean_transformed for the same eligible pairs. Use
delta_recall_pp = 100 × (mean_transformed − mean_original) and the signed
interval columns, with at least five pairs and five contributing notes. This
is category-correct target detection, independent of character coverage.

```bash
python -m deid_battery.study --input input.jsonl --bundle evaluation_bundle \
  --documents 300 --source synthetic@meta=out/runs/synthetic/by_doc.meta.jsonl \
  --source uza@meta=out/runs/uza/by_doc.meta.jsonl --output out/coverage.json
```

Use 300 for Dutch synthetic or hospital, 100 plus
`--expected-non-pii APPROVED_TOTAL` for primary care. Include every negative document
and an explicit empty prediction list for each true negative. Add
`--annotation-only` for external English benchmarks without core segments,
using their gold directory and by_doc.jsonl files. Repeat --source for comparators.

Half-open Unicode ranges are joined across predictions regardless of label.
Entity rows give complete, partial and zero coverage, separately for whole
annotations and core segments. Empty cores are excluded and counted. Each gold
item counts once even if nested, as in both original recall measures. “all” counts
each affected note once, including across labels. The primary fraction uses
every input document. Also shown is the fraction among eligible notes. Use
character counts and misses by exact label OR broad category to compare the
mix across datasets. Do not sum both levels. Coverage alone cannot establish
correct classification, valid replacement or re-identification probability.

Precision uses unique redacted positions inside any full gold annotation over
all unique redacted positions. The historical non-PII rate counts overflow
per prediction. Overlapping predictions can count the same character twice.
The additional unique rate removes such duplicates. Both divide by characters
outside the union of annotations. Undefined ratios are null.

## Statistical comparisons

Pointwise 95% percentile intervals use 10,000 document draws (seed 20260821),
ratios of sums, sorted identifiers and shared multiplicities. Undefined draws
are omitted and counted via valid_draws. Supply
`--reference out/analysis/raw/bootstrap/estimates.csv` to require reproduction
of original recall and redaction estimates for all specified aliases and, with
identical replicate count and seed, their intervals. Investigate discrepancies
before interpretation.

Add `--pair synthetic@meta uza@meta --family-size 9` for a sensitivity analysis
reserving three outcomes (recall, annotation precision, historical redaction)
on three Dutch sets. Contrasts are first minus second in fractions. Specify
the family across sites before interpreting any claim. The unique rate is
descriptive only. Without a family only pointwise limits are computed. Use
`--replicates 2000000` for more stable tail estimates with two sources.
Bonferroni uses tails 0.025/m, requires at least ten expected tail draws and
withholds adjusted limits if any paired draw is undefined. These exploratory
intervals do not address reuse of test data.

## Detector-only and metadata ablation

For metadata-independent Dutch detectors, replace --source arguments with
`--stages synthetic=out/runs/synthetic --stages uza=out/runs/uza`. Each raw.jsonl
is scored unchanged (@raw), then passed through the paper rules separately
without (@nometa) and with (@meta) supplied input metadata. Any present
by_doc.nometa.jsonl or by_doc.meta.jsonl must agree in boundaries and labels.
To compare stages add e.g. `--pair synthetic@nometa synthetic@raw --pair synthetic@meta synthetic@nometa`.
Check the original final outputs using --reference separately. The historical
reference lacks raw rows. Never reconstruct raw predictions by stripping
metadata from a final file.

## Date and age comparison

```bash
python -m deid_battery.study_replacements --input input.jsonl --bundle evaluation_bundle \
  --documents 300 --synthetic out/runs/synthetic/by_doc.meta.jsonl \
  --uza out/runs/uza/by_doc.meta.jsonl --output out/replacements.json
```

Use the same cohort size as above. Both complete metadata-enabled prediction
sets and the original source values must be local. Reapplies the vendored
substitution layer (2025-01-15, +371 days, birthdate to age). This estimates
validity under that protocol, independent of any replacements saved elsewhere.
The same gold targets are counted at every step, from union coverage to a
single covering prediction, correct label and valid transformation.

## Private token scores and detector predictions

Only when needed and licensed locally, use a full paper-format Dutch .pt
checkpoint (O/B/I and the canonical 14 labels), and the unpacked RobBERT-2023
config and fast tokenizer from revision 1164b2df6d3ceb1735900c839da8de9bad1a99f9.
Verify the model against the study lock or the new matched-size run. Example:

```bash
HF_HUB_OFFLINE=1 python -m deid_battery.study_scores --input input.jsonl \
  --checkpoint models/synthetic/best.pt --encoder models/robbert-config \
  --device cpu --output out/scores-synthetic
```

This offline command saves averaged BIO logits, winning type indices and offsets,
plus raw.jsonl for --stages. Defaults are 512 tokens with 64 overlap. Use
--max-length, --overlap and --batch-size for verified site-specific settings.
Check zero-shift predictions against archived results before comparing. The
whole directory is sensitive, including run.json and timing data. Use a fresh
directory for each run. Never move clinical weights or scores between sites.

## Recall versus non-PII redaction

```bash
python -m deid_battery.study_curve --input input.jsonl --bundle evaluation_bundle \
  --documents 300 --synthetic out/scores-synthetic --uza out/scores-uza \
  --reference out/analysis/raw/bootstrap/estimates.csv --output out/curve.json
```

One or both score folders are accepted. Use only a verified score capture with
run.json. Each shift adds a constant to the outside (O) logit after window
averaging, before the original argmax and BIO decoding. Positive shifts favor
less detection. Zero must reproduce raw spans. Metadata is on unless
--no-metadata is specified. Rules are reapplied independently at every point.
Plot each point's non_pii_redaction_rate against core_pii_recall. Intervals
are pointwise. Compare only the shared range. Rules can make the curves
nonmonotone. The paired contrast is at zero shift by default.

For an exploratory comparison of both complete curves, add
`--compare-grid --replicates 20000`. The output gives paired differences for
every combination of measured shifts (synthetic minus UZA). With the default
grid this is 81 pairs times three outcomes. The maximum standardized intervals
and exploratory BH adjustment cover this full family within one site.
The marginal intervals for individual points remain pointwise. Inspect both
the recall and redaction differences. A small observed redaction difference or
an interval containing zero does not establish equivalence. Do not select a
deployment threshold from the test grid. Use the ordinary curves if a
contrast has zero bootstrap variance and cannot be standardized.

For a fixed setting, first predefine the grid (--shifts), target redaction
fraction and tolerance. Only on a **separate validation set** add
`--freeze out/validation-lock.json --target FRACTION --tolerance FRACTION`.
The nearest measured rate within tolerance wins (ties prefer the smallest
absolute shift, then the lower shift). Run on the test inputs and scores with
`--apply out/validation-lock.json` instead, without --reference. The lock
contains private hashes and must stay local. Model, tokenizer and window
settings must match. Reused identifiers or exact texts are rejected. Verify
training independence separately. Report achieved test rates even if they
differ. Without independent validation keep the curves descriptive.

## Synthetic memory measurements

Add --profile to study_scores in a fresh Linux or macOS process, using a
separate output for each model, device and batch size. Record hardware model
and concurrent workloads separately. profile.json reports the process peak
resident set including setup and capture, wall time for capture and file sizes.
CUDA peaks are PyTorch allocations and reservations only. Other accelerators
have no reported device peak. Do not sum these figures or equate them with
machine capacity or the paper's warm end-to-end inference measurements.

Render the descriptive curve from the aggregate report alone:

```bash
python -m deid_battery.study_plot out/site/curve.json --site synthetic --output out/curve.png
```

The hollow outline marks the original point. Use the JSON for pointwise
intervals. Each segment connects successive measured settings in sweep order.

## Prepare a source-only VM archive

From a clean source revision run
`python scripts/package_study.py --schema ../deid-schema --output out/study.zip`.
It reads the committed battery source and the pinned schema commit. Inspect
the contents before authorized transfer. The ZIP does not contain Python
environments, inputs, prompts, model assets, run outputs or weights.

Extract in a new directory and work inside study/ with an approved local
Python 3.10+ environment. The schema is included on the import path.
Use the existing paper packages (NumPy and PyYAML for the saved-run commands,
Matplotlib for plots, pytest for tests, Torch and Transformers for optional
score capture). Check VERSIONS.txt, run `python -m pytest -q tests`, then
inventory the old deployment as above. Keep the two environments separate.

## Exploratory multiplicity comparison

With the original Dutch --source arguments and --pair synthetic@meta uza@meta
add --joint-sites 3 --family-size 9 --replicates 100000. Repeat on each site
with the same planned contrasts. This adds an approximate simultaneous 95%
band across the three sites. Within each site, take the maximum absolute
centered bootstrap difference standardized by each contrast's bootstrap SD,
across every requested pair and the three primary rates. Use the 1 − 0.05/3
quantile for a site, reserving error across sites by a union bound. This uses
a fixed SD per contrast. Keep the original Bonferroni percentile limits for
sensitivity. These methods need not give nested intervals.

The two-sided centered bootstrap p-values also receive Benjamini–Hochberg
adjustment within this site's requested contrasts only. This exploratory
diagnostic assumes independence or suitable positive dependence for formal
FDR control. It does not provide simultaneous coverage or control over
untested sites. Choose the family based on the scientific claims before
interpretation. Do not select the method by the smallest interval.

## Descriptive comparison of the two clinical sites

Run `python -m deid_battery.study_mix --hospital H --primary-care P --output out/mix.json`
on approved aggregates. Each directory needs recall_by_gold_label.csv with
total_core_pii_chars and analysis/raw/bootstrap/estimates.csv. For each label,
weight the change in miss rate by its mean share of core characters across sites,
and the change in share by its mean miss rate. Their sum is that label's
contribution to hospital minus primary-care recall in percentage points.
Negative values offset losses. This symmetric decomposition is descriptive.
It cannot distinguish causal mechanisms or replace document-level inference.

## Archived count exports without source notes

Use only a complete approved text-free export. Run
`python -m deid_battery.study_counts --raw out/analysis/raw --documents 100 --output out/counts.json`
with the appropriate cohort size. Keep the payload private. This requires
quantity_payload.json, summary.csv and bootstrap/estimates.csv. Verify all
expected public system aliases. Nested gold items contribute once to unique
covered positions using the outermost item. Crossing ranges are rejected.
Union the predictions extending outside gold and subtract the gold union to
obtain unique false positives. Check the original per-prediction overflow,
gold union length and original recall intervals against the archive.
This does not need document lengths. Never use these counts to bootstrap
the non-PII redaction rate in the absence of correct individual lengths.

The sensitivity block compares synthetic minus hospital on recall and precision,
reserving error across three sites for these two outcomes. BH uses only the two
within-site comparisons. Bonferroni reserves nine outcomes including redaction.
These are exploratory scenarios with different families. Separate entity and
affected-note analyses use pointwise intervals.

If both post-processed conditions were archived, add `--metadata-effect`.
This compares metadata on minus off for each Dutch system, with paired
pointwise intervals for core recall and character precision. Both conditions
include the shared rules. Use the approved paired_differences.csv for the
redaction difference with the corrected denominator. Only a separate raw
detector run or its saved predictions can isolate the effect of the rules.

## Private hospital terminal

From the unpacked study folder with the approved Python environment use
`python -m deid_battery.study_terminal check --root /approved/deid-battery`.
The default site is hospital. Use `--site synthetic` only for local synthetic
tests. The check inspects availability, version hashes and the Python environment.
It does not read note contents. Both out/runs/MODEL and out/MODEL are supported.
Ambiguous duplicates stop the run. The two Dutch models must reproduce the
site-specific published counts. Count-only analysis verifies core counts only.

Replace check with saved for the original predictions or counts for a validated
text-free export. With approved local RobBERT assets, curve adds CPU capture
for the original detectors and full also evaluates the 4,470-note model.
Use --matched PATH and --encoder DIR for optional explicit local paths. There
is no training, network endpoint, automatic transfer or VM lifecycle action.
On primary-care this launcher only supports check, saved and counts.

Each run has a new private directory under ~/meddeid-revision-results.
Only the top-level done.json indicates completion. Keep private/ and all inputs
on the VM. review/ still needs local review of small cells and authorization
before any export. Never send tracebacks, raw logs or individual examples.
