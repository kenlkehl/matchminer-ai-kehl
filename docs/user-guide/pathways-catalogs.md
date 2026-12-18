# DFCI Pathways catalogs (prototype)

DFCI Pathways defines clinical spaces and the treatment options for each. This prototype builds guideline
catalogs from a table of pathway **navigations** rather than from the pathway definitions themselves: each row
records one navigation of a pathway, ending where a regimen was chosen. The catalogs have the same format as the
[NCCN](guideline-extraction.md) and [NCI PDQ](pdq-catalogs.md) catalogs, so catalog discovery,
`load_guideline_catalog`, TrialSpace retrieval and the dashboard read them the same way.

The catalogs hold institution-internal pathway content. Keep them on site: never publish them, including to a
public Hugging Face Space or dataset.

## What a space is

- **One space per unique navigation** (the column `PATIENTPRESENTATIONALTERNATIVE`): the pathway name, then the
  answer chosen at each decision node. A navigation can list alternative node sequences joined by `OR`; the space
  covers them all.
- **Treatment options** are the regimens (`REGIMENNM`) chosen for that navigation. On-pathway regimens come first,
  then regimens chosen only off pathway (category `Chosen off pathway`, not a pathway recommendation). Each group
  is ordered by how often it was chosen; the counts are not stored.
- **No recommended workup**: the navigations name none, so `diagnostic_workup` is empty and `sources.json` says
  `workup_available: false`. Workup reviews and concordance reporting do not apply to these catalogs.
- **One catalog per pathway** (`DISPLAYPATHWAYNM`), with `source_kind: dfci_pathways`. The placeholder pathway for
  non-pathway diagnoses is left out.

## Reading the source table

The navigation tables also contain patient and clinician identifiers and dates. The builder reads only the four
pathway columns (`DISPLAYPATHWAYNM`, `PATIENTPRESENTATIONALTERNATIVE`, `REGIMENNM`, `OFFPATHWAY`) and writes only
pathway content: navigations, regimen names and the structured spaces.

## Structuring each navigation

Two structured requests per navigation, both checkpointed:

1. **The space** (`pathways.space.system.txt`, `pathways.space.txt`, with the guideline field-placement rules):
   the nine population fields, a display name, uncertainties, and the navigation's performance-status,
   eligibility, suitability and preference nodes (`navigation_conditions`). Those nodes are not population
   fields under the field rules; they appear in the name and in each treatment option's conditions. Rules specific
   to navigations: one navigation is never split; line-of-therapy nodes count lines of systemic therapy within the
   pathway's disease setting; menopausal status goes with sex.
2. **Cohort-style key criteria**: the guideline pipeline's own step, from the name, the fields and the navigation's
   nodes as source lines. These criteria are what TrialSpace and the decision model read.

## Building

```bash
python -m matchminer_ai.trials.pathways_catalog \
  --source AllNavigations.xlsx \
  --output /path/to/dfci_pathways/catalogs \
  --version "navigations 2019-07-29 to 2023-09-30" \
  --model sonnet --workers 40
```

- `--model` is a model the site config's `databricks.endpoints` names (`haiku`, `sonnet`, `opus`) or a gateway
  endpoint name; requests go through the Databricks gateway at medium effort.
- `--limit N` builds a seeded sample of navigations first (a pilot).
- A rerun resumes from `<output>/checkpoints`. A run whose model, prompts, builder version or `--version` differ
  refuses the folder; choose a new one.
- Failed requests stop the export; rerun to retry them, or pass `--allow-failures` to publish without those
  navigations (they are listed in the overall `status.json`).

The output folder holds one catalog folder per pathway (`paradigms.jsonl`, `sources.json`, `status.json`,
`validation.json`, `report.md`, `trial_spaces.csv`), plus `navigations.jsonl` (the navigations and their regimens
as read) and `run_config.json`. `validation.json` records structural checks only: the records load as a catalog,
the criteria validate and render to `key_criteria`, and no space has workup items. Clinical correctness is not
established; human review is required.

## Using the catalogs

Point a guideline corpus at the output folder in the site config (see the dashboard's site-config reference for
`dashboard.guideline_corpora`), or pass the folders to `load_guideline_catalog`.
