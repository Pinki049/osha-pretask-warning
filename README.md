# Pre-task warning from past construction accident reports

Case 5 of the Rodic AI/ML case study. The project turns free-text OSHA accident narratives into structured fields,
compares a language model with simple baselines, and uses the reports to warn a site team before risky work starts.

## Quick start (3 commands)

```
git clone <REPO-URL> && cd osha-pretask-warning
pip install -r requirements.txt
python src/demo_server.py
```

Then open http://127.0.0.1:8000. Type one sentence of planned work, for example
"Shuttering for a bridge pier at 8 m height with a crane working nearby".

The first run downloads a small embedding model (about 90 MB) and builds a search index (about a minute). After that it runs
on this machine with no outside service. The repository already contains the cleaned data
(`data/processed/all_clean.csv`) and the language-model extractions (`results/llm_extractions.csv`), so no GPU is needed to run the demo.
Tested with Python 3.14 on Windows.

## What the demo does

- Finds the 3 most similar past accidents (keyword search and meaning-based search combined) and quotes them with their record IDs.
- Lists controls that were missing in those accidents. These come from the language model's extraction, are marked as inferred,
  and each is shown with the sentence in the report that supports it when one exists.
- Checks that every quote and citation really appears in the retrieved record (grounding check).
- Refuses when nothing similar exists, and labels loosely related matches as "weak match".
- **English input only.** The demo uses an English-only embedding model, so text in Hindi or Marathi script gets a clear message instead of a search, and Roman-script Hindi is not understood reliably. Hindi and Marathi search was tested as a separate experiment for Task 5 (see below) and is not part of the demo.
- Builds a two-minute toolbox talk from the result: the three accidents to read aloud, the controls to check, and three questions for the crew. The questions and control descriptions are general guidance and are labelled that way (`src/toolbox_talk.py`).

![A result for a ladder task](docs/demo_result.png)
![A refused off-topic query](docs/demo_refusal.png)

## Data and assumptions

- Source: Kaggle "OSHA Accident and Injury Data" (ruqaiyaship/osha-accident-and-injury-data-1517), file `OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv`, 4,847 rows, July 2015 to August 2017.
- Cleaning: dropped 1 record that was too short, 2 duplicate IDs and 19 duplicate abstracts, leaving 4,825.
- The file contains all industries. 1,076 records have construction fields filled and are the corpus used throughout.
- **Test set:** the panel's 150 test IDs were not provided with the assignment. I drew a random sample of 150 from the 1,076 construction records (seed 42).
  The sample can be replaced with an official list using `python src/01_prepare_data.py --ids-file <file>`.
- The dataset's coded fields for the 150 test records were kept in a separate file and not opened until the system was built.
- "Nonfatal" records are treated as serious injuries (mostly hospitalisations).

## Method

1. **Scheme and labels.** Four fields: cause (10 values), activity (14), equipment (9), missing control (11). I labelled all 150 test records by hand
   using `docs/labelling_guide.md`. Labels are in `data/processed/MY_labels_150.xlsx`.
2. **Baselines.** Keyword rules (`src/baseline_rules.py`, not tuned on my labels) and TF-IDF with logistic regression (5-fold cross-validation on the 150 labels).
3. **Language model.** Qwen2.5-7B-Instruct (open weight), 4-bit, run on a free Colab T4 with greedy decoding (`notebooks/llm_extraction_colab.ipynb`).
   Prompt is fixed ("v1") and contains two invented examples, none from the dataset. Runtime: about 30 to 35 minutes for 1,076 records.
4. **Retrieval.** BM25 written from scratch, TF-IDF, and `all-MiniLM-L6-v2` embeddings, combined by reciprocal rank fusion.

## Results

### Extraction on my 150 hand-labelled records (accuracy with 95% bootstrap interval, macro-F1, Cohen's kappa vs my labels)

| Field | Keyword rules | TF-IDF + logistic regression | LLM (Qwen2.5-7B) |
|---|---|---|---|
| cause | 0.807 [0.740-0.867], F1 0.664, k 0.727 | 0.740 [0.667-0.807], F1 0.427, k 0.593 | 0.747 [0.673-0.813], F1 0.627, k 0.666 |
| activity | 0.600 [0.527-0.680], F1 0.603, k 0.561 | 0.333 [0.267-0.413], F1 0.265, k 0.260 | 0.653 [0.580-0.733], F1 0.638, k 0.611 |
| equipment | 0.633 [0.560-0.713], F1 0.599, k 0.564 | 0.713 [0.640-0.780], F1 0.579, k 0.645 | 0.720 [0.647-0.793], F1 0.631, k 0.671 |
| missing control | 0.433 [0.353-0.513], F1 0.537, k 0.343 | 0.513 [0.433-0.593], F1 0.325, k 0.327 | 0.573 [0.493-0.653], F1 0.602, k 0.431 |

The language model did not clearly beat the simple methods. Intervals overlap for most comparisons. On cause, keyword rules scored higher.
The clearest gain is activity against TF-IDF. LLM output was valid JSON with allowed values for 98.7% (cause), 96.7% (activity), 100% (equipment)
and 96.0% (missing control) of records. Invalid outputs were counted as wrong.

### Consistency with the dataset's own coded field

Cause agreement with the dataset's "Event type" on the 135 test records where that code maps to my scheme: my labels 0.822, LLM 0.704, keyword rules 0.748.
My labels and the dataset code differ on 24 records (`results/human_vs_dataset_code_disagreements.csv`).

On all 1,076 construction records, the LLM's cause agrees with the dataset's Event type on 65.1% of the 994 records where the code maps to my scheme
(`python src/10_corpus_consistency.py`). Agreement is complete for electric shock (69 of 69) and high for inhalation (92%), weaker for falls from elevation (72% of 532)
and caught in or between (63% of 90), and lowest for struck-by (43% of 233) and struck against (20% of 25). The dataset code is itself imperfect (my own labels agree with it 82% on the test set),
but struck-by is clearly the weakest class, so the cause counts in Task 3 should be read with that in mind. Against Nature of Injury, electrocution agrees on 67 of 67 records,
asphyxiation or drowning on 39% (41), fire burn on 46% (13) and heat exhaustion on 11% (9); the last two groups are very small.
Tables: `results/corpus_consistency_*.csv` and `results/corpus_confusion_event_type.csv`.

Where the disagreements go (`results/corpus_confusion_event_type.csv`): the model predicted `fall_same_level` 81 times, while the dataset codes only 12 records as same-level falls.
Of the 532 falls from elevation, 64 (12%) were labelled same-level and 53 (10%) collapse. This is the "slipped / fell" mistake from the error review, now seen across the whole corpus.
Of the 258 struck-by and struck-against records, 53 were labelled caught in or between and 49 collapse. Part of that is a difference in scheme, not an error, because my scheme has a separate collapse
category and the dataset code does not, so a trench wall that buries a worker is "struck-by" or "caught in" there. I did not review these records by hand, so I cannot say how many are true errors.
In Task 3, the same-level fall counts are therefore overstated and the fall-from-height counts understated.

### Error analysis

The LLM used `fall_same_level` 12 times where I had no such label, and `collapse_cave_in` 11 times against my other labels.
I reviewed all 23 by hand and gave each a verdict (`results/error_review.xlsx`).

- **Same-level falls (12):** all 12 were LLM errors. In 11 the report describes a fall from a ladder, a roof edge, a floor opening or another height.
  In the twelfth a wire reel fell from a crane and struck the worker. The model followed surface words ("slipped", "fell") and ignored the situation described.
- **Collapse (11):** 6 were LLM errors (a trackhoe overturning, a lift basket that fell off a forklift, a worker stepping onto a window cutout,
  a vault grate that gave way, a beam that fell onto a crane cab, a wall panel that fell onto workers). 4 were debatable (a table form, a swing stage,
  a mezzanine section or a ladder jack scaffold gave way and the worker fell with it, so the first-event rule in my guide points either way).
  1 was my own labelling mistake: a water-tank roof collapse that I had labelled as a medical event.
- I left my labels unchanged after seeing the model output, because changing them afterwards would favour the model.
  I reviewed my own labels, which tends to favour them, so the small number of "my label wrong" verdicts should be read with that bias in mind.

Full list of disagreements: `results/llm_errors.csv`. The labelling guide has a weak spot: it does not say what to do when a fall from a machine is followed by being run over.

### What the data can and cannot say (Task 3)

Of 1,042 construction records with valid LLM labels, 70.7% were fatal. Pairs clearly above that: road work with struck-by (52 of 58 fatal),
utility, pipe or confined space with electrocution (22 of 24), electrical work with electrocution (20 of 23), road work with caught in or between (18 of 18).
Roofing with falls from height is average (94 reports, 71% fatal).
Tables and heatmap: `results/task3_*.csv`, `results/task3_heatmap.png`.

These reports cannot show how risky an activity is:
(1) there is no exposure data, so counts reflect how much work is done, not how dangerous it is;
(2) only severe events are reported and investigated, and most records here are fatal, so "percent fatal" is a share among reported cases;
(3) reporting and investigation depend on rules and enforcement;
(4) the activity and cause fields come from free text with about 65 to 75% accuracy, and many reports do not state the activity;
(5) the data covers only two years.

### Pre-task warning (Task 4)

20 test queries (`data/queries.csv`, first draft by an AI assistant, edited by me) were run through three search methods.
For every query I judged each retrieved record 0, 1 or 2 without knowing which method returned it.

| Method | Mean relevance (0-2) | Strict precision@3 (rel = 2) | Lenient precision@3 (rel >= 1) | Top result useful |
|---|---|---|---|---|
| Hybrid | 1.40 | 0.40 | 1.00 | 100% |
| Dense (meaning only) | 1.38 | 0.40 | 0.98 | 95% |
| Keywords only (BM25) | 1.22 | 0.28 | 0.93 | 100% |

Hybrid and dense are effectively tied on 20 queries with one judge. Both beat keyword-only on strict precision.
Only about one in three results is both the same work and the same hazard, because exact matches often do not exist in 1,076 reports.

**Refusal rule.** A keyword-based rule failed on 16 new queries (11 of 16 correct). A meaning-based rule chosen on my first 24 queries (threshold 0.303)
got 13 of 16 on the new queries, with all misses being off-topic queries answered. The final threshold is 0.335, chosen after seeing those results, so it has no
clean held-out test. The gap between the lowest valid query (0.355) and the highest off-topic query (0.314) is narrow. Between 0.335 and 0.40 the tool labels the result a weak match.
See `results/gate_check.csv`.

### Agreement check on my labels

No second human annotator was available, so I measured agreement three ways on the same 50 reports: my first pass, my own second pass done more than a day later
without looking at the first, and an AI annotator (Claude) that labelled the reports blind to my labels. The AI helped write the labelling guide, so it is not independent of the scheme,
and it had seen about ten of these reports (but never my labels) during the error review. These checks are weaker than agreement between two independent people.

| Comparison | Cause | Activity | Equipment | Missing control |
|---|---|---|---|---|
| My first pass vs my second pass | 92% (kappa 0.87) | 72% (0.67) | 92% (0.90) | 68% (0.50) |
| My first pass vs AI annotator | 96% (0.94) | 80% (0.77) | 94% (0.93) | 88% (0.76) |
| My second pass vs AI annotator | 96% (0.94) | 74% (0.70) | 94% (0.93) | 70% (0.55) |

Cause and equipment are labelled consistently. Activity and missing control are the weak fields. Missing control mostly takes the value `not_determinable`, which pulls kappa down even when raw agreement is fair,
and my own two passes agree on it less than either agrees with the AI, which suggests the rule "stated or clearly implied" is applied unevenly. The list of differences is in `results/agreement_disagreements.csv`.
Because the cause labels are reproducible (kappa 0.87 to 0.94), the language model's 74.7% on cause mostly reflects model errors and not label noise.

### Running on a normal computer (extra)

Measured with `python src/11_benchmark.py` on a Windows 11 laptop with 8 CPU cores and no GPU used for search (Python 3.14):
the full warning (search, quotes, grounding check) takes a median of 22 ms with keyword search, 36 ms with meaning-based search and 39 ms with the hybrid (95th percentile 45 ms or less).
The process uses about 570 MB of memory with 1,076 reports indexed, and the saved embeddings take 1.7 MB. Loading the data and building the index takes about 20 seconds.
The language model is not used when a warning is requested: it ran once, offline, on a free Colab T4 GPU (about 30 to 35 minutes for 1,076 reports, roughly 2 seconds each, 4-bit so it fits in 16 GB).
Results are in `results/benchmark_*.csv`.

## Design question (Task 5)

See `docs/task5_design.md`.

### Testing the design: Hindi, Marathi and Roman-script Hindi (extra)

I wrote 12 near-miss sentences in English, Hindi, Marathi and Roman-script Hindi (`data/near_miss_test.csv`; the Hindi, Marathi and Roman-script versions were drafted by an AI assistant
and have not been reviewed by a professional translator). For each, I searched 1,088 texts (the 1,076 OSHA reports plus the 12 English sentences) and checked whether the English version of the same sentence came first
(`python src/12_multilingual_test.py`, results in `results/multilingual_*.csv`).

| Search method | Hindi | Marathi | Roman-script Hindi |
|---|---|---|---|
| Keywords (BM25) | 0% | 0% | 58% |
| English-only embeddings | 0% | 0% | 58% |
| Multilingual embeddings | 83% (92% in top 3) | 75% (92% in top 3) | 25% (42% in top 3) |
| Keywords plus multilingual | 83% | 75% | 33% (50% in top 3) |

- A multilingual model is necessary: English-only and keyword search cannot read Devanagari at all.
- Roman-script Hindi is the weak spot. Mixed sentences keep English technical words ("scaffold", "guardrail"), so plain keywords do best there. Combining the two helped a little but did not beat keywords alone.
- Cross-language consistency is modest: a Hindi or Marathi query returned on average only 0.5 to 0.75 of the same three OSHA reports as its English version (overlap 17% and 25%).
- Only 12 scenarios with one translation each, so these numbers are indicative. The real system would need an evaluation set of real near-miss records, as described above.

## Limitations

- One annotator and 150 test records. Confidence intervals are about 7 points wide.
- The prompt was frozen after one run. Changing it after seeing test errors would be tuning on the test set.
- Controls shown as missing are inferred by a language model from short narratives, and some are wrong or missing. The short description under each control is general guidance from my glossary, not text from the reports, and the tool labels it that way.
- The refusal threshold was set on a small number of queries, and only for the English embedding model. A multilingual demo would need its own threshold, measured on Hindi and Marathi queries.
- Records are US construction accidents from 2015 to 2017 and mostly severe cases.

## AI tools used

- Claude (Anthropic) as a coding and writing assistant for the data preparation, baseline, evaluation, retrieval and demo code, and for drafts of the labelling guide,
  test queries and this README. I ran the code, checked the outputs, and made all labels and relevance judgments myself.
- Qwen2.5-7B-Instruct (extraction) and `sentence-transformers/all-MiniLM-L6-v2` (embeddings), both open-weight.

## Repository map

```
src/01_prepare_data.py        clean data, draw the 150-record test set
src/02_make_label_sheets.py   Excel sheets for labelling
src/03_baseline.py            keyword and TF-IDF baselines
src/04_evaluate.py            LLM vs baselines, errors, consistency with coded fields
src/05_task3_analysis.py      activity-cause pairs by severity
src/06_make_judging_sheet.py  src/07_score_retrieval.py   src/08_gate_check.py   retrieval evaluation
src/09_agreement.py           agreement between first pass, second pass and AI annotator
src/10_corpus_consistency.py  LLM cause vs the dataset's coded fields on all construction records
src/11_benchmark.py           speed and memory of the warning tool on a normal computer
src/12_multilingual_test.py   Hindi, Marathi and Roman-script Hindi search test (data/near_miss_test.csv)
src/toolbox_talk.py           two-minute toolbox talk from a warning
src/warning_tool.py           retrieval, grounded warning, refusal
src/demo_server.py            local demo (page in src/demo_page.html)
notebooks/llm_extraction_colab.ipynb   LLM extraction on Colab
docs/labelling_guide.md       label scheme and rules
data/queries.csv              test queries
results/                      tables, errors, figures
```