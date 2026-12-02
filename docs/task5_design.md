# Task 5: near-miss records in English, Hindi and Marathi, only a few hundred of them

## The situation
Our own sites record near-misses in a mix of English, Hindi and Marathi. There are only a few hundred records, so training a model on them is not realistic.
The plan is to reuse the existing system and change as little as possible, and to measure each change instead of assuming it works.

## What I would change

1. **Search by meaning across languages.** Replace the English-only embedding model with a multilingual one (for example multilingual-e5 or BGE-M3),
   so a Marathi sentence and an English sentence about the same hazard land close together. Keep the original text, show it with the quote, and do not rely on translating everything first.
   Keep the keyword part of the hybrid search for equipment names and numbers, but normalise text (Unicode form, spelling variants, Roman-script Hindi) before indexing.
2. **Keep the labels in English.** The cause, activity, equipment and missing-control values stay as language-independent codes. The prompt stays in English and the record can be in any language.
   I would test two or three open-weight models that handle Hindi and Marathi and pick by results, because Marathi support is usually weaker than Hindi.
3. **Add a site glossary.** Workers mix English technical words with local ones (for example scaffolding, shuttering, lifeline, belt). A short glossary in the prompt and in the search normaliser helps with code-mixed text.
4. **Add what near-misses need.** Near-misses have no injury outcome, so the "percent fatal" idea does not apply. Add a field for potential severity (what could have happened), and keep the OSHA records
   as a separate source with its own label, so the two sources are never mixed into one statistic.
5. **Use the few hundred records for evaluation first, not training.** Hand-label about 100 records, balanced across the three languages, and report accuracy and search quality per language.
   The remaining records become the search corpus. If more records arrive, retest before changing anything.
6. **Keep a person in the loop.** The system shows its extracted fields and the supervisor confirms or corrects them before saving. Corrections become new labelled examples, and I would track how often they are needed.
7. **Keep refusing when unsure.** Re-calibrate the refusal threshold on the multilingual model, because similarity scores change with the model, and test it with off-topic sentences in all three languages.

## How I would check it works
- Cross-language search test: write about 30 near-miss sentences in English and the same sentence in Hindi and Marathi. Check that the English version is found when searching in the other languages.
- Extraction accuracy per language against hand labels, compared with a keyword baseline as in this project.
- Compare one run on the original text with one run on machine-translated English text, and keep whichever is better per language.

## Risks
- Spelling in Roman-script Hindi and Marathi varies a lot, and speech-to-text errors add more noise.
- Very short records may not contain enough information. The tool should say so and not guess.
- A few hundred records give wide confidence intervals, so differences between models must be reported with their uncertainty.
- Everything stays on our own server: open-weight models only, no outside service, and names removed from records.
