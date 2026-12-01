# Data dictionary

## data/COI_QA_dataset.csv (and .xlsx)

10,856 English question–answer pairs generated from the Constitution of India, one row per pair.

| Column | Type | Values / format | Description |
|---|---|---|---|
| `qa_id` | string | `COI-QA-00001` … `COI-QA-10856` | Unique, stable pair identifier |
| `question` | string | | Generated question |
| `answer` | string | | Generated answer; out-of-scope answers read "Not in Constitution" |
| `type` | string | `positive` (7,599), `negative` (2,154), `oos` (1,103) | Answer orientation requested at generation: answerable, false premise / wrong answer, out of scope |
| `question_category` | string | `What`, `How`, `Why`, `Who`, `Where`, `When` | Interrogative category |
| `source` | string | | Marginal-note title of the provision the pair was generated from (not unique: 32 titles are shared by 74 units) |
| `candidate_units` | string | `U000`; several separated by `\|` | Corpus units whose title matches `source` |
| `candidate_articles` | string | `0` = Preamble; Article numbers; `\|`-separated | Article or Schedule numbers of the candidate units |
| `supporting_unit` | string | unit ID or empty | Unit the audit judge identified as supporting the pair |
| `supporting_article` | string | | Article number of `supporting_unit` |
| `evidence` | string | | Span of provision text quoted by the judge as evidence |
| `audit_verdict` | string | `correct` (8,520), `partial` (554), `incorrect` (1,780), `unscored` (2) | Automated audit (Gemini 3.1 Pro, temperature 0) of the answer against the provision text, for the claimed type |
| `label_consistent` | 0/1 | | 1 if the answer behaves as its `type` says (answers, corrects the premise, or declines) |
| `fluent` | 0/1 | | 1 if question and answer are grammatical and coherent |
| `negative_subtype` | string | `premise_correction` (1,092), `distractor` (1,015), `mislabelled_positive` (47); empty for non-negatives | Second-pass classification of negative pairs |
| `oos_corpus_status` | string | `not_answerable` (1,023), `answerable` (56), `partly` (24); empty for non-OOS | Whether the out-of-scope question is answered anywhere in the whole Constitution (6 retrieved units, judged by Gemini 3.1 Pro) |
| `in_llm_audited_subset` | boolean | TRUE for 8,520 pairs | Pair has `audit_verdict = correct`. LLM-audited, not expert-validated |
| `flag_near_duplicate` | boolean | | Character 3-gram Jaccard > 0.85 with an earlier question |
| `flag_semantic_duplicate` | boolean | | multilingual-e5 cosine > 0.98 with an earlier question |
| `flag_long_answer` | boolean | | Answer longer than 200 characters (review trigger only) |
| `flag_oos_nonstandard` | boolean | | Out-of-scope answer differs from exactly "Not in Constitution" |
| `flag_non_oos_says_not_in_constitution` | boolean | | Positive or negative answer that says "Not in Constitution" |
| `flag_ambiguous_source` | boolean | | `source` title maps to more than one unit |
| `flag_any` | boolean | TRUE for 325 pairs | Any of the flags above |

## data/COI_multilingual_corpus.csv (and .xlsx)

480 constitutional units (Preamble, Articles, Schedules) in English and 19 Indian languages; one row per unit.

| Column | Description |
|---|---|
| `unit_id` | Unit identifier `U000`–`U479`, referenced by `candidate_units` and `supporting_unit` |
| `article` | Article or Schedule number (`0` = Preamble) |
| `title`, `description` | English marginal-note title and provision text |
| `title_<Language>`, `description_<Language>` | Translation into Assamese, Bengali, Dogri, Gujarati, Hindi, Kannada, Konkani, Maithili, Malayalam, Manipuri, Marathi, Nepali, Odia, Punjabi, Sanskrit, Sindhi, Tamil, Telugu and Urdu (Google Cloud Translation API v3; nine entries re-translated with Gemini 3 Flash, see manuscript) |

## evaluation/

| File | Contents |
|---|---|
| `ablation_split.json` | The 79 held-out marginal-note titles and split statistics for the ablation (Validation 3); test item IDs are the `qa_id` values in `ablation_answers_judged.csv` |
| `ablation_answers_judged.csv` | All 12,300 ablation answers with configuration, seed and judge label |
| `ablation_summary.csv` | Per-configuration metrics: mean ± SD over seeds and pooled Wilson intervals (Tables 8, 9, S3) |
| `neg_exp_sources.csv`, `neg_exp_pc_judged.csv`, `neg_exp_di_judged.csv` | Negative regeneration with separate prompts on 60 titles, with audit and subtype labels (Table 7) |
| `oos_corpus_check.csv` | Whole-corpus answerability check of every out-of-scope pair |
| `kappa_confusion.csv` | Confusion matrix between audit and subtyping passes |
| `backtranslation.csv`, `backtranslation_summary.csv` | Back-translation chrF per unit and per language |
| `gate_rows.csv`, `gate_summary.csv` | Refusal-gate robustness on held-out provisions and Hindi/Gujarati |
| `bharatbot/bb_testset.csv` | 364 test questions (paraphrased dataset questions, new out-of-scope questions, Hindi and Gujarati translations) |
| `bharatbot/bb_answers.jsonl` | BharatBot v2.1 answers with retrieved pairs and similarity scores |
| `bharatbot/all_system_answers_judged.csv` | Answers of BharatBot and four baselines with judge labels |
| `bharatbot/table10.csv`, `gate_eval.csv`, `gate.json` | Table 10 metrics and refusal-gate results and thresholds |
