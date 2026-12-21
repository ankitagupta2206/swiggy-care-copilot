# Swiggy Care Copilot

## Overview
Synthetic-data capstone for a food-delivery care operation. It has six connected parts: data preparation (Part A), a customer-segment and refund-risk model (Part B), ticket text classification (Part C), policy retrieval with a mock LLM (Part D), a tool-using agent with memory (Part E), and a FastAPI service with a model card (Part F). All data is synthetic, produced by `src/generate_data.py` with a fixed seed. No real Swiggy or customer data is used, and no paid service or API key is needed.

## Setup
```
python -m venv .venv
source .venv/bin/activate          # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt    # macOS: run "brew install libomp" first for XGBoost
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```
The sentence-embedding model all-MiniLM-L6-v2 is downloaded once on first use and then cached locally.

## How to reproduce
Run from the repository root, in this order. Each step writes the files that the next step reads.
```
python src/generate_data.py            # data/raw/orders.csv, tickets.csv, policies.md
python -m src.make_part_a              # Part A: data/processed/orders_clean.csv, orders_features.csv, docs/data_audit.md, docs/eda_findings.md
python -m src.segments                 # Part B: segments, orders_model.csv, models/segmenter.pkl (starts docs/modelling_report.md)
python -m src.train                    # Part B: models, threshold, fairness, registry (appends to docs/modelling_report.md)
python -m src.text_experiments         # Part C: docs/text_report.md, ticket models
python -m src.rag_eval                 # Part D: docs/rag_report.md, section store, prompts/system_prompt.md
python -m src.agent_eval               # Part E: docs/agent_report.md
uvicorn app:app --host 127.0.0.1 --port 8000     # Part F: run in a separate terminal
python -m src.api_log                  # Part F: docs/api_log.md (needs the server running)
```
Note: re-running `src.segments`, `src.train`, `src.text_experiments`, `src.rag_eval` or `src.agent_eval` regenerates its report, which replaces the written analysis in it.

## Repository layout
```
swiggy-care-copilot/
├── README.md
├── requirements.txt
├── app.py                     # Part F: FastAPI service
├── data/
│   ├── raw/                   # orders.csv, tickets.csv, policies.md (generated, never edited)
│   └── processed/             # cleaned, feature, model, segment and store files
├── notebooks/                 # optional exploration
├── src/
│   ├── generate_data.py       # data generator (unchanged)
│   ├── data.py                # Part A: read, audit, clean
│   ├── features.py            # Part A: feature engineering
│   ├── make_part_a.py         # Part A: writes processed files and reports
│   ├── segments.py            # Part B: K-Means customer segments
│   ├── train.py               # Part B: models, tuning, threshold, fairness
│   ├── predict.py             # Parts B and F: load_model, predict_one, predict_batch
│   ├── text.py                # Part C: cleaning, TF-IDF, embeddings, classify_ticket
│   ├── text_experiments.py    # Part C: writes docs/text_report.md
│   ├── rag.py                 # Part D: chunking, cosine similarity, retrieval
│   ├── llm.py                 # Part D: prompt builder and mock LLM
│   ├── rag_eval.py            # Part D: evaluation and report
│   ├── tools.py               # Part E: four agent tools
│   ├── memory.py              # Part E: buffer, key facts, vector memory
│   ├── agent.py               # Part E: agent loop
│   ├── agent_eval.py          # Part E: transcript, scenarios, report
│   ├── api_log.py             # Part F: request log and timings
│   └── utils.py               # report helpers
├── models/                    # model_v1.pkl, model_v2.pkl, segmenter.pkl, ticket models, model_registry.md
├── prompts/
│   └── system_prompt.md       # Part D
└── docs/
    ├── data_audit.md          # Part A
    ├── eda_findings.md        # Part A
    ├── modelling_report.md    # Part B
    ├── text_report.md         # Part C
    ├── rag_report.md          # Part D
    ├── agent_report.md        # Part E
    └── api_log.md             # Part F
```

## Versions used
Python 3.11.9, NumPy 2.4.6, pandas 3.1.2 . All other packages are pinned in `requirements.txt`.

Actual counts from the committed raw file: `orders.csv` has 4,080 rows and 21 columns, with 80 exact duplicate rows (4,000 unique orders, 1,048 distinct customers). Missing values in the raw file: 169 in `restaurant_rating` and 195 in `customer_age`. `tickets.csv` has 900 rows, 150 per category.

## Results summary
| Item | Value |
|---|---|
| Part B champion XGBoost (RandomizedSearchCV), decision threshold 0.2 | test ROC AUC 0.7919; at the threshold: precision  0.3846, recall 0.4706, F1 0.4233 |
| Part C: TF-IDF + logistic regression | macro-F1 0.9499 |
| Part C: MiniLM embeddings + PyTorch MLP (used for routing) | macro-F1 0.9779 |
| Part D: semantic retrieval, section chunks | hit@1 10/12 (83%), hit@3 11/12 (92%) |
| Part D: semantic retrieval, fixed 200-character chunks | hit@1 10/12 (83%), hit@3 11/12 (92%) |
| Part D: keyword baseline | hit@1 5/12 (42%), hit@3 8/12 (67%) |
| Part D: hallucination check (MIN_SCORE 0.25) | 3/3 out-of-scope questions refused, 0/12 in-scope wrongly refused, 10/12 correct policy IDs |
| Part E: scenarios | 8/8 match the expected values |

## Model card
- **Intended use:** rank orders by refund risk so care staff can check them proactively, route incoming tickets to the right queue, and answer care-policy questions with the policy that applies. It is not meant to approve or reject refunds automatically.
- **Data:** fully synthetic, generated by `src/generate_data.py` (seed 2604): 4,000 unique orders (refund rate 10.675%) and 900 tickets in six categories. It imitates the structure of a care operation but is not real data.
- **Metrics:** champion XGBoost (RandomizedSearchCV), test ROC AUC 0.7919. At threshold 0.2 (chosen by minimum cost, INR 15 per false positive and INR 120 per false negative): precision  0.3846, recall 0.4706, F1 0.4233. Ticket routing macro-F1 is 0.9779. Full tables are in `docs/modelling_report.md`.
- **Fairness (Metro vs Tier-2, test set, at the threshold):** Tier-2 orders are flagged as risky 19.88% of the time against 11.20% for Metro (gap 8.68 points). Recall is 0.5556 for Tier-2 against 0.4478 for Metro (gap 0.1078). Precision is 0.3030 against 0.4225 (gap 0.1195). The flag-rate gap is judged acceptable because Tier-2 orders really are delayed more often in this data. The recall and precision gaps are borderline: Tier-2 customers get more unnecessary checks. The Tier-2 group has only 166 test orders and 18 positives, so all gaps are indicative only. Mitigation to try: a separate threshold per city tier, or reweighting Tier-2 rows.
- **Known limitations:** synthetic data and a single random split; very few Tier-2 positives; tickets are keyword-heavy and templated, so the real-world text score would be lower; the two retrieval misses (Q1 and Q12) show that short or vague questions can pull the wrong policy; the mock LLM only restates the first retrieved chunk; the agent uses regular expressions and a rule table, not a real language model; the cosine cut-off for refusing out-of-scope questions has a small margin (0.0263 below the lowest in-scope score).
- **Human-oversight rule:** a person must review every order flagged as high refund risk before any automatic rejection (policy P12). A person must also review every refusal, "No policy found" answer, unknown order ID and escalation produced by the agent, and any ticket that stays unresolved for 48 hours.

## Monitoring and retraining
| Signal | What is monitored | Trigger that starts retraining |
|---|---|---|
| Refund rate | share of orders with a refund request, weekly | moves more than 2 percentage points from the training rate of 10.7% for 4 weeks in a row |
| Delivery delay distribution | median and 90th percentile of delay_min, and the population stability index (PSI) against the training data | PSI above 0.2, or the 90th percentile moves by more than 10 minutes |
| Ticket category mix | share of each of the six categories, plus macro-F1 on a weekly labelled sample | any category share moves by more than 10 points, or sample macro-F1 falls below 0.80 |
| Retrieval quality | share of out-of-scope questions answered, and wrong-policy rate on a fixed audit set of questions | either above 10%, or any change to policies.md (rebuild the section store and re-run the audit) |

## Versioning
Git holds the code, the small text reports, the prompt, the README and `models/model_registry.md`. A data-and-model version control system such as DVC should hold `data/raw/`, `data/processed/` and the binary model files (`models/*.pkl`, `models/*.pt`), because they are large, change as a unit and do not diff well in Git. A model trained on one data version cannot be reproduced from code alone: the result also depends on the exact data, the train/test split, the random seeds and the library versions. The same code on a changed dataset gives a different model, so the data version, code commit and model file must be recorded together (the registry file does this for the two model versions).

## Responsible AI checklist
| Item | Status | Evidence or reason |
|---|---|---|
| Data representativeness | not met | the data is synthetic and generated from fixed rules, so it does not represent real customers (`docs/data_audit.md`) |
| Missing data and outliers handled | met | median imputation, outliers flagged and not deleted (`docs/data_audit.md`, `docs/eda_findings.md`) |
| Bias evaluated on all groups | met for city_tier only | `docs/modelling_report.md` section 8; other groups such as age or membership were not evaluated |
| Stability under cross-validation | met | 5-fold stratified CV in `docs/modelling_report.md` sections 4 and 5 |
| Explainability | met | impurity and permutation importance, L1 coefficients (`docs/modelling_report.md` section 7); agent traces (`docs/agent_report.md`) |
| Privacy | met | synthetic data only, no personal information, no keys or secrets in the repository |
| Human oversight for high-risk decisions | met | model-card rule above and policy P12 in `data/raw/policies.md` |
| Continuous monitoring | not met | only a plan exists (section above); nothing is deployed |