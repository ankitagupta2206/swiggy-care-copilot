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






DISCLOSURES:

Part A: data preparation
File	What it does
src/utils.py
    Helper for the reports. md_table turns a DataFrame into a Markdown table, and the Report class writes headings, text and tables into a docs/*.md file.

src/data.py	
    read_orders and read_tickets load the CSVs. audit_orders returns shape, dtypes, missing counts, duplicates and describe(). clean_orders removes the 80 duplicates, parses order_date, fills missing rating and age with the median, and flags high-value orders by the IQR rule.

src/features.py	
    build_features adds month, day of week, weekend flag, delay_min, delay_ratio, value_per_item, distance_band, the ordinal membership_level_code and the one-hot columns. It also holds the feature lists that Part B uses.

src/make_part_a.py	
    Runs the audit, cleaning and feature building, saves orders_clean.csv and orders_features.csv, and writes docs/data_audit.md and docs/eda_findings.md.






Part B: segments and the risk model
File	What it does

src/segments.py	
    Builds one row per customer, standardises three columns, runs K-Means for K = 2 to 6, records inertia and silhouette, fits the final model, names the segments, saves the segment files and models/segmenter.pkl, and starts docs/modelling_report.md.

src/train.py	
    The largest script. It does the stratified split, the always-no-refund baseline, logistic regression, random forest and XGBoost, 5-fold cross-validation, GridSearchCV and RandomizedSearchCV, the threshold-cost table, L1 vs L2, importance tables, the fairness check and model versioning. It also writes model_v1.pkl, model_v2.pkl, the registry and RISK_THRESHOLD into predict.py.

src/predict.py	
    load_model, predict_one and predict_batch. It rebuilds features for a new order, looks up its segment (or assigns one with the saved K-Means for an unknown customer) and returns the risk probability.






Part C: ticket text
File	What it does

src/text.py	
    clean_text and preprocess (regex cleaning, stop words, Porter stemming), tfidf_manual, the sentence-embedding helper, the PyTorch network definition and classify_ticket.


src/text_experiments.py
	Builds Bag-of-Words and TF-IDF matrices, trains the TF-IDF + logistic regression classifier and the MiniLM + PyTorch network, compares them, lists the errors and writes docs/text_report.md.






Part D: policy retrieval
File	What it does

src/rag.py	
    The section chunker and the 200-character chunker, your own cosine_sim, the saved vector store, retrieve and the keyword baseline.

src/llm.py	
    build_prompt with the five labelled sections, the deterministic mock_llm, MIN_SCORE and answer. It also writes prompts/system_prompt.md.

src/rag_eval.py	
    Compares the three retrieval methods on the 12 questions, runs the hallucination check on 15 questions and writes docs/rag_report.md.






Part E: the agent
File	What it does

src/tools.py	
    The four tools: get_order_details, check_delay_compensation (policy P01), predict_refund_risk and search_policy.

src/memory.py	
    The Memory class: the conversation buffer, key facts, vector memory with recall, and the 150-word guard in history_for_prompt.

src/agent.py
    run_agent, which perceives, reasons using a rule table, acts with tools and observes through the mock LLM. It builds the trace and refuses invalid input.

src/agent_eval.py	
    Runs the three validation cases, the 12-turn session and the eight scenarios, and writes docs/agent_report.md.






Part F: serving
File	What it does

app.py	
    The FastAPI app with /health, /predict-risk, /triage and /ask, plus pydantic input validation that returns a 422 error for bad input.

src/api_log.py
    Calls the three POST endpoints, times predict_one and predict_batch, checks that they agree, and writes docs/api_log.md.











THE REPORT TEXT:

Part B: docs/modelling_report.md

K justification:
    K = 3 because inertia has its elbow there (1473.6 to 465.9, then small drops) and silhouette peaks at 0.7000. It also matches the three customer types in the data.	

Accuracy explanation:
    A model that always predicts "no refund" scores about 0.894 while catching no refunds, so precision, recall, F1 and ROC AUC are used instead.

Feature-importance reading:
    Delay features and restaurant rating make business sense. Only restaurant_rating clears the 2 x std rule. Several continuous columns carry no real signal and impurity importance over-ranks them. L1 kept 7 of 41 features.

Fairness judgement:
    Flag-rate gap 8.68 points is acceptable, since Tier-2 is delayed more. Recall and precision gaps are borderline. Samples are small (18 positives).

MitigatioN:
    A separate threshold per city tier, or reweighting Tier-2 rows, then re-measure on more data.

Threshold limitation:
    The threshold was chosen on the test set, so the cost estimate is slightly optimistic.




Part C: docs/text_report.md

Stemming vs lemmatization:
    You chose Porter stemming because it is fast and needs no part-of-speech tags, and routing only needs related words to share a token.

Loss and overfitting:
    Loss falls steadily, and train accuracy 1.000 against test 0.9778 is a 2.22-point gap, which suggests little overfitting.


Routing choice:
    The MLP is used because its macro-F1 (0.9779) beats TF-IDF (0.9499).


Error-analysis causes:
    All eight errors come from tickets with a second ", also" complaint, and the predicted category matches that second clause. Two rows also have shared vocabulary ("money/bank" words and "stuck"). I checked each ticket from your screenshot before writing these.




Part D: docs/rag_report.md

Mid-word chunks:
    Cutting every 200 characters can separate a threshold from its rule, so the chunk misleads and embeds poorly.


MIN_SCORE evidence:	
    Highest out-of-scope score 0.1381, lowest in-scope 0.2763, so 0.25 separates them with a small margin.


Keyword-miss vocabulary gaps:
    For Q2, Q3, Q5, Q6 and Q8, the question's wording differs from the policy's ("coupons" vs "promo codes", "debited" vs "deducted"). The gap phrases for Q2, Q3, Q5, Q6 and Q8 are my wording, not measured.


Retrieval-failure reasons:	
    Q1 returned P04 and Q12 returned P03. The reasons are my guesses at why, not tested. Treat them as plausible explanations, not findings.


RAG vs fine-tuning bullets:
    Seven bullets written by the script: policies change often, retrieval reads the current text, citations are auditable, and Part B is the better fit for a trained model.



Part E: docs/agent_report.md

Agent memory sentences: 
    Turns 3 and 11 were answered from key facts, and turn 12 from vector memory, which recalled turn 6.


Single vs several agents:
    Eight bullets written by the script: one agent is enough here, with conditions for splitting.



README FILE REPORT:

Here is each README section I drafted, what it says, and where the facts came from. As with the report text, I wrote the wording; the numbers come from my own runs.

Model card-------------

Intended use:
    Rank orders by refund risk so care staff can check them proactively, route tickets, and answer policy questions. It is not meant to approve or reject refunds automatically.

Data:
    Fully synthetic, generated by src/generate_data.py (seed 2604): 4,000 unique orders (10.675% refund rate) and 900 tickets in six categories.

Metrics:
	Champion XGBoost (RandomizedSearchCV), test ROC AUC 0.7919, plus precision, recall and F1 at chosen threshold. Ticket routing macro-F1 0.9779.	

Fairness:
	Tier-2 flagged 19.88% vs 11.20% for Metro (gap 8.68 points); recall 0.5556 vs 0.4478; precision 0.3030 vs 0.4225. The flag-rate gap is judged acceptable and the recall and precision gaps borderline. Samples are small (166 orders, 18 positives). Mitigation: per-tier thresholds or reweighting.


Known limitations:
	Synthetic data, single split, few Tier-2 positives, templated tickets (so real-world text scores would be lower), the two retrieval misses, a mock LLM that only restates the top chunk, a regex-and-rules agent, and a small MIN_SCORE margin (0.0263).	

Human oversight:
	A person reviews every high-risk order before any automatic rejection (policy P12), and every refusal, "No policy found" answer, unknown order ID and escalation from the agent.	






Monitoring and retraining table:

Signal	and Trigger I proposed------
Refund rate:
	Moves more than 2 percentage points from the training rate of 10.7% for 4 weeks in a row

Delay distribution:
	Population stability index above 0.2, or the 90th percentile moves by more than 10 minutes

Ticket category mix:
	Any category share moves by more than 10 points, or macro-F1 on a weekly labelled sample falls below 0.80

Retrieval quality:
	Out-of-scope answers or wrong-policy rate above 10% on an audit set, or any change to policies.md

**These thresholds (2 points, 0.2 PSI, 10 points, 0.80, 10%) are typical rules of thumb I chose.**




RESPONSIBLE AI CHECKLISTS:

Item:Status=Why
Data representativeness:	Not met=	Data is synthetic, so it does not represent real customers
Missing data and outliers handled:	Met=	Median imputation; outliers flagged, not deleted (docs/data_audit.md)
Bias evaluated on all groups:	Met=  for city_tier only	Metro vs Tier-2 fairness check; other groups were not checked
Stability under cross-validation:	Met=	5-fold stratified CV (docs/modelling_report.md, sections 4 and 5)
Explainability:	Met=	Feature importance, permutation importance, L1 coefficients, agent traces
Privacy:	Met=	Synthetic data only; no personal information or secrets
Human oversight for high-risk decisions:	Met=	A person reviews high-risk orders before any rejection (policy P12)
Continuous monitoring:	Not met=	Only a monitoring plan exists; nothing is deployed