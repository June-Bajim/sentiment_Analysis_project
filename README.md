# Senti

Senti classifies English Amazon app reviews as positive, neutral, negative or mixed. The model combines annotated reviews, rating proxies and synthetic data. Results describe review sentiment and should not be interpreted as purchase advice.

## Local setup

Run these PowerShell commands from the repository root with Python 3.12.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python train.py
.venv\Scripts\python transformer.py
.venv\Scripts\python sources.py
.venv\Scripts\python benchmarks.py
.venv\Scripts\python minilm.py
.venv\Scripts\python contextual.py
.venv\Scripts\python calibrate.py
.venv\Scripts\python compare.py
.venv\Scripts\python -m pytest -q
.venv\Scripts\python app1.py
```

Open http://127.0.0.1:5000/signup and create an account. The default database lives at `instance/senti.db`. No database server or NLTK download is needed. The development secret changes each restart, so previous sessions expire. Use a persistent secret in deployments.

## Analysis

Use Try a new review for a single multiline review, independently of any selected file. For batches, paste one review per line or upload a UTF-8 CSV with a `content` header. The server accepts 1–500 nonblank reviews, up to 5,000 characters each and 12 MB per request. It collapses whitespace. Export includes only visible rows. The history page shows the latest 50 batch totals for the current account. The database retains earlier counts. Contact messages and email addresses are stored in the message table for operator review. No email is sent.

Authenticated POST requests to `/predictions` require the session cookie and the `X-CSRFToken` header from the dashboard form. Send multipart field `file` or JSON such as `{"reviewText":"Great app\nVery slow"}`. The response includes a counts object and an ordered results array with review, sentiment, confidence percentage and topics. Invalid input returns 400. Sign in before submitting. The dashboard handles this automatically.

Topic detection is experimental. It labels clauses containing a small set of app-related keywords. It can miss context, sarcasm, multiple topics and negation. Confidence is the highest estimated class probability. Unfamiliar words or emoji-only input may yield a prediction based on class frequencies. Inspect ambiguous results manually.

## Rebuilding the previous baseline

`train.py` reads only content and score from amazon_reviews.csv. Scores 1–2, 3 and 4–5 map to negative, neutral and positive. It drops missing text and invalid ratings, removes texts with conflicting sentiment labels, then deduplicates before a stratified 80/20 split. Three-fold macro F1 on training data selects among logistic regression, multinomial Naive Bayes and linear SVM with word unigrams and bigrams. If SVM wins, the final model uses cross-validated probability calibration. See metrics.json and the Model page for held-out results.

Training replaces sentiment.joblib and transformer.py produces encoder.joblib. Restart the server after retraining. Load only trusted locally generated artifacts. The dataset contains identifiers. Verify usage and redistribution rights before sharing it or making the repository public.

## Deployment

Set environment variables in the process or deployment service. .env.example lists the names and is not automatically loaded. Set SECRET_KEY to an independently generated random secret of at least 32 bytes. Use HTTPS_ONLY=1 behind an HTTPS reverse proxy. For MySQL set DATABASE_URL to `mysql+mysqlconnector://USER:PASSWORD@HOST:3306/DATABASE` using URL-encoded credentials and a dedicated account. Create the database first. Startup creates missing tables but does not migrate existing schemas. Back up existing data before switching. Local SQLite accounts are separate from MySQL accounts.

Use `waitress-serve --listen=127.0.0.1:8080 --call app1:create_app` from the activated environment. Alternatively build after training with `docker build -t senti .` and run with `docker run --env-file .env -v senti-data:/app/instance -p 127.0.0.1:8080:8080 senti`. The Docker image excludes training data. Use a Linux-built model for Linux deployments if portability issues arise. Rate limits are per process and remote IP by default. For multiple workers configure shared limiter storage and its driver, and configure trusted proxy handling for client addresses.

CI runs training and tests on Python 3.12. No automated publishing is configured.

## Dashboard and administration

CSV labels in expected_sentiment are optional. Supported values are positive, neutral, negative and mixed. Empty labels do not count toward metrics. Matrix rows are expected labels. Macro averages include classes present in truth or predictions. Use Errors only before exporting a CSV of mismatches. Excel and PDF always cover the full batch. The PDF truncates excerpts to 220 characters and uses built-in Latin fonts. Use Excel for full Unicode review text.

History keeps totals. Save full batch explicitly persists review text and labels in the database until deleted. Administrators can view names, counts and contact messages and remove datasets. Only the owner can open a dataset in the app. Ensure the database and backups are access-controlled. To authorize a verified existing account, run the following on the server, replacing the example address.

    .venv\Scripts\python -m flask --app app1:create_app grant-admin owner@example.com

No account becomes an administrator automatically. Confirm the account belongs to the operator before granting access because registration does not verify email ownership.

## Interpreting results

The active four-class pipeline predicts positive, neutral, negative and mixed directly. It assigns an extra **uncertain** status when confidence is under 60%, the top two probabilities differ by less than 25 points, or no two consecutive English letters are present. These are triage heuristics. The best class still counts toward all metrics. Keep the uncertain filter enabled to review ambiguous rows.

Training and comparison steps after the legacy baseline:

1. sources.py downloads pinned [SemEval 2014 training XML](https://huggingface.co/datasets/alexcadillon/SemEval2014Task4) and [MiniLM-L3](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2) and checks their hashes. Review the upstream terms before sharing data or models. No review text is sent to external models.
2. benchmarks.py verifies both synthetic 100-row files against benchmark_lock.json. Each has 25 examples per sentiment. Text normalization excludes matching examples from training. The original examples were already known. The new set was written and locked before training and first scored after calibration. For future changes both sets should be treated as regression tests. Neither substitutes for an independent sample of user traffic.
3. four_data.py maps conflicting or opposing aspect-term annotations to mixed and combines other aspect labels with short one- and five-star app reviews from the old training split. augment.py adds neutral templates, polarity examples and paired clauses within each partition. Template families are split separately. Exact duplicates are removed but synthetic examples can still share vocabulary and structure.
4. minilm.py fine-tunes a rank-32 update to the last output projection, its layer normalization parameters and a four-class head. The best of eight epochs is selected on the development set. It uses 96 tokens at most. contextual.py combines those logits with full-text TF-IDF probabilities and cues from up to 12 clauses. The development set is also used to fit this combiner. The Model page uses a separate audit set. TF-IDF contributions explain only the linear component. Emotions are lexical cues. Aspect predictions use keywords and clause polarity. Recommended actions use predefined advice ranked by model evidence.
5. calibrate.py fits temperature on a separate split and produces calibrated.joblib, including the adapter and audit metrics. Deployment also needs the original model.safetensors and tokenizer.json inside pretrained. Restart after rebuilding. The 820-row audit includes augmented examples and differs in composition from the benchmarks.
6. compare.py reruns both versions and writes comparison.json, row-level comparison CSVs and error-only CSVs. It also checks the archived predictions for the original 100 reviews. The old 18-row fixture is not a performance target.

For the optional isolated browser test, install Playwright for Node and Edge. Run .venv\Scripts\python tests/preview.py and then node tests/dashboard.cjs in another terminal from the project root. Stop the preview after testing. The test uses an in-memory database on port 8081.
