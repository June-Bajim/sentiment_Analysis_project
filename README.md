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

Use Try a new review for a single multiline review, independently of any selected file. For batches, paste one review per line or upload a UTF-8 CSV with a `content` header. The server accepts 1–500 nonblank reviews, up to 5,000 characters each and 12 MB per request. It collapses whitespace. CSV export includes only visible rows. PDF and Excel use the full batch. The history page shows the latest 50 batch totals for the current account. The database retains earlier counts. Contact messages and email addresses are stored in the message table for operator review. No email is sent.

Authenticated POST requests to `/predictions` require the session cookie and the `X-CSRFToken` header from the dashboard form. Send multipart field `file` or JSON such as `{"reviewText":"Great app\nVery slow"}`. The response includes a counts object and an ordered results array with review, sentiment, confidence percentage and topics. Invalid input returns 400. Sign in before submitting. The dashboard handles this automatically.

Topic detection is experimental. It labels clauses containing a small set of app-related keywords. It can miss context, sarcasm, multiple topics and negation. Confidence is the highest estimated class probability. Unfamiliar words or emoji-only input may yield a prediction based on class frequencies. Inspect ambiguous results manually.

## Rebuilding the previous baseline

`train.py` reads only content and score from amazon_reviews.csv. Scores 1–2, 3 and 4–5 map to negative, neutral and positive. It drops missing text and invalid ratings, removes texts with conflicting sentiment labels, then deduplicates before a stratified 80/20 split. Three-fold macro F1 on training data selects among logistic regression, multinomial Naive Bayes and linear SVM with word unigrams and bigrams. If SVM wins, the final model uses cross-validated probability calibration. See metrics.json and the Model page for held-out results.

Training replaces sentiment.joblib and transformer.py produces encoder.joblib. Restart the server after retraining. Load only trusted locally generated artifacts. The dataset contains identifiers. Verify usage and redistribution rights before sharing it or making the repository public.

## Deploy on Railway

The container runs without retraining. It includes the four-class parameters in `senti-v1.safetensors` and downloads the public MiniLM base model and tokenizer at build time. The build checks SHA-256 digests against `source_hashes.json` and runs a model prediction. No Hugging Face token is required. Source datasets and local databases stay out of the image.

1. Check the workspace plan and available project, volume and service slots. This setup uses one web service and one PostgreSQL service with its own volume. The Docker workflow tests a single CPU and 512 MiB of memory.
2. In an empty Railway project, provision PostgreSQL and connect a web service to this repository on `master`. Use the root Dockerfile with no custom start command.
3. Set the web service's `DATABASE_URL` to the private reference `${{Postgres.DATABASE_URL}}`, adjusting the service name if necessary. Use a fresh database. The server creates missing tables. It does not migrate existing schemas. No external PostgreSQL account is needed.
4. Generate a random `SECRET_KEY` once, for example with `python -c "import secrets; print(secrets.token_hex(32))"`. Store the result only as a Railway service secret. Railway supplies `PORT` and `RAILWAY_ENVIRONMENT_ID`. The latter enables secure session cookies and rejects startup without PostgreSQL and a persistent key.
5. Set the web health check path to `/health` and its timeout to 180 seconds. Generate a public HTTPS domain for the web service only. The server loads the model before accepting connections. The health endpoint checks database connectivity. The first request after idle sleep may take longer.
6. Confirm the health endpoint returns HTTP 200, register at `/signup`, and check a single review and a CSV. Local accounts do not transfer. Review usage in Railway, especially database storage. Production request logs include method, route name, status and elapsed time without review bodies.

### Local production checks

Use `docker build -t senti .` and `docker run --rm -p 127.0.0.1:8080:8080 senti` for a disposable SQLite demo. For a persistent database configure environment variables in the process or pass `--env-file .env`. The example file is not loaded automatically. Outside Railway, set `HTTPS_ONLY=1` behind HTTPS. The limiter uses process memory and the Railway edge client IP when hosted. For multiple instances use shared storage and its driver.

The GitHub Actions Railway container workflow builds the image, launches it with an ephemeral PostgreSQL database, and tests registration, sign-in, a 500-row batch, dataset storage and exports. The regular Verify workflow rebuilds and tests training. After retraining, run `python portable.py` locally to regenerate the portable parameters before committing a model update. Never run the disposable smoke test against a live customer database.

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
