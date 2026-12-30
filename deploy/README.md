# Deploy to Google Cloud Run

The investigator runs as one Cloud Run service: FastAPI and the LangGraph agent, with the
MCP server started as a subprocess in the same container. The model is Gemini on
Vertex AI.

## Cost

At demo traffic this stays inside the free tiers:

- **Cloud Run** (request-based billing): the first 180,000 vCPU-seconds, 360,000
  GiB-seconds and 2 million requests each month are free. The service scales to zero
  when idle, so it uses nothing between visits. [Pricing](https://cloud.google.com/run/pricing)
- **Gemini on Vertex AI** is charged per token, about $0.03 per investigation with
  `gemini-3.5-flash` at list price; new Google Cloud accounts' trial credits cover it.
- **Firestore** keeps saved investigations so they survive restarts. Its free tier
  covers a demo: 1 GiB stored, 50,000 document reads and 20,000 writes a day, on the
  project's `(default)` database only. One investigation, start to review, uses about
  60 writes and 50 reads, so the free tier covers about 300 a day.
  [Pricing](https://cloud.google.com/firestore/pricing)
- **Artifact Registry** stores the container image (about 830 MB); storage over the free
  allowance costs a few cents a month.

Google Cloud needs a billing account on the project even when usage stays free. Set a
budget alert (Billing > Budgets & alerts) before deploying.

## One-time setup

```bash
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
    artifactregistry.googleapis.com secretmanager.googleapis.com

# The key callers must send as X-API-Key.
python -c "import secrets; print(secrets.token_urlsafe(32), end='')" \
    | gcloud secrets create investigator-api-key --data-file=-

# Let the service read it and call Gemini on Vertex AI.
PROJECT_ID=$(gcloud config get-value project)
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
SA="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
gcloud services enable aiplatform.googleapis.com firestore.googleapis.com
# Saved investigations: the free-tier (default) database, in Native mode.
gcloud firestore databases create --location=us-central1
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="$SA" --role=roles/datastore.user
gcloud secrets add-iam-policy-binding investigator-api-key \
    --member="$SA" --role=roles/secretmanager.secretAccessor
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="$SA" --role=roles/aiplatform.user
```

## Deploy

From the repo root:

```bash
gcloud run deploy riskshield-investigator \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --min-instances 0 --max-instances 1 \
  --cpu 1 --memory 1Gi --timeout 300 \
  --set-env-vars GEMINI_MODEL=gemini-3.5-flash,GOOGLE_GENAI_USE_VERTEXAI=true,GOOGLE_CLOUD_PROJECT=$PROJECT_ID,GOOGLE_CLOUD_LOCATION=global,INVESTIGATOR_STORE=firestore \
  --set-secrets INVESTIGATOR_API_KEY=investigator-api-key:latest
```

`--allow-unauthenticated` makes the URL reachable; every endpoint except `/health` still
requires the `X-API-Key` header. `INVESTIGATOR_STORE=firestore` saves every step of an
investigation and the decision log in Firestore, so a case paused for review, or one that
stopped partway, is still there after the instance shuts down or restarts. Without it
the service keeps them in SQLite files on the instance, which are lost when it stops.
`--max-instances 1` keeps the demo's cost and model spend bounded.

Gemini runs on Vertex AI under the service's own identity, so no model key is stored. To use a
Gemini API key instead, store it as a secret and replace the three `GOOGLE_*` variables with
`--set-secrets GEMINI_API_KEY=<secret>:latest,...`.

## Try it

```bash
URL=$(gcloud run services describe riskshield-investigator --region us-central1 \
    --format='value(status.url)')
KEY=$(gcloud secrets versions access latest --secret investigator-api-key)

curl "$URL/health"
curl -X POST "$URL/investigations" -H "X-API-Key: $KEY" \
     -H "Content-Type: application/json" -d '{"transaction_id": "TXN-0029993"}'
# then approve or override:
curl -X POST "$URL/investigations/<investigation_id>/review" -H "X-API-Key: $KEY" \
     -H "Content-Type: application/json" -d '{"analyst": "you", "action": "approve"}'
```

The first request after an idle period takes a few seconds longer while an instance starts.
