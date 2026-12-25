# Connecting RevisionLab to an editor

The README documents the working local editor and API. The following proposal covers future deployment. No production service or external LLM is enabled.

## Choose the model path first

Use the fine-tuned FLAN-T5-small model for sentence revision by default. The LoRA adapter requires the base model and tokenizer pinned in src/finetune.py. A local deployment can run without sending drafts to a third-party generation API. The base model and MiniLM are third-party models, so this is a fine-tuned system, not a model trained from scratch.

A larger instruction model can propose a second candidate for complex text. Keep this option explicit. Show the provider, data handling and estimated cost before sending text externally. Keep provider keys on the backend. A self-hosted alternative can sit behind the same interface. For a general question or a new draft, use a separate compose feature. Rewriting and answering questions need different evaluations.

## Build one end-to-end feature

1. Freeze an adapter, base revision, tokenizer, selection policy and checksums together. Start a private Python inference worker. Load the weights once at startup, switch to evaluation mode and check a known example before reporting readiness. Reject oversize inputs explicitly. Start with one short English sentence and preserve whitespace when adding paragraph support later.
2. Build a FastAPI backend. Implement the contract below against a fake worker first, then use the private worker. Authenticate the caller, cap request size and rate, set timeouts and use a bounded queue. Keep raw text out of logs and analytics. Log the request ID, model version, duration, token count and decision. On failure return a clear error and keep the draft intact.
3. Build a React editor with a draft box, Revise button and side-by-side diff. Require explicit acceptance before replacing the draft. Keep undo and reject actions. Ignore stale responses when the user has edited the text. Render plain text. Store examples for training only through separate, recorded consent.
4. Test the complete request against staging. Include unchanged text, changed dates, negation, names, malicious-looking input treated as data, empty text, long text, timeouts and concurrent requests. Compare p50 and p95 latency, cost per accepted edit, useful edit rate and critical errors against the previous version.

## Proposed HTTP contract

The browser sends POST /v1/revisions to the backend over HTTPS.

    {"text":"The group made a decision to meet.","mode":"local"}

A successful response can look like this illustrative example.

    {"id":"example-1","status":"suggestion","original":"The group made a decision to meet.","revision":"The group decided to meet.","model_version":"candidate-1","warnings":[]}

An unchanged result uses status unchanged and the original string. If a candidate fails a check, return status withheld and the original with reason codes. Distinguish failed requests with HTTP 422 for unsupported input, 429 for capacity or rate limits, and 503 for an unavailable worker. Never silently switch to an external provider.

The backend calls the worker over a private network using service authentication. The worker returns candidates and model version. The backend applies shared checks to all providers, including exact numbers and references, uncertainty, entity changes, negation and bidirectional entailment. These checks can miss changes in who did what. Keep the user in control.

## Deployment order

Deploy a versioned worker container with read-only access to private model storage. Benchmark CPU and GPU under expected traffic before choosing hardware. Deploy the API container on the same private network and expose only the authenticated API. Serve the static editor through a CDN with /v1 routed to that API. Colab is for experiments. Keep staging and production credentials separate.

Before public release, check all upstream license and consent conditions, use fresh blinded comparisons with independent readers, and investigate every material factual error. The proposed project gate is zero observed critical errors and a lower 95% confidence bound above 50% preference among non-ties. Report ties and edit coverage. Start with a small canary and roll back by switching the worker version to the prior pinned artifact. Disable suggestions if neither version meets the gate.
