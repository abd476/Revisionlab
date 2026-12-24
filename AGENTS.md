# RevisionLab agent guide

## 1. Work on the model first

Help the writer revise English prose while preserving claims, uncertainty, citations and voice. Return the original when the proposed change cannot be justified. A detector score is a secondary diagnostic. Never use it to certify authorship or choose a winning model. Leave backend, frontend and deployment for a later milestone.

### Start a reproducible run

Use Python 3.12 at the repository root. Codespaces installs the CPU dependencies on creation. In a fresh shell create a virtual environment, activate it and run the following commands.

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python -m src.pipeline

The pipeline verifies nine input files, fits the reviewed editor and style classifier, checks human controls, then fits a contextual edit selector and an IteraTeR preference baseline. Read reports/metrics.json, controls.json, context.json, collection.json, preference.json and run.json. Save each experiment under a unique run ID before rerunning. Check source revisions and hashes if a download fails. Never accept changed bytes automatically.

### Interpret the baseline

The phrase editor learns short substitutions from WikiLarge. The context model scores each candidate using the words around it and can abstain. A higher match to a reference can still hide a changed fact. The classifier flagged 62 of 95 human-only controls. Do not expose it as a verdict. Keep all data, weights, private text and credentials outside Git and public artifacts.

## 2. Collect and train on genuine revisions

### Build a private pilot

Use docs/collection.csv as the header for data/private/pairs.csv. Start with 20 consenting editors and ten distinct drafts per person. Reserve 14 editors for train, three for dev and three for test. Split by writer, brief and source before assignment. Include academic summaries, technical explanations, emails and general prose. Save the original brief separately for review.

Have one editor revise each draft and a second person check it against the brief. Preserve valid unchanged examples. Reject new claims, removed caveats, invented details and altered figures. Record review_status as accept, training_ok as yes and withdrawn as no only when supported by records. Use pseudonymous IDs. Check near duplicates manually. Require separate approval for commercial use and external scoring.

### Run a private GPU experiment

Use an approved private CUDA runtime with PyTorch. Keep the CSV on a private volume. Never upload it to public Actions. Verify the consent records and run these commands in order.

    python -m src.pairs
    python -m pip install -r requirements-gpu.txt
    python -m src.finetune

FLAN-T5-small runs for three epochs with seed 42 and batches of two. The trainer stops on overlength inputs and saves a checkpoint only when development loss beats the base model. Inspect runs/<timestamp>/metrics.json. A lower loss qualifies a candidate for blinded review. It cannot establish quality on its own.
For private review, run python -m src.revise runs/<timestamp>/best with a draft on standard input. The command returns the original on failed checks. Keep output out of public logs.

## 3. Evaluate before building the product

### Compare three versions

Freeze a fresh test set after development. Compare the unchanged draft, the context editor and the trained candidate. Randomize the order and hide model identity. Ask two reviewers to judge clarity, naturalness, voice and fidelity separately. Resolve disagreement with a third reviewer. Preserve ties. Summarize results by genre and writer, with uncertainty grouped by author.

### Check every proposed revision

Compare prices, dates, units, names, links, citations and code verbatim. Inspect negation and uncertainty in both directions. For example, changing “may reduce errors” to “reduces errors” strengthens the claim and fails review. A failed check should return the original for review. Automated checks are incomplete. Keep failed cases as regression tests with permission.

### Decide whether to advance

Require zero observed critical factual changes and a lower 95% confidence bound above 50% for blinded preference among non-ties. Report tie rate and edit coverage alongside preference. These are proposed research criteria. Repeat on fresh material before release. An inconclusive result means collect more reviews.

### Finish each task

Record the commit, data hashes, consent scope, environment, seed, cost, metrics, limitations and rollback checkpoint. Report what actually ran and any missing permissions. Advance to an API only after the model passes review and the owner requests that phase. Do not deploy from a training run.
