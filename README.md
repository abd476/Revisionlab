# RevisionLab

RevisionLab studies English editing with FLAN-T5-small. The goal is to improve clarity while preserving facts, voice, references and uncertainty. Every proposed change needs review.

## Run the local editor

Use Python 3.13 inside a virtual environment. Put the trusted Replay-adapter.zip or Balanced-adapter.zip in a private folder. Weights and training examples stay out of Git. The installer checks adapter weights against the published fingerprints. The first start downloads the pinned base and meaning models unless already available.

~~~sh
python -m pip install -r requirements-app.txt
python -m src.local_model /path/to/private/folder
python -m uvicorn src.api:app --host 127.0.0.1 --port 8765 --no-access-log
~~~

Open [RevisionLab](http://127.0.0.1:8765/) and choose **Try example** then **Revise text**. The UI prefers Replay. Switch to Balanced to compare. Highlighting marks changed sentences. The editor processes one request at a time on this device and stores no draft history. Keep the server on loopback.

GET /health lists loaded models. POST /v1/revisions accepts JSON such as {"model":"Replay","text":"We conducted a review of the hiring process."} and returns the revision and sentence decisions. Explicitly select an installed model. The API defaults to Balanced. Limit input to 2,000 characters and 20 sentences. The editor may keep whole lines with numbers, quotes or qualifiers unchanged. Review suggestions before using them.

## Replay experiment

[Colab T4 notebook](https://colab.research.google.com/github/abd476/Revisionlab/blob/main/notebooks/Replay.ipynb) · [Metrics and fingerprints](reports/replay.json)

Automated checks scored 23,635 WikiSplit candidates for meaning in both directions and applied text rules. We selected 450, reserved 6,990 and excluded 16,195. Training continued from Balanced with those 450 examples, 1,800 earlier grammar pairs and 600 style and synthetic examples. The first of three epochs gave the lowest validation loss on 72 pairs.

| Measure | Balanced | Replay |
| --- | ---: | ---: |
| Validation loss | 1.167 | 0.741 |
| Raw changes across 128 drafts | 51 | 47 |
| Changes after filters | 29 | 31 |
| Filtered changes on 24 new drafts | 7 | 8 |

The first 104 drafts informed earlier filtering decisions. Only 24 drafts were new for this comparison. Replay simplified “require” to “need” twice and “regarding” to “about” once, but missed one useful edit to “The valve is closing.” The small gain in filtered edits does not establish improved naturalness or guaranteed meaning preservation. Independent reader evaluation remains open.

To rebuild the private bundle, run python -m src.replay with the directory containing WikiSplit-next.zip, Natural.zip, Balanced.zip and Balanced-comparison.json. Use the printed fingerprint in the notebook. Keep the returned archive private.

## Balanced editing experiment

[Train on a Colab T4](https://colab.research.google.com/github/abd476/Revisionlab/blob/main/notebooks/Balanced.ipynb) · [Metrics](reports/balanced.json) · [Integration and deployment plan](docs/integration.md)

Balanced continued the Natural LoRA adapter on FLAN-T5-small. It proposed more useful changes but also made more mistakes. Keep Natural available for rollback. Neither checkpoint has passed independent review for release.

| Greedy output on 104 drafts | Changed | Helpful | Neutral | Risky | Unchanged |
|---|---:|---:|---:|---:|---:|
| Natural | 18 | 13 | 0 | 5 | 86 |
| Balanced | 40 | 28 | 4 | 8 | 64 |

The assistant rated these outputs without blinding. Helpful edits improved clarity or naturalness while preserving meaning. Risk covers grammar problems, ambiguous references and meaning changes. For example, a completed inspection became a present-tense statement. Of the 104 short drafts, 56 were reused, 24 were added before training and 24 after. Several resemble training templates. On the last 24 alone, Balanced produced 4 helpful and 4 risky changes versus 3 helpful and 2 risky for Natural.

The existing phrase check on greedy output accepted 12 Balanced edits versus 7 Natural edits. A separate [post-run filter](src/suggestions.py) accepted 22 versus 9 by checking exact local substitutions, protected details and at least 0.98 entailment in both directions. It was developed on these outputs. High scores alone missed both fragments and tense changes. Evaluate again on unseen, independently rated writing before adopting the filter.

### Run record and local use

- Starting repository revision c1344d2 with the new training source bundled. The [metrics file](reports/balanced.json) records hashes, environment, seed and losses. Colab did not provide a verified cost. No external generation API or private participant data was used.
- All 7,964 [WikiSplit](https://github.com/google-research-datasets/wiki-split/tree/80f5bddf42d1a68201b7b107ee4b8d86d82e9fde) candidates received automated two-way meaning scores and screening decisions. Of 2,079 eligible rows, 700 were sampled and 1,379 reserved. Another 877 template pairs focused on concise edits. Epoch 1 was best of three, but grammar validation loss still rose from 0.705 to 1.167 on the same 72 examples. The saved adapter is experimental.
- Rebuild with `python -m src.prepare_balanced PRIVATE_DIR` using Natural.zip, Natural-collection.zip and Natural-comparison.json. Use the resulting trusted archive in the notebook. Training and the extra evaluation produce Balanced.zip and balanced104.json. The notebook verifies the exact bundle hash before importing code. After rebuilding, use the hash printed by the preparation command.
- For private CUDA inference with the repository on the Python path and the adapter extracted, run the following in the training environment. Keep the adapter and model inputs out of version control.

```python
from src.suggestions import Editor

editor = Editor("adapter")
print(editor.revise("The group made a decision to reschedule the workshop."))
```

For further collection, append `400000` to the gather command below. Rows after line 100,000 contributed 23,635 additional candidates, pending semantic review. These were excluded from training. WikiSplit derives from Wikipedia revisions under CC BY-SA 4.0. Keep attribution and check terms for all earlier training sources before any commercial release.


## Natural editing experiment

[Open the T4 notebook](https://colab.research.google.com/github/abd476/Revisionlab/blob/main/notebooks/Natural.ipynb) · [Run metrics](reports/natural.json) · [Training and inference](src/natural.py)

Continuing the Rewrite adapter reduced validation loss from 0.850 to 0.705 on 72 held-out grammar examples. The third epoch was best and the reloaded checkpoint matched. The new checkpoint produced fewer risky rewrites and missed more opportunities to improve a sentence.

| Greedy decoding on 56 short drafts | Helpful | Neutral change | Risky | Unchanged |
|---|---:|---:|---:|---:|
| Previous Rewrite adapter | 11 | 9 | 20 | 16 |
| Natural adapter | 7 | 0 | 2 | 47 |

These are unblinded assistant ratings. Helpful edits improved clarity or naturalness while preserving meaning. Risk includes awkward wording and possible meaning drift. The set includes 16 earlier drafts, 16 additions and 24 later probes. Several probes resemble synthetic training patterns. The loss comparison uses the same validation subset for both adapters.

The experimental six-beam selector still dropped articles and changed referents. For a narrower option, `src.natural.edit` takes a CUDA PEFT model, tokenizer, `Meaning()` and a list of short sentences. It accepts a greedy or five-beam candidate only if the exact change matches a listed phrase edit. On these 56 drafts this policy accepted 11 new and 6 previous suggestions. The policy was developed on these examples, so test on new text before deployment. The name `safe` in the raw comparison refers to the experimental selector and carries no guarantee. Review every suggestion.

### Data and reproduction

- Automated review scored all 6,310 additional CoEdIT candidates in both directions. A 0.95 minimum entailment score plus format, overlap, stance and edit checks retained 2,353 grammar and 588 coherence examples. We added 180 synthetic pairs and 100 unchanged targets. Validation rows were excluded from training. The entailment model can miss factual changes.
- From the repository root run `python -m src.prepare_natural PRIVATE_DIR` with the previous local files `additional-data.zip`, `benchmark-reviewed.json` and `RevisionLab-Rewrite.zip`. Upload the resulting archive into a fresh Colab T4 via Files. The notebook checks the bundle hash before importing code. Use only a trusted bundle. The public checkout omits data and weights.
- The collection script scanned the first 100,000 [WikiSplit training rows](https://github.com/google-research-datasets/wiki-split/tree/80f5bddf42d1a68201b7b107ee4b8d86d82e9fde) and queued 7,964 for semantic review. It reserved 11,285 [EASSE](https://github.com/feralvam/easse/tree/6a4352ec299ed03fda8ee45445ca43d9c7673e89/easse/resources/data/test_sets) pairs from Google sentence compression, PWKP and WikiSplit for evaluation. None entered this run. Check upstream terms and preserve attribution. Run `python -m src.gather WIKI_DIR EASSE_TEST_SETS_DIR PRIVATE_DIR OUTPUT.zip` using those revisions and the two earlier archives `rewrite-input.zip` and `additional-data.zip` in PRIVATE_DIR.


[Open the GPU pilot in Colab](https://colab.research.google.com/github/abd476/Revisionlab/blob/main/notebooks/Pilot.ipynb) · [View pilot metrics](reports/pilot.json) · [Review the data protocol](docs/pilot.md) · [Run the CPU baseline](https://colab.research.google.com/github/abd476/Revisionlab/blob/main/notebooks/RevisionLab.ipynb)

## Rewrite experiment

[Open the rewrite notebook in Colab](https://colab.research.google.com/github/abd476/Revisionlab/blob/main/notebooks/Rewrite.ipynb) · [Screening counts](reports/screening.json) · [Collection counts](reports/expansion.json)

The pilot copied all four drafts. This experiment compares the original prompt, a paraphrase prompt, continued LoRA training with triple weight on changed target tokens, and five-beam generation with meaning checks. The decoder keeps the original when no suggestion passes. A changed sentence can still be worse. Inspect examples for factual drift, grammar and usefulness before adopting a checkpoint.

Automated screening covered 711 previously held pairs and 143 HelpSteer3 candidates. Of these, 164 and 61 respectively still need semantic checks. The other 629 were flagged or held out. The report gives one primary reason per pair. These checks can miss names and changes of meaning.

We also screened [CoEdIT](https://huggingface.co/datasets/grammarly/coedit) and [HelpSteer3 Edit-Quality](https://huggingface.co/datasets/nvidia/HelpSteer3). The resulting pools contain 9,047 and 10 training candidates plus 236 and 2 validation candidates respectively. Use for research only and review upstream terms. Edit-Quality is reserved for later review.

### Run on a fresh T4

1. Use the local pilot data directory and previous pilot output. Run `python -m src.expand RevisionLab-Pilot.zip rewrite-input.zip` from the repository root or use the matching prepared bundle. The notebook verifies the exact data and adapter hashes. The public checkout alone lacks these files.
2. Run the linked notebook and select `rewrite-input.zip`. The notebook scores pairs in both directions with MiniLM, requires at least 0.85 for training, and excludes held groups and evaluation text. It samples 5,273 CoEdIT training candidates before semantic filtering.
3. Keep the downloaded archive private. Compare `examples.json` with `metrics.json` after checkpoint reload. Change counts separate the four pilot examples from the selected CoEdIT development examples. These are development measurements, not an independent test.

## Previous GPU results

**The pilot copied all four development drafts unchanged.** The loss decreased because the model assigned higher probability to the reference edits. Greedy decoding still produced the same text. This sample cannot establish a writing-quality improvement.

| Experiment | Train | Development | Initial loss | Best loss | Selected epoch |
|---|---:|---:|---:|---:|---:|
| [IteraTeR adapter](reports/iterater_gpu.json) | 1,241 | 168 | 0.4788 | 0.3672 | 3 |
| [AI draft pilot](reports/pilot.json) | 16 | 4 | 0.8915 | 0.8253 | 3 |

Each row uses a different development set. Compare losses within a row. The first run learned from human revisions of human drafts. Of 168 greedy outputs, 119 stayed unchanged, 45 changes passed heuristic checks and four changed numbers or references. The second run continued the saved LoRA adapter on edits to AI drafts. Both used a Tesla T4 and seed 42. The pilot used batches of two, AdamW and a learning rate of 0.0001. Reloading the selected adapter reproduced its development loss. There is no independent pilot test score.

## Review of 763 candidates

| Source | Train | Development | Hold | Exclude |
|---|---:|---:|---:|---:|
| Beemo | 7 | 2 | 298 | 11 |
| CoAuthor | 9 | 2 | 413 | 21 |
| Total | 16 | 4 | 711 | 32 |

Automated checks covered all 763 pairs. An AI reviewer compared both versions of each selected pair. Holds include unresolved source terms, fragmentary context and changes that need closer examination. Exclusions include reversed claims, omitted details and broken punctuation. The [decision code](src/review.py) binds the selection to a frozen source snapshot. No independent human sign-off or commercial clearance is implied.

## Additional data

- [HelpSteer3 Edit](reports/helpsteer.json) supplied 14,461 samples. After checks, 130 training and 13 validation candidates await review. They did not enter this pilot.
- [JFLEG and ASSET](reports/evaluation_sources.json) supplied 1,501 grammar and 2,359 simplification inputs with multiple references. They remain separate for evaluation. Check for overlap with WikiLarge before reporting cross-corpus results.
- [FAVA](https://huggingface.co/datasets/fava-uw/fava-data) provides 460 annotated passages for checking factual errors. Factual corrections can change the original claim.

## Reproduce the GPU pilot

Use the [IteraTeR notebook](notebooks/IteraTeR.ipynb) to produce the parent adapter or use the saved parent ZIP. Prepare the reviewed research input as described in [the pilot protocol](docs/pilot.md). In a fresh Colab GPU runtime, open the [pilot notebook](notebooks/Pilot.ipynb), run the cell and upload the trusted pilot-input.zip when prompted. Save the downloaded result before disconnecting. The notebook pins the training commit. Local data, review records and weights stay out of Git.

For inference, extract the selected ZIP and pass the best directory to the loader below in a Python environment with PyTorch, Transformers and PEFT. The adapter requires its original base model.

~~~python
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from src.finetune import MODEL, REVISION, PREFIX
from src.revise import check

tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
base = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
model = PeftModel.from_pretrained(base, "best").eval()
draft = "We received approximately 200 replies."
inputs = tok(PREFIX + draft, return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=512, num_beams=1)[0]
candidate = tok.decode(output, skip_special_tokens=True)
print(check(draft, candidate) if output[-1] == tok.eos_token_id else (draft, "incomplete"))
~~~


## Try the public experiment

In Colab, run **Setup** and **Public experiment**. A CPU is sufficient. The notebook clones main into a fresh directory, prints the commit, runs the tests and trains a preference model on IteraTeR.

For local use, clone the repository and activate a Python 3.12 virtual environment. The unit tests can run before installing the training dependencies. Run these commands from the repository root.

~~~sh
python -m unittest discover -s tests -v
python -m pip install -r requirements.txt
python -m src.collect
python -m src.preference
python -m src.summary
~~~

The collector checks file hashes and filters 4,018 human revision pairs to 1,241 training, 168 development and 156 held-out test pairs. See [the screening rules and data source](docs/iterater.md).

| Method | Human revision ranked higher | Ties | Draft ranked higher | Score |
|---|---:|---:|---:|---:|
| Character TF-IDF and logistic regression | 109 | 1 | 58 | 65.2% |
| Prefer the shorter text | 81 | 22 | 65 | 54.8% |

[Development results](reports/preference.json) give ties half credit. This experiment compares two existing versions of a sentence. It does not measure the quality of generated text. The test pairs remain unscored.

## Run all CPU experiments

~~~sh
python -m src.pipeline
python -m src.context "We received approximately 200 replies."
~~~

The pipeline verifies public inputs, trains the phrase editor and style classifier, evaluates human controls, fits a contextual edit selector and runs the preference experiment. Data and fitted models stay under ignored directories. Aggregate results appear in [reports](reports/).

[GitHub Actions](.github/workflows/train.yml) runs tests on pull requests and the full CPU pipeline on pushes to main. Choose **Run workflow** and select **revisions** for the shorter experiment. The workflow uploads aggregate metrics for 14 days.

## Separate private training protocol

Use the [notebook](notebooks/RevisionLab.ipynb) in a private Colab session only when the data owner permits processing there. Select a GPU under **Runtime → Change runtime type**, rerun **Setup** and follow the private training cells. For local training, use a CUDA environment with PyTorch installed.

1. Prepare AI drafts paired with genuine human revisions using the [CSV header](docs/collection.csv) and [review protocol](AGENTS.md). Keep editors, sources, briefs, prompts and text separate across train, dev and test. IteraTeR contains human drafts and cannot substitute for this dataset.
2. In Colab, upload the approved file to `/content/pairs.csv`. Locally, save it as `data/private/pairs.csv` and run the commands below. Keep private records and weights out of Git and public CI.
3. Download the run before ending the Colab session. Keep the archive private.

~~~sh
python -m src.pairs
python -m pip install -r requirements-gpu.txt
python -m src.finetune
~~~

FLAN-T5-small trains for three epochs with seed 42 and batches of two. Inputs including the editing instruction and targets must each fit within 512 tokens. Each run writes metrics under runs/ and saves a best/ checkpoint only when development loss improves over the base model. The test split stays separate. Review any candidate with blinded readers before release.

## What the baselines tell us

- **Phrase editor.** On 23,742 development sentences, [212 learned rules](reports/unfiltered.json) moved 3,549 sentences closer to a reference and 10,009 farther away. [Twelve reviewed rules](reports/metrics.json) moved 173 closer and 95 farther. Rule selection reused the development sample.
- **Context editor.** A ridge regressor trained on 4,374 proposals. On the [separate WikiLarge evaluation](reports/context.json), it changed six of 359 sentences. Four tied and two moved farther from the reference. Reference overlap cannot establish factual fidelity.
- **Style classifier.** AUROC fell from 0.941 on curated pairs to 0.750 on AITDNA. It flagged [62 of 95 human-only controls](reports/controls.json). Its score is unreliable for authorship judgments. No ZeroGPT evaluation was performed.
