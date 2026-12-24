# RevisionLab

RevisionLab studies how to improve English prose while preserving facts, citations, uncertainty and voice. The current experiments rank existing edits and suggest small substitutions for human review. The neural editor still needs a reviewed training set.

[Open the training notebook in Google Colab](https://colab.research.google.com/github/abd476/Revisionlab/blob/main/notebooks/RevisionLab.ipynb) · [View CPU runs](https://github.com/abd476/Revisionlab/actions/workflows/train.yml) · [Research notes](docs/research.md)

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

## Optional GPU training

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
