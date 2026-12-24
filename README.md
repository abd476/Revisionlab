# RevisionLab

English revision experiments for human review. Start with [AGENTS.md](AGENTS.md) and [research notes](docs/research.md). The site, API and client are out of scope during model development.

## Cloud and local execution

GitHub Codespaces reads .devcontainer/devcontainer.json. The CPU workflow in .github/workflows/train.yml tests pull requests and retrains on main pushes or manual dispatch. It exports aggregate reports only. It does not provision a GPU. Keep private data off hosted public runners.

Run these commands from the project root in a Python 3.12 virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.pipeline
python -m src.context "We received approximately 200 replies."
```

To reproduce just the phrase and style models, run python -m src.fetch then python -m src.train. For optional private neural training, see AGENTS.md. A separate CUDA PyTorch installation and approved private pairs are required.

## Context model

A ridge regressor learned from 4,374 substitution proposals. It ranks approved edits by estimated change in reference overlap. On the reused 23,742-sentence development split, it changed 289 sentences (110 closer, 49 farther, 130 tied). In the separate WikiLarge test split, six of 359 changed (zero closer, two farther, four tied). This sample does not support release. No ZeroGPT testing was performed.

## Findings

The phrase model deduplicates source strings case-insensitively, hashes them into a 90/10 split and searches similar pairs for shorter substitutions supported by at least eight examples and 60% of replacement votes. It suggests at most one edit. It cannot verify meaning. The split does not exclude related articles. Reports use token sequence matching against a single reference, comparing each suggestion with the unchanged source.

| Experiment | Pool before filtering | Evaluation | Changed | Closer | Tied | Farther |
|---|---:|---:|---:|---:|---:|---:|
| 212 learned rules | 213,512 | 23,742 | 20,529 | 3,549 | 6,971 | 10,009 |
| 12 manually reviewed rules | 213,512 | 23,742 | 484 | 173 | 216 | 95 |

The second run reuses the development sample after inspecting the first result. It needs independent validation. For the original run use the rules from fit directly without filtering by reviewed.json.

The style experiment uses character TF-IDF and logistic regression with five folds grouped by edit category. AUROC fell from 0.941 on the curated pairs to 0.750 on AITDNA. At the default 0.5 threshold, 183/214 Bot and 101/148 User documents were flagged. On the explicitly human-only subset 62/95 were flagged. Only 6/95 received an editing suggestion. The score is uncalibrated and unsuitable for authorship judgments. Do not launch.
## Human revision experiments

See [collection and filtering](docs/iterater.md). With the workflow installed, main pushes run the full CPU pipeline. In Actions, choose RevisionLab CPU and Run workflow with the revisions option for the short experiment. Pull requests only run tests. No secrets, private pairs or GPU are required. Only aggregate metrics are uploaded. Private GPU fine-tuning remains separate from GitHub Actions.
