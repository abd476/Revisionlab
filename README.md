# Revision Lab

CPU research prototype • English • 24 December 2026

Read [the research notebook](docs/research.md) for ZeroGPT methodology, source links, licensing issues and the first-party pilot. This is a limited phrase editor and a separate statistical style classifier. Neither is a generative LLM or a replica of ZeroGPT. No external detector calls or site deployment.

## Run on Windows PowerShell with Python 3.12

From the extracted folder, run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m src.editor "We received approximately 200 replies."
.\.venv\Scripts\python.exe -m src.score "We received approximately 200 replies."
```

The private archive includes fitted JSON files. For a fresh Git checkout, fetch and train before running inference. On Linux use python3.12 and .venv/bin/python. Run from the project root.

```powershell
.\.venv\Scripts\python.exe -m src.fetch
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.controls
```

## Findings

The phrase model deduplicates source strings case-insensitively, hashes them into a 90/10 split and searches similar pairs for shorter substitutions supported by at least eight examples and 60% of replacement votes. It suggests at most one edit. It cannot verify meaning. The split does not exclude related articles. Reports use token sequence matching against a single reference, comparing each suggestion with the unchanged source.

| Experiment | Pool before filtering | Evaluation | Changed | Closer | Tied | Farther |
|---|---:|---:|---:|---:|---:|---:|
| 212 learned rules | 213,512 | 23,742 | 20,529 | 3,549 | 6,971 | 10,009 |
| 12 manually reviewed rules | 213,512 | 23,742 | 484 | 173 | 216 | 95 |

The second run reuses the development sample after inspecting the first result. It needs independent validation. For the original run use the rules from fit directly without filtering by reviewed.json.

The style experiment uses character TF-IDF and logistic regression with five folds grouped by edit category. AUROC fell from 0.941 on the curated pairs to 0.750 on AITDNA. At the default 0.5 threshold, 183/214 Bot and 101/148 User documents were flagged. On the explicitly human-only subset 62/95 were flagged. Only 6/95 received an editing suggestion. The score is uncalibrated and unsuitable for authorship judgments. Do not launch.

## Files

- sources.json pins all four input files with SHA-256 hashes.
- reports/ stores observed measurements. Models and data stay outside Git.
- docs/collection.csv is an empty template. Keep participant data private.
- The private ZIP contains history.bundle. Run git clone history.bundle revision-lab to restore the local commit history. Copy models into the clone or retrain.
