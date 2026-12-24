# Research notebook • 24 December 2026

## What ZeroGPT discloses

[DeepAnalyse](https://www.zerogpt.com/deep-analyse) describes combining whole-document, sentence and finer learned signals. Training sources reportedly include internet and educational material and generated examples. The [paid API](https://api.zerogpt.com/docs) documents highlighted spans and a percentage of words attributed to AI. A value of 80 therefore does not mean an 80% chance the writer used an AI tool. The underlying decision thresholds, weighting, training examples and calibration remain unknown. Treat burstiness and perplexity as hypotheses. No API was queried and no writing was sent to the service.

[RAID](https://aclanthology.org/2024.acl-long.674/) motivates testing unseen generators and domains. [MASH](https://aclanthology.org/2026.findings-acl.1487/) already studies style transfer and detector evasion. [DAMAGE](https://aclanthology.org/2025.genaidetect-1.9/) tests detectors against modified text. A new study should measure which edits help real writers while retaining qualifiers, evidence and intent. Assess detection separately from editorial quality.

## Data inventory

| Source | Download and use | Important constraint |
|---|---|---|
| [ReverseGPT, AI Writing Tells](https://huggingface.co/datasets/alexreversegpt/ai-writing-tells) | 100 pairs, 14 categories. Style classifier only. Card metadata CC BY 4.0. | Constructed contrasts, unverified authorship. Row 002 adds a meeting duration, time and subject. Unsuitable as factual targets. |
| [Dycke et al., UKPLab AITDNA](https://huggingface.co/datasets/UKPLab/AITDNA) | Document test split, 362 texts from 99 author IDs. Evaluation only. | Bot means at least half the tokens attributed to AI. User can include assistance. Only 95 records explicitly mark human_only. Metadata says CC BY-SA 4.0 while card text mentions GPL 2.0. Clarify terms before reuse. |
| [Zhang and Lapata, WikiLarge via TS_T5](https://github.com/KimChengSHEANG/TS_T5) | 296,402 training pairs for phrase mining. | Simplified Wikipedia differs from human revisions to AI drafts. Alignment noise, damaged encoding and loss of specifics occur. Verify upstream reuse and attribution before distribution. |
| [Lee et al., CoAuthor](https://coauthor.stanford.edu/) | Candidate only. 1,445 sessions with edit histories. | Replay accepted suggestions and subsequent user edits. Verify alignment and permission first. |

The manifest includes two additional 359-line WikiLarge test files. It pins source revisions and file hashes. No raw corpus is included in the distribution. The models are experimental. No commercial rights assessment has been completed.

## First-party collection pilot

1. Recruit 20 consenting adult editors for 10 passages each. Assign each editor to one split before assigning tasks (14 training, 3 development, 3 test). Use disjoint prompts and source documents across splits. Include academic summaries, technical explanations, workplace email and general prose. Balance writers who use English as an additional language across splits.
2. Create 200 distinct 120–250 word drafts from owned factual briefs. Record generator version, prompt ID, brief ID and date. Reserve a generator for testing. Collect separately authored human controls and unchanged drafts. Never use undisclosed customer submissions.
3. Ask editors to improve clarity in their own voice without adding evidence or changing names, dates, numbers, citations, negations or uncertainty. Allow unchanged responses. Pay for review time irrespective of detector scores. Collect separate choices for training, commercial reuse, publication and external scoring. Keep revocation keys outside Git.
4. A second reviewer checks claims against the brief and marks each pair accept, revise or reject. Reject new facts, missing caveats or personal information. Resolve disagreements with a third reader. Group paraphrases and near duplicates with their source before freezing splits.
5. The proposed pilot is for feasibility. Extend to 2,000 reviewed pairs only after quality review. Compare an unchanged baseline, this editor and a small pretrained sequence-to-sequence model fine-tuned on approved pairs. Do not treat a 30-document test as proof of product performance.

Use docs/collection.csv as the field layout. Store actual rows in ignored data/private. Only import approved, consented and de-identified pairs. Keep consent records separately. Remove withdrawn rows and rebuild affected checkpoints.

## Launch decision

Freeze a new evaluation set. Randomize the original and edited order for blinded readers. Count ties separately. Report preference with author-clustered confidence intervals, changes in meaning, untouched citations, edit coverage and results by genre. Require a lower 95% preference bound above 50% on non-ties and zero observed critical factual changes before considering a beta. These are proposed criteria. Conduct separate opt-in paired ZeroGPT tests with authorized access, record version/date, original and edited scores, and count false flags on human-only controls. Do not present a score as proof of authorship. No launch on the current evidence.
