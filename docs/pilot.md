# Public pilot protocol

Run from the project root in a clean checkout. Keep extracted material and review records under the ignored data directory. Use a private environment permitted to process the sources. This experimental selection does not populate the private consent CSV.

## Sources and reconstruction

1. Install requirements.txt and openpyxl. Run the two public collectors below. [IteraTeR](iterater.md) provides the earlier baseline and deduplication data. [Beemo](https://huggingface.co/datasets/toloka/beemo) by Mikhailov et al. supplies model_output and human_edits. Keep the upstream model terms with each example. This pilot restricts the shortlist to the Mistral, Mixtral and Zephyr families listed in the screening code.
2. From [CoAuthor](https://coauthor.stanford.edu/) by Lee, Liang and Yang, place the original writing sessions ZIP at data/coauthor.zip. Download the linked metadata workbook as data/meta.xlsx. Only the two metadata tabs are used. Keep the workbook local. The archive contains 1,447 JSONL files. Replay skipped one unsupported session. The published study reports 1,445 sessions, so archive file counts should not be read as participant counts.
3. Save [FAVA annotations](https://huggingface.co/datasets/fava-uw/fava-data/resolve/f4e40415d525b18bcb49ba241f26fd8e12eeb606/annotations.json) to data/fava/annotations.json for the separate evaluation inventory.

~~~sh
python -m pip install -r requirements.txt openpyxl
python -m src.collect
python -m src.beemo
python -m src.coauthor
python screen_extra.py
python -m src.groups
python -m src.review
~~~

The replay tracks contiguous text spans after a writer accepts a GPT-3 suggestion. It keeps changes inside the span, checks the first and last words, and removes exact normalized overlaps with earlier pools. Span boundaries may miss surrounding context. Review decisions use zero-based positions in the combined 318 Beemo and 445 CoAuthor rows. The code stops on a different snapshot. Do not replace a failed hash without reviewing the new data.

Read data/audit.jsonl for the full local decision ledger. The 20 selected examples in data/pilot.jsonl use separate CoAuthor writers, prompts and sessions across splits. Beemo prompt IDs are separate, but editor identifiers were unavailable. Development examples were used for selection. No blind test or human preference evaluation has yet been performed.

## Prepare the input

Put the trusted parent ZIP in the project root. Run once with an unused output filename.

~~~sh
python -c "from src.pilot import prepare; prepare('RevisionLab-IteraTeR.zip','data/pilot.jsonl','pilot-input.zip')"
~~~

The [Colab notebook](../notebooks/Pilot.ipynb) loads the pinned base and saved adapter, verifies the pilot rows, runs three epochs, saves the last epoch and saves a best checkpoint only on improvement. It compares greedy output with the original draft and verifies the selected loss after reloading. The reference run used torch 2.14.1+cu130, transformers 5.24.1 and peft 0.22.0. See [recorded hashes](../reports/pilot.json). A newly trained parent may produce different results.

## Additional collection

~~~sh
python -m src.helpsteer
python -m src.eval_sources
~~~

[NVIDIA HelpSteer3 Edit](https://huggingface.co/datasets/nvidia/HelpSteer3) is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The collector selects English general-domain examples, trims whitespace, renames fields and omits feedback and context text. It reserves validation first, checks duplicate text and contexts, and filters for length, contact patterns, protected references, numbers, qualifications and at least 75% word sequence overlap. Annotators were asked to follow feedback, which may add information. Verify each retained edit against the original context before training.

[JFLEG](https://github.com/keisks/jfleg) by Napoles et al. and [ASSET](https://github.com/facebookresearch/asset) by Alva-Manchego et al. are noncommercial evaluation resources. Preserve their upstream licenses and splits. The collector reads pinned Git objects and verifies the reference alignment by line count. No examples from either benchmark were used for training.
