# Human revision corpus

[IteraTeR human sentence dataset](https://huggingface.co/datasets/wanyu/IteraTeR_human_sent/tree/e22e0371dac444239b944f9293f5b491d62b73f0) by Wanyu Du, Vipul Raheja, Dhruv Kumar, Zae Myung Kim, Melissa Lopez and Dongyeop Kang. See [Understanding Iterative Revision from Human-Written Text](https://arxiv.org/abs/2203.03802). The dataset card lists Apache 2.0. Review upstream rights and attribution before distributing data or using it commercially. The repository contains code, source hashes and aggregate counts only.

Run from the repository root after installing requirements.txt.

    python -m src.collect
    python -m src.preference
    python -m src.summary

The collector verifies file digests. It reserves all test documents and normalized text first, then development, then training. It rejects duplicate sources within each split, unchanged text, other edit intents, large length changes, selected contact patterns, altered numbers, changed qualifiers and changed protected references. It does not establish full privacy, semantic equivalence or author separation. Check near duplicates and perform human review before neural training.

The resulting data/iterater/{train,dev,test}.jsonl files contain doc_id, draft, revision and intent. Preserve the upstream partitions. Never copy these records into the private consent CSV or assign them fictitious consent. The sources are human revisions of human prose. They support a proxy task. The model still needs reviewed examples of actual AI draft editing.

The linear preference model uses differences in character TF-IDF vectors. Each pair and its inverse train the model. Development scores describe how often the model prefers the supplied revision. A simple comparison favors the shorter string. Ties count as half. Results do not measure generated writing quality, authorship or ZeroGPT performance. The held-out partition is screened only.

For the target corpus, start with a private pilot as specified in AGENTS.md. Keep the original source brief, model version, unedited draft, human revision and second reviewer’s verdict linked by pair_id. Reject hallucinated specifics and lost uncertainty. Never use web submissions as training material by default.
