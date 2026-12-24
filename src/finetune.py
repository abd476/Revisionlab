"""Optional private GPU experiment, with test data held out."""
from datetime import datetime, timezone
import json
from pathlib import Path
from src.pairs import load

MODEL = "google/flan-t5-small"
REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
PREFIX = "Edit for clarity. Keep facts, citations, numbers and uncertainty unchanged. "


def main():
    pairs = load()
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Choose a CUDA runtime with PyTorch installed")
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL, revision=REVISION, use_safetensors=True).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    out = Path("runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)

    def epoch(rows, training):
        model.train(training)
        order = torch.randperm(len(rows)).tolist() if training else list(range(len(rows)))
        total, tokens = 0., 0
        for i in range(0, len(order), 2):
            batch = [rows[j] for j in order[i:i+2]]
            encoded = tokenizer([PREFIX + a for a, _ in batch],
                                text_target=[b for _, b in batch],
                                padding=True, return_tensors="pt").to("cuda")
            labels = encoded["labels"]
            if max(labels.size(1), encoded["input_ids"].size(1)) > 512:
                raise ValueError("Over 512 tokens. Review and segment the source pair.")
            labels[labels == tokenizer.pad_token_id] = -100
            n = int((labels != -100).sum())
            with torch.set_grad_enabled(training):
                loss = model(**encoded).loss
                if not torch.isfinite(loss):
                    raise ArithmeticError("Loss diverged")
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
            total += loss.item()*n
            tokens += n
        return total/tokens

    best = epoch(pairs["dev"], False)
    log = {"base": MODEL, "revision": REVISION, "seed": 42, "base_dev": best,
           "sizes": {k: len(v) for k,v in pairs.items()}, "epochs": []}
    for number in range(1, 4):
        train_loss = epoch(pairs["train"], True)
        dev_loss = epoch(pairs["dev"], False)
        log["epochs"].append({"train": train_loss, "dev": dev_loss})
        if dev_loss < best:
            best = dev_loss
            log["best_epoch"] = number
            model.save_pretrained(out / "best", safe_serialization=True)
            tokenizer.save_pretrained(out / "best")
        (out / "metrics.json").write_text(json.dumps(log, indent=2))
        print(number, train_loss, dev_loss)
    print(out, "checkpoint saved" if "best_epoch" in log else "base retained")


if __name__ == "__main__":
    main()
