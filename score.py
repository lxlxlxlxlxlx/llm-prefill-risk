"""Optional GPU pass over the two synthetic suites, with no answer generation."""
import argparse
import csv
from pathlib import Path
import re

from tasks import format_prompt, registries, two_hop

MODEL = "Qwen/Qwen3-1.7B"


def overlap(row):
    words = lambda s: set(re.findall(r"\w+", s.casefold()))
    q = words(row["question"])
    return max(len(q & words(s)) for s in re.split("[.!?]+", row["context"]) if s.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["registry", "two_hop"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit-pairs", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path to preserve existing results")
    if args.batch_size < 1 or (args.limit_pairs is not None and args.limit_pairs < 1):
        parser.error("batch size and pair count must be positive")

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("this reproduction uses a CUDA device with bfloat16 support")
    with np.load(Path(__file__).with_name("c6c.npz"), allow_pickle=False) as archive:
        det = dict(archive)
    rows = registries() if args.task == "registry" else two_hop()
    if args.limit_pairs:
        rows = rows[:2 * args.limit_pairs]
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            texts = [format_prompt(tok, row, MODEL) for row in batch]
            enc = tok(texts, padding=True, return_tensors="pt").to("cuda")
            qend = ((enc.input_ids == end) & enc.attention_mask.bool()).int().argmax(1) - 1
            if (qend < 0).any():
                raise ValueError("User boundary missing. Check the checkpoint's chat template.")
            pred = model(**enc, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            idx = torch.arange(len(batch), device=qend.device)

            def feature(layer, pos):
                h = pred.hidden_states[int(layer)][idx, pos]
                return torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy()

            x = np.concatenate([feature(i, qend) for i in det["qend_layers"]] +
                               [feature(i, -1) for i in det["last_layers"]], axis=1)
            z = ((x - det["mean"]) / det["scale"]) @ det["coef"] + det["intercept"]
            p = pred.logits[:, -1].float().softmax(-1)
            entropy = -(p * p.clamp_min(1e-12).log()).sum(-1)
            for row, logit, ent in zip(batch, z, entropy.tolist()):
                row.update(logit=float(logit), entropy=ent)
            del pred

    with args.output.open("x", encoding="utf8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["task", "cluster", "supported_logit", "missing_logit",
                         "supported_entropy", "missing_entropy", "supported_overlap", "missing_overlap"])
        for a, b in zip(rows[::2], rows[1::2]):
            writer.writerow([a["kind"], a["pair"], a["logit"], b["logit"],
                             a["entropy"], b["entropy"], overlap(a), overlap(b)])


if __name__ == "__main__":
    main()
