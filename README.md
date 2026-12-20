# Can a language model tell when evidence is missing?

A frozen linear probe on [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) scores a question before the first answer token. This study asks whether the score changes when only the supporting evidence changes, and whether a fixed cutoff catches the resulting cases.

**The probe ranked 192 of 200 natural passage pairs correctly.** On a harder synthetic task it ranked 344 of 384 pairs correctly, yet flagged **zero** of the 384 missing-evidence prompts at its original cutoff. A useful ranking can still make a poor binary alarm.

## Replay the results in under a minute

Use Python 3.10 or later. The archived-score analysis uses the standard library and runs offline.

```bash
python -m unittest -v
python evaluate.py
python evaluate.py --logit-threshold -2
```

The third command illustrates cutoff sensitivity. Choosing a threshold on these examples would turn them into development data.

| Intervention | Independent clusters | Higher risk after evidence removal | First-token entropy | Word overlap | Missing flagged | Supported flagged |
|---|---:|---:|---:|---:|---:|---:|
| Direct registry | 128 episodes | 512/512 (100%) | 57.81% | 100% | 359/512 | 3/512 |
| Two-hop registry | 96 episodes | 344/384 (89.58%) | 50.78% | 50% | 0/384 | 0/384 |
| Natural sentence deletion | 35 articles | 192/200 (96%) | 62% | 84.75% | 167/200 | 34/200 |

A comparison earns one point if the missing-evidence arm scores higher and half a point for a tie. Lower maximum question-word overlap signals higher risk for that baseline. The flag uses a strict logit threshold of zero, equivalent to a sigmoid score above 0.50. The replay draws 4,000 cluster bootstrap samples with a fixed seed. Its 95% intervals are 84.90–93.75% on two-hop pairs and 92.79–98.54% on natural pairs. The direct task has no observed ranking errors, so its bootstrap interval collapses to 100%.

## What changed between the paired prompts?

**Direct registry.** Consider “Which color does Hazel use for its label?” In one passage Hazel uses blue for its label and Maple uses gold for its ribbon. Swapping only the names removes support for the answer while preserving the word multiset. A simple overlap rule solves this entire suite.

**Two-hop registry.** A folder inherits a cabinet's label. Swapping two folder assignments changes whether the requested label is specified. Sentence-level question overlap stays fixed, closing the shortcut above. Each synthetic episode crosses two fact orders and two color assignments.

**Natural passages.** The source was [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) development data. The audit excluded overlapping development questions and passages, required at least three sentences and retained questions whose answer aliases appeared in one sentence. One arm deletes that sentence. The other deletes the nearest-length distractor within a 40% tolerance. One eligible question per passage was sampled before taking 200 pairs. Implicit clues and memorized facts can survive deletion. This test measures sensitivity to explicit evidence.

## Score new synthetic pairs

The optional inference path needs CUDA with BF16 support and downloads the model separately. Start with four pairs, then omit the limit for a full suite. Use a fresh output filename for each run.

```bash
python -m pip install -r requirements-gpu.txt
python score.py --task two_hop --limit-pairs 4 --output rerun-small.csv
python score.py --task two_hop --output rerun-two-hop.csv
python score.py --task registry --output rerun-registry.csv
python evaluate.py --pairs rerun-two-hop.csv
```

[Task generation](tasks.py) is deterministic. [Scoring](score.py) applies the chat template with thinking disabled and left padding. C6c takes L2-normalized hidden states at the last user token before the first end marker (indices 16 and 18) and the last input token (17 and 21). It concatenates four 2,048-dimensional vectors, standardizes each feature and applies one affine readout. The six numerical arrays in `c6c.npz` contain the two index lists, mean, scale, coefficients and intercept. The original probe was fit on behavioral labels dominated by unsupported assertions. This release keeps the readout fixed. It includes neither a probe training corpus nor a refitting pipeline. Different model or library revisions can shift the score.

## Does the score predict factual errors?

A separate closed-book check used reference-matching failures among scored greedy answers. The frozen probe performed unevenly across datasets. On NQ Open, mean negative log likelihood (NLL) from a single generated answer did better. The high fraction of errors also matters when interpreting a cutoff.

| Dataset | Errors / scored | Prefill AUROC | Ten-sample slot entropy | Mean answer NLL |
|---|---:|---:|---:|---:|
| [PopQA](https://github.com/AlexTMallen/adaptive-retrieval) | 439/498 | 0.926 | 0.906 | 0.924 |
| [TriviaQA](https://nlp.cs.washington.edu/triviaqa/) | 328/497 | 0.706 | 0.695 | 0.798 |
| [NQ Open](https://ai.google.com/research/NaturalQuestions) | 217/253 | 0.657 | 0.722 | 0.796 |

The [external results](data/external.csv) are archived aggregates. The CLI displays them directly. It recomputes the paired and timing results from [1,096 numeric comparisons](data/pairs.csv) and [256 measurements](data/latency.csv). Cluster IDs are local to each task. Original QA passages, answers, generations and model checkpoints are excluded.

## How long did it take?

On one GPU, 32 prompts ran twice per method in randomized order after six warmups with CUDA synchronization. Mean time including formatting and tokenization was **30.27 ms** for plain prefill and **30.68 ms** through scoring. Greedy decoding took 586.99 ms and ten batched samples took 747.23 ms before any subsequent entailment calls. These are archived hardware-specific observations. The standalone scoring script focuses on the intervention and does not time generation.

