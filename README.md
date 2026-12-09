# Adaptive speculative decoding

This project measures whether a small network can choose a faster draft length than a fixed-length policy while preserving the target model's greedy output. The draft is Pythia-70M, the target is Pythia-410M, and prompts come from the official train, validation, and test splits of WikiText-103 raw. The runner pins the model and dataset revisions. [Draft model](https://huggingface.co/EleutherAI/pythia-70m) · [Target model](https://huggingface.co/EleutherAI/pythia-410m) · [Dataset](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-103-raw-v1)

## Run

Use Python 3.9 or later. Install a CUDA-enabled PyTorch build in the environment first if needed for your GPU.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m speculative --quick --device cuda
python -m speculative --device cuda --overlap-policy
```

The first Pythia run downloads the model weights and dataset in parallel, roughly 1.4 GB total. The default run samples 128 training, 32 validation, and 48 test prompts and generates up to 32 tokens per prompt. The quick run uses 24, 8, and 12 prompts and generates up to 16 tokens. Run `python -m speculative --help` to change the split sizes, output budget, maximum draft length, and number of timing repeats. Device selection is automatic when `--device` is omitted. Inspect `--quick` timings on your hardware before committing to the default run.

The offline smoke run needs only PyTorch. The optional GPT-NeoX test needs Transformers and creates its own tiny random models without downloading weights. The optional overlap test needs CUDA.

```sh
python -m speculative --smoke
python -m unittest discover -s tests -v
```

## Private Kaggle GPU run

Copy `kaggle/kernel-metadata.example.json` to `kaggle/kernel-metadata.json` and replace `YOUR_KAGGLE_USERNAME` with your account name. From the project directory, run `./scripts/kaggle_run.sh`. It uploads changed source to the private Kaggle dataset, launches the private T4 kernel, and downloads the version's logs, metrics, traces, and plots to `kaggle_results/vN/`. The runner checks both models' FP16 weights and compares fixed-length output with target-only greedy output on the excerpts used for diagnosis. It logs the target's top logits at the first divergence for the reused cache, a rebuilt cache, and scalar decoding. It tries default SDPA, eager attention, the SDPA math backend, and eager attention with FP32 score accumulation. It records nonfinite scalar outputs and whether each backend preserves default SDPA greedy output. Use `./scripts/kaggle_run.sh --resume N` to reconnect to an existing kernel version.

If a configuration passes the pilot against its own target-only greedy reference, the benchmark regenerates acceptance labels on the token-by-token greedy trajectory and checks all trace completions before training. It times the policies on 48 fresh test excerpts, with all policies decoding each excerpt before moving to the next. The new first-token control uses eight confidence bins and fits a draft length from 1 to 8 for each bin on validation. The online policy checks confidence after every draft token. The hidden-state predictor uses 50% dropout and restores the checkpoint with the lowest validation loss.

The helper uses the official Kaggle client in `.kaggle-cli/` and the account in `kaggle/kernel-metadata.json`. For a fresh installation, create a Python 3.11+ environment at `.kaggle-cli` and install `kaggle==2.2.5` and `six`. Store your token in `~/.kaggle/access_token` or sign in with `.kaggle-cli/bin/kaggle auth login`. The source archive contains the project code and report sources. Downloaded data, local environments, credentials, and generated results stay outside the archive.

To test the FlashAttention family used in Pythia training, install the official v1 CUDA extension in a compatible environment. The adapter uses its original causal kernel and aligns cached block queries with their key positions. The models use FP16 weights for this mode.

```sh
python -m pip install --no-build-isolation flash-attn==1.0.9
python -m speculative.diagnose --device cuda --flash-v1 --output results/flash-verifier.json
python -m speculative --device cuda --dtype float16 --attention flash_attention_v1 \
  --online-stopping --first-confidence-length --greedy-aligned-traces --output results/flash-pythia
```

## Experiment

The draft generates up to *k* greedy tokens using its key-value cache. A single target call scores all proposed positions and the following position. The verifier commits the longest matching prefix and the target's next token. It rewinds both caches to discard entries after the committed prefix. The benchmark checks the full generated token IDs against an independently generated target-only reference. A mismatch aborts timing by default. The Kaggle runner uses `--record-greedy-mismatches` to finish timing and report exact-match counts for each policy.

Training traces record how many of the first *K* draft tokens would be accepted at each position along the target's greedy trajectory. The controllers predict the conditional probability of accepting one more token given that the earlier tokens matched. Multiplying these probabilities gives the survival curve for accepted length. For each feasible *k*, the controller estimates the expected number of tokens emitted as one plus the sum of the first *k* survival probabilities. It chooses the length with the highest estimated emitted tokens per measured round cost.

| Method | How it chooses length |
|---|---|
| Target-only greedy | Generates one target token per round |
| Fixed length | Selects one length by replaying each candidate on training traces using hardware-calibrated round costs |
| Exponential moving average | Rounds the running average of accepted draft tokens, including the matching prefix of rejected drafts. Resets per prompt and initializes from training traces |
| Hidden-state network | Uses the draft model's final normalized hidden state at the last committed token |
| Confidence-only network | Uses the top eight sorted probabilities and normalized entropy, with token identities discarded |
| Distribution-matched random | Draws lengths from the hidden policy's empirical distribution at each remaining-budget cap, measured by replaying its decisions on the test trace |
| Hidden-state network with CUDA overlap | Schedules the controller on a separate stream alongside the first incremental draft forward |

The EMA decay is selected on validation traces for the held-out comparison. The run also includes the proposal's test-tuned EMA and labels it retrospective because its decay uses test labels. The random policy matches the hidden network's length frequencies in expectation. A remaining-budget cap that the hidden policy never reached uses the distribution at the largest observed cap and clamps the draw. Because the EMA only sees draft tokens it actually proposed, a fully accepted block contributes the full proposed length.

## Results

The runner writes these artifacts to `results/pythia`, `results/quick`, or `results/smoke` by default. Use `--output` to select another directory.

- `report.md` reports measured speedups, target calls, draft acceptance, acceptance-length prediction error, and observed versus IID acceptance.
- `metrics.json` contains the full settings and source revisions, calibration timings, baseline selection, length distributions, training losses, and per-repeat results.
- `timings.csv` contains each timed prompt, including wall time, token counts, and exact-match status.
- `controllers.pt` contains both trained networks, feature widths, normalization statistics, and the calibrated cost table.
- `traces/` contains cached labels and greedy continuations. A run reuses them when the model settings and exact prompts match.

Throughput includes prefill, policy overhead, cache management, and synchronized inference. Tokenization, trace collection, training, calibration, and warm-up are outside the timed benchmark. Fixed-length selection and controller decisions use replay and calibrated round costs. Reported throughput comes from executing the decoders end to end. The test report compares prediction quality with a constant IID predictor fit on training data and shows the observed acceptance at each lookahead depth. Synthetic smoke timings are only for checking the workflow.
