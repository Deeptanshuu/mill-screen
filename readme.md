<div align="center">

<img src="docs/images/banner.png" alt="Mill: a decision model for multilingual toxicity. Two scored examples: a Spanish insult flagged insult, toxic and obscene, and a French thank-you scored non-toxic" width="100%">

<br>
<br>

**One comment in, six independent toxicity probabilities out, in any of seven languages, in a single forward pass.**

**[Run the playground](#run-the-playground)** &nbsp;&nbsp;|&nbsp;&nbsp; **[Model on Hugging Face](https://huggingface.co/Deeptanshuu/mill-screen)** &nbsp;&nbsp;|&nbsp;&nbsp; **[Results](docs/RESULTS.md)** &nbsp;&nbsp;|&nbsp;&nbsp; **[Model card](hf_release/README.md)**

</div>

---

## What you get

**A decision model you call like a function.** Mill reads a comment once and returns a probability for
each of `toxic`, `severe_toxic`, `obscene`, `threat`, `insult` and `identity_hate`. The labels are
independent, so one comment can carry several or none. Each label has its own decision threshold,
tuned on the validation split. It covers English, Russian, Turkish, Spanish, French, Italian and
Portuguese, on XLM-RoBERTa-large with a language-conditioned attention block on top.

## Run the playground

With [uv](https://docs.astral.sh/uv/) installed, run these commands from a terminal.

```sh
git clone https://github.com/Deeptanshuu/mill-screen.git
cd mill-screen
uv run playground.py
```

Open [127.0.0.1:8765](http://127.0.0.1:8765) once the model loads. The first run downloads
about 2.3 GB of model files. Later runs reuse the files in `weights/toxic_classifier_xlmr_v2/best_model`.
The playground runs on your computer and scores each edit after you pause typing. For short
comments, pick a language if automatic detection gets it wrong.

<img src="docs/images/playground.png" alt="Mill flags a Spanish comment for toxicity, obscenity and insult. The other three scores stay below their white threshold markers." width="100%">

**Try the English example about knowing where someone lives.** Only the threat label fires.
Choose **Thresholds**, then move the threat line above 58.8%. The flag disappears while the
score stays put. **Reset all** restores the published thresholds. These changes stay in the
browser tab. **Copy** exports scores, thresholds and labels as JSON without the comment.

| From the repo root | What it does |
|---|---|
| `uv run playground.py --check` | Scores the eight [recorded examples](docs/images/src/predictions.jsonl) and checks every label decision against v2 |
| `uv run --no-project python playground.py --export mill.html` | Writes a standalone file with the recorded examples and threshold controls. No model download or live input |

The [loader](playground.py#L44) uses the local model class and the [published thresholds](hf_release/thresholds.json).
The [scoring endpoint](playground.py#L120) accepts up to 4,000 characters. The interface tells you
when the model sees only the first 510 text tokens plus two special tokens.

> Mill can flag neutral comments that mention identity. [Read the bias study](experiments/identity_bias.md) before using scores for moderation.

## Use it from Python

```python
import json, torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

REPO = "Deeptanshuu/mill-screen"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

# 1. Load the model, its tokenizer and the per-label thresholds
model = AutoModel.from_pretrained(REPO, trust_remote_code=True).eval()
tokenizer = AutoTokenizer.from_pretrained(REPO)
thresholds = json.load(open(hf_hub_download(REPO, "thresholds.json")))["thresholds"]

# 2. Score a comment. lang_ids: en 0, ru 1, tr 2, es 3, fr 4, it 5, pt 6
text = "Eres un completo idiota y nadie te quiere."
inputs = tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
with torch.no_grad():
    probs = model(**inputs, lang_ids=torch.tensor([3]))["probabilities"][0]

# 3. A label fires when its probability reaches its threshold
for label, p in zip(LABELS, probs.tolist()):
    print(f"{label:14} {p:.2f}  {'yes' if p >= thresholds[label] else 'no'}")
```

```
toxic          0.99  yes
severe_toxic   0.07  no
obscene        0.84  yes
threat         0.03  no
insult         0.99  yes
identity_hate  0.05  no
```

| Detail | What to know |
|---|---|
| `lang_ids` | One integer per row. Leave it out and every row is scored as English; the [ablation](experiments/ablation_language_conditioning.md) found no measurable cost to that |
| Thresholds | Do not use 0.5. `thresholds.json` has one cut per class, 0.47 to 0.56 |
| `trust_remote_code` | Runs `modeling_toxic_xlmr.py` from the model repo |
| Many comments | [`hf_release/inference_example.py`](hf_release/inference_example.py) scores a batch with mixed languages |

## Results

Held-out `test` split, per-class thresholds tuned on `val`. Source: [docs/RESULTS.md](docs/RESULTS.md).

| Metric | Mill v2 | v1 (2025) |
|---|---|---|
| AUC, macro | **0.9852** | 0.9147 |
| F1, macro | **0.8814** | 0.6036 |
| F1, weighted | **0.9332** | 0.7732 |
| Exact match | **0.8772** | 0.6194 |

**Against public models**, on the same test rows, each used as published. Source:
[experiments/baselines.md](experiments/baselines.md).

| Model | Size | `toxic` AUC | Comments/s | Latency |
|---|---|---|---|---|
| **Mill** | 565M | **0.9921** | 871 | 11.8 ms |
| Detoxify multilingual | 278M | 0.9692 | 2,424 | 6.2 ms |
| textdetox XLM-R large | 560M | 0.9327 | 896 | 11.0 ms |
| citizenlab mDistilBERT | 135M | 0.8513 | 3,700 | 2.9 ms |
| toxic-bert (English only) | 110M | 0.9797 (Mill 0.9797) | 1,362 | 5.5 ms |

<table>
<tr>
<td width="50%"><img src="docs/images/baseline_auc.png" alt="Ranking mistakes per 100 pairs: Mill 0.8, Detoxify multilingual 3.1, textdetox XLM-R large 6.7, citizenlab mDistilBERT 14.9" width="100%"></td>
<td width="50%"><img src="docs/images/baseline_speed.png" alt="Throughput in comments per second for Mill and the four baselines" width="100%"></td>
</tr>
</table>

Mill is the most accurate, at the speed of other XLM-R-large models (a third of Detoxify's
throughput). 89% of English test rows are in Jigsaw data the Detoxify models trained on; removing
them keeps every gap. Mill trained on this test set's distribution; the baselines did not.

> **Known bias.** Short, benign self-descriptions that name an identity are over-flagged as toxic.
> Read [experiments/identity_bias.md](experiments/identity_bias.md) before deploying.

## Streamlit and training setup

```bash
git clone https://github.com/Deeptanshuu/mill-screen.git
cd mill-screen
uv sync --all-extras
```

Weights are not committed. Pull the v2 checkpoint from Hugging Face into the path the demo and
evaluation expect:

```bash
uv run huggingface-cli download Deeptanshuu/mill-screen pytorch_model.bin --local-dir weights/toxic_classifier_xlmr_v2/best_model
```

Start the original Streamlit demo and open [localhost:8501](http://localhost:8501).

```bash
uv run streamlit run streamlit_app.py
```

It runs on CPU (about half a second per comment) or on a GPU if one is visible.

## Train and evaluate

| Task | Command |
|---|---|
| Train, foreground | `uv run python -m model.train` |
| Train in tmux, with TensorBoard on `:6006` | `GPUS=1 scripts/train_tmux.sh` |
| Evaluate on `test` | `uv run python -m model.evaluation.evaluate` |
| Ablation control run | `TOXIC_DISABLE_LANG_CONDITIONING=1 uv run python -m model.train` |
| Training dashboard on `:8502` | `scripts/monitor.sh` |
| Lint | `uv run ruff check .` |

The training config is `model/training_config.py`. Full notes, including the tmux layout and every
evaluation flag: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## How it works

<img src="docs/images/architecture.png" alt="Block diagram of Mill. A comment is tokenised into input_ids and attention_mask. XLM-RoBERTa-large (frozen embedding, 24 trained layers) gives hidden states of shape B, S, 1024. In the head, q, k and v projections give content scores; a language bias from lang_ids through lang_embed and lang_proj is added to them; then padding mask, softmax, weighted sum with v and post_attention. The CLS row goes through a 1024 to 512 to 6 classifier and six independent sigmoids" width="100%">

XLM-RoBERTa-large encodes the comment. One extra attention block adds a per-language bias to the
attention scores, which varies along the key axis so softmax cannot cancel it
(`model/language_aware_transformer.py:247-255`). A small head on the `[CLS]` position gives six
logits, each through its own sigmoid, so the labels never compete. Training uses a weighted focal
loss to lift the rare classes.

| Doc | Covers |
|---|---|
| [Model](docs/MODEL.md) | Architecture, the language bias and why its shape matters, loss, freezing |
| [Results](docs/RESULTS.md) | Per-class and per-language metrics, ablation, caveats |
| [Data](docs/DATA.md) | Provenance, augmentation, splits, leakage checks |
| [Development](docs/DEVELOPMENT.md) | Environment, monitoring, demos |
| [Known issues](docs/KNOWN_ISSUES.md) | Every audited bug, fixed or open |

```
model/          model, training loop, sampler, collator, inference, evaluation
dataset/        raw, processed and split CSVs
augmentation/   synthetic generation for rare classes
analysis/       class weights, curves, language distribution
utils/          dataset build, split, dedup, leakage check
hf_release/     Hugging Face model card and loading code
streamlit_app.py  demo   ·   app.py  Gradio demo   ·   monitor_app.py  training dashboard
```

## Acknowledgements

Base model: [XLM-RoBERTa](https://huggingface.co/xlm-roberta-large) (Conneau et al., 2020).
Label schema and English data: Jigsaw / Conversation AI Toxic Comment Classification.
Synthetic augmentation: Mistral-7B-Instruct-v0.3.

## License

[Apache 2.0](LICENSE)
