# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "torch==2.6.0", "transformers==4.48.2", "tokenizers==0.21.0",
#   "huggingface-hub==0.36.2", "sentencepiece==0.2.0", "numpy==1.26.2",
#   "langid==1.1.6", "fastapi>=0.115,<1", "uvicorn>=0.34,<1",
# ]
# ///
"""Mill playground. Run with uv run playground.py or export the recorded examples."""

import argparse
import base64
import json
from pathlib import Path
from threading import Lock
from time import perf_counter

ROOT = Path(__file__).resolve().parent
UI = ROOT / "playground"
WEIGHTS = ROOT / "weights/toxic_classifier_xlmr_v2/best_model"
REVISION = "1d4023c8f43d5f195c425a40f777627b3970bf36"
THRESHOLDS = json.loads((ROOT / "hf_release/thresholds.json").read_text())["thresholds"]
EXAMPLES = [
    json.loads(line)
    for line in (ROOT / "docs/images/src/predictions.jsonl").read_text().splitlines()
]


def page(live=False):
    """Keep offline and live views identical apart from their input controls."""
    data = {"live": live, "examples": EXAMPLES, "cuts": THRESHOLDS}
    css = (UI / "style.css").read_text()
    font = base64.b64encode((UI / "space-grotesk.woff2").read_bytes()).decode()
    return (
        (UI / "index.html")
        .read_text()
        .replace("/* STYLES */", css.replace("FONT_DATA", font))
        .replace("/* SCRIPT */", (UI / "room.js").read_text())
        .replace("/* DATA */", json.dumps(data).replace("<", r"\u003c"))
        .replace("<!-- LICENSE -->", "<!-- " + (UI / "OFL.txt").read_text() + " -->")
    )


def load_scorer():
    import langid
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from hf_release.modeling_toxic_xlmr import LABEL_NAMES, LANGUAGE_IDS, ToxicCommentModel

    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
        "pytorch_model.bin",
    ):
        if not (WEIGHTS / name).is_file():
            hf_hub_download("Deeptanshuu/mill-screen", name, revision=REVISION, local_dir=WEIGHTS)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    # Let Transformers map the checkpoint from disk without first filling a second
    # copy of the 565M parameters with random weights. Use the local model class.
    model, info = ToxicCommentModel.from_pretrained(
        WEIGHTS, local_files_only=True, output_loading_info=True, weights_only=True
    )
    if any(info.values()):
        raise RuntimeError(f"Mill v2 weights do not match the model: {info}")
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    lock = Lock()

    @torch.inference_mode()
    def score(text, lang="auto"):
        with lock:
            start = perf_counter()
            if lang == "auto":
                lang = langid.classify(text)[0]
            if lang not in LANGUAGE_IDS:
                raise ValueError("Choose one of the seven supported languages for this comment.")

            # Measure before truncating, so the UI can say when only part was scored.
            ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
            tokens = tokenizer.build_inputs_with_special_tokens(ids[:510])
            result = model(
                input_ids=torch.tensor([tokens], device=device),
                attention_mask=torch.ones((1, len(tokens)), device=device, dtype=torch.long),
                lang_ids=torch.tensor([LANGUAGE_IDS[lang]], device=device),
            )
            scores = dict(zip(LABEL_NAMES, result.probabilities[0].tolist(), strict=True))
            return {
                "lang": lang,
                "p": scores,
                "truncated": len(ids) > 510,
                "ms": round((perf_counter() - start) * 1000),
            }

    return score


def create_app(score):
    from fastapi import FastAPI, HTTPException, Response
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel, Field

    class Comment(BaseModel):
        text: str = Field(min_length=1, max_length=4000)
        lang: str = Field(default="auto", max_length=4)

    app = FastAPI(title="Mill", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    def playground():
        return page(live=True)

    @app.post("/score")
    def classify(comment: Comment, response: Response):
        text = comment.text.strip()
        if not text:
            raise HTTPException(422, "Enter a comment first.")
        response.headers["Cache-Control"] = "no-store"
        try:
            return score(text, comment.lang)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path, metavar="FILE", help="Write a standalone HTML demo")
    mode.add_argument(
        "--check", action="store_true", help="Compare live predictions with the README"
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.export:
        args.export.write_text(page(), encoding="utf-8")
        return
    print("Loading Mill v2. The first run downloads about 2.3 GB.", flush=True)
    score = load_scorer()
    if args.check:
        for sample in EXAMPLES:
            scores = score(sample["text"], sample["lang"])["p"]
            labels = {key for key, p in scores.items() if p >= THRESHOLDS[key]}
            delta = max(abs(p - sample["p"][key]) for key, p in scores.items())
            if labels != set(sample["fired"]) or delta > 0.002:
                raise SystemExit(f"Unexpected scores for {sample['lang']} (max difference {delta})")
        print(f"Matched {len(EXAMPLES)} recorded comments and all label decisions.")
        return

    # Resolve lazy model pages and language detection before accepting edits.
    score(EXAMPLES[0]["text"])
    import uvicorn

    uvicorn.run(create_app(score), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
