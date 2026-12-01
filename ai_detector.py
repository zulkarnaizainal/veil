import gc
import json
import re
from pathlib import Path

HUGGINGFACE_REPOSITORY = "Lukkinen/ai-text-detector"
HUGGINGFACE_REVISION = "907bd83ee697a8f94b4299057b4c9c5d90e26349"
HUGGINGFACE_MEMBERS = (
    "deberta-base-v2",
    "deberta-base-v3",
    "deberta-base-rev2",
)
HUGGINGFACE_MAX_LENGTH = 384
HUGGINGFACE_BATCH_SIZE = 4
MIN_PARAGRAPH_WORDS = 40


def _load_huggingface_dependencies():
    try:
        import torch
        import torch.nn as nn
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel
    except ImportError as error:
        raise RuntimeError(
            "The Lukkinen detector requires the optional packages in "
            "requirements-detector.txt. Install them with: "
            "python -m pip install -r requirements-detector.txt"
        ) from error

    class MeanPoolClassifier(PreTrainedModel):
        config_class = AutoConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, 1)
            self.post_init()

        def forward(self, input_ids, attention_mask=None):
            hidden = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )[0]
            mask = attention_mask.unsqueeze(-1).expand(hidden.size()).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            return self.classifier(pooled)

    return torch, AutoTokenizer, MeanPoolClassifier, snapshot_download


def _huggingface_paragraphs(text):
    paragraphs = [
        " ".join(paragraph.split())
        for paragraph in re.split(r"\n\s*\n", text.strip())
        if paragraph.strip()
    ]
    eligible = [
        paragraph
        for paragraph in paragraphs
        if len(paragraph.split()) >= MIN_PARAGRAPH_WORDS
        and sum(character.isalpha() for character in paragraph)
        / max(1, len(paragraph))
        >= 0.75
    ]
    if not eligible:
        raise ValueError(
            "Enter at least one English prose paragraph with 40 or more words "
            "to use the Lukkinen academic-text detector."
        )
    return eligible, len(paragraphs) - len(eligible)


def analyze_text(text, progress=None):
    text = text.strip()
    if not text:
        raise ValueError("Enter text to analyze.")
    paragraphs, skipped_paragraphs = _huggingface_paragraphs(text)
    torch, AutoTokenizer, Model, snapshot_download = (
        _load_huggingface_dependencies()
    )
    if progress:
        progress(
            "Downloading or loading the Lukkinen ensemble "
            "(three models, about 2.2 GB total on first use)…"
        )
    snapshot_path = Path(
        snapshot_download(
            repo_id=HUGGINGFACE_REPOSITORY,
            revision=HUGGINGFACE_REVISION,
            allow_patterns=[
                "model.json",
                *(f"{member}/*" for member in HUGGINGFACE_MEMBERS),
            ],
        )
    )
    try:
        model_metadata = json.loads(
            (snapshot_path / "model.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not read the Lukkinen ensemble metadata in {snapshot_path}."
        ) from error
    members = model_metadata.get("members")
    if model_metadata.get("type") != "or" or not isinstance(members, list):
        raise ValueError("The downloaded Lukkinen model metadata is not an OR ensemble.")
    members_by_name = {
        member.get("model"): member
        for member in members
        if isinstance(member, dict)
    }
    if any(name not in members_by_name for name in HUGGINGFACE_MEMBERS):
        raise ValueError("The downloaded Lukkinen ensemble is missing a model member.")

    tokenizer = AutoTokenizer.from_pretrained(
        snapshot_path / HUGGINGFACE_MEMBERS[0],
        local_files_only=True,
    )
    tokenized = tokenizer(
        paragraphs,
        truncation=True,
        max_length=HUGGINGFACE_MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )
    token_counts = [
        len(tokenizer(paragraph, add_special_tokens=True)["input_ids"])
        for paragraph in paragraphs
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_scores = []
    try:
        for member_name in HUGGINGFACE_MEMBERS:
            member_path = snapshot_path / member_name
            member_thresholds = members_by_name[member_name]
            try:
                ai_threshold = float(member_thresholds["thr_ai"])
                uncertain_threshold = float(member_thresholds["thr_uncertain"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid thresholds for Lukkinen ensemble member {member_name}."
                ) from error
            if ai_threshold <= uncertain_threshold:
                raise ValueError(
                    f"Invalid threshold order for Lukkinen ensemble member {member_name}."
                )
            if progress:
                progress(f"Scoring text with {member_name}…")
            model = Model.from_pretrained(
                member_path,
                local_files_only=True,
            )
            model.to(device)
            model.eval()
            scores = []
            with torch.inference_mode():
                for start in range(0, len(paragraphs), HUGGINGFACE_BATCH_SIZE):
                    end = start + HUGGINGFACE_BATCH_SIZE
                    inputs = {
                        key: value[start:end].to(device)
                        for key, value in tokenized.items()
                    }
                    scores.extend(
                        model(
                            input_ids=inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                        )
                        .float()
                        .view(-1)
                        .cpu()
                        .tolist()
                    )
            model_scores.append(
                {
                    "name": member_name,
                    "ai_threshold": ai_threshold,
                    "uncertain_threshold": uncertain_threshold,
                    "logits": scores,
                }
            )
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()

    chunks = []
    token_offset = 0
    for index, (paragraph, token_count) in enumerate(
        zip(paragraphs, token_counts),
        start=1,
    ):
        member_scores = [
            (
                member["logits"][index - 1] - member["uncertain_threshold"]
            )
            / (member["ai_threshold"] - member["uncertain_threshold"])
            for member in model_scores
        ]
        score = max(member_scores)
        label = (
            "AI-generated"
            if score >= 1.0
            else "Uncertain"
            if score >= 0.0
            else "Human-written"
        )
        chunks.append(
            {
                "index": index,
                "start_token": token_offset + 1,
                "end_token": token_offset + token_count,
                "score": float(score),
                "label": label,
                "excerpt": paragraph[:180],
            }
        )
        token_offset += token_count

    ai_paragraphs = sum(chunk["label"] == "AI-generated" for chunk in chunks)
    paragraph_count = len(chunks)
    if (
        (ai_paragraphs >= 3 and ai_paragraphs / paragraph_count >= 0.30)
        or (
            paragraph_count < 5
            and ai_paragraphs / paragraph_count >= 0.5
        )
    ):
        overall_label = "Likely AI-generated"
    elif (
        (ai_paragraphs >= 3 and ai_paragraphs / paragraph_count >= 0.15)
        or (paragraph_count < 5 and ai_paragraphs >= 1)
    ):
        overall_label = "Mixed: parts likely AI-generated"
    elif ai_paragraphs:
        overall_label = (
            "Likely human (isolated flagged paragraphs, inconclusive)"
        )
    else:
        overall_label = "Likely human"
    return {
        "backend": "lukkinen",
        "label": overall_label,
        "score": max(chunk["score"] for chunk in chunks),
        "score_mode": "threshold_ratio",
        "token_count": token_offset,
        "chunks": chunks,
        "skipped_paragraphs": skipped_paragraphs,
        "device": str(device),
    }
