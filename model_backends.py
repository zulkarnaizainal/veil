"""Hugging Face causal-LM backend used by Veil for GPT-2 Large."""

from pathlib import Path

import numpy as np

GPT2_LARGE_ID = "openai-community/gpt2-large"
GPT2_LARGE_ALIASES = {
    "gpt2-large",
    "openai-community/gpt2-large",
    "https://huggingface.co/openai-community/gpt2-large",
}


def is_gpt2_large(model):
    text = str(model).strip().rstrip("/")
    if text.startswith("https://huggingface.co/"):
        text = text[len("https://huggingface.co/") :]
    name = Path(text).name.lower()
    return text.lower() in GPT2_LARGE_ALIASES or name == "gpt2-large"


def _load_transformers():
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "GPT-2 Large requires the packages in requirements-detector.txt. "
            "Install them with: python -m pip install -r requirements-detector.txt"
        ) from error
    return torch, AutoTokenizer, AutoModelForCausalLM


class HuggingFaceCausalLM:
    """Small llama.cpp-like surface used by the arithmetic encoder and decoder."""

    def __init__(self, model_id, n_ctx, cache_dir=None):
        torch, AutoTokenizer, AutoModelForCausalLM = _load_transformers()
        print(f"Loading Hugging Face model: {model_id}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            cache_dir=cache_dir,
        )
        load_kwargs = {}
        if torch.cuda.is_available():
            load_kwargs["torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            **load_kwargs,
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        model_limit = int(getattr(self.model.config, "n_positions", 0) or 0)
        if model_limit and n_ctx > model_limit:
            raise ValueError(
                f"{model_id} supports at most {model_limit} context tokens; "
                f"the requested context size is {n_ctx}."
            )
        self.n_ctx = n_ctx
        self.torch = torch
        self.eos_token_id = (
            self.tokenizer.eos_token_id
            if self.tokenizer.eos_token_id is not None
            else -1
        )
        self._allowed_token_ids = None
        self.reset()

    def n_vocab(self):
        return int(self.model.config.vocab_size)

    def token_eos(self):
        return self.eos_token_id

    def reset(self):
        self._tokens = []
        self.n_tokens = 0
        self.past = None
        self.last_logits = None
        self.scores = np.zeros((1, self.n_vocab()), dtype=np.float32)

    def tokenize(self, text_bytes, add_bos=False):
        del add_bos
        if isinstance(text_bytes, str):
            text = text_bytes
        else:
            text = text_bytes.decode("utf-8")
        return self.tokenizer.encode(text, add_special_tokens=False)

    def detokenize(self, token_ids):
        text = self.tokenizer.decode(
            list(token_ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        return text.encode("utf-8")

    def eval(self, token_ids):
        ids = [int(token_id) for token_id in token_ids]
        if not ids:
            return
        torch = self.torch
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            output = self.model(
                input_ids=input_ids,
                past_key_values=self.past,
                use_cache=True,
            )
        self.past = output.past_key_values
        self._tokens.extend(ids)
        self.n_tokens = len(self._tokens)
        logits = output.logits[0, -1, :].detach().float().cpu().numpy()
        self.last_logits = logits
        self.scores = logits.reshape(1, -1)

    def ordinary_allowed_token_ids(self):
        if self._allowed_token_ids is not None:
            return self._allowed_token_ids
        blocked = {
            token_id
            for token_id in (
                self.tokenizer.eos_token_id,
                self.tokenizer.bos_token_id,
                self.tokenizer.unk_token_id,
                self.tokenizer.pad_token_id,
            )
            if token_id is not None and token_id >= 0
        }
        allowed = []
        for token_id in range(self.n_vocab()):
            if token_id in blocked:
                continue
            token_text = self.tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if token_text.strip() and not _is_reserved_token_spelling(token_text):
                allowed.append(token_id)
        if len(allowed) < 2:
            raise ValueError("GPT-2 Large has too few ordinary tokens to encode.")
        self._allowed_token_ids = np.asarray(allowed, dtype=np.int64)
        return self._allowed_token_ids

    def create_completion(
        self,
        prompt,
        max_tokens,
        temperature=1.0,
        top_p=0.95,
        top_k=0,
        min_p=0.0,
        repeat_penalty=1.0,
        seed=0,
        echo=False,
    ):
        del min_p, repeat_penalty, echo
        if isinstance(prompt, (list, tuple, np.ndarray)):
            prefix_tokens = [int(token_id) for token_id in prompt]
        elif isinstance(prompt, bytes):
            prefix_tokens = self.tokenize(prompt)
        else:
            prefix_tokens = self.tokenize(str(prompt).encode("utf-8"))

        torch = self.torch
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        rng = np.random.default_rng(int(seed))

        self.reset()
        if prefix_tokens:
            self.eval(prefix_tokens)
        generated = []
        for _ in range(max_tokens):
            if self.last_logits is None:
                break
            token_id = _sample_logits(
                self.last_logits,
                rng,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            generated.append(token_id)
            if token_id == self.eos_token_id:
                break
            self.eval([token_id])
        text = self.detokenize(generated).decode("utf-8", errors="strict")
        return {"choices": [{"text": text}]}


def _is_reserved_token_spelling(token_text):
    lowered = token_text.lower()
    return (
        (token_text.startswith("<") and token_text.endswith(">"))
        or (
            token_text.startswith("[")
            and token_text.endswith("]")
            and any(
                marker in lowered
                for marker in ("multimodal", "image", "audio", "video")
            )
        )
    )


def _sample_logits(logits, rng, temperature=1.0, top_p=0.95, top_k=0):
    values = np.asarray(logits, dtype=np.float64)
    if temperature <= 0:
        return int(np.argmax(values))
    values = values / float(temperature)
    values -= np.max(values)
    probabilities = np.exp(values)
    probabilities /= probabilities.sum()
    order = np.argsort(probabilities)[::-1]
    if top_k and top_k > 0:
        order = order[: int(top_k)]
    sorted_probabilities = probabilities[order]
    if 0 < top_p < 1:
        keep_count = int(np.searchsorted(np.cumsum(sorted_probabilities), top_p, side="left")) + 1
        order = order[:keep_count]
        sorted_probabilities = sorted_probabilities[:keep_count]
    sorted_probabilities = sorted_probabilities / sorted_probabilities.sum()
    return int(rng.choice(order, p=sorted_probabilities))


def load_gpt2_large(n_ctx, cache_dir=None):
    cache = cache_dir or (Path(__file__).resolve().parent / "models" / "gpt2-large")
    cache.mkdir(parents=True, exist_ok=True)
    return HuggingFaceCausalLM(GPT2_LARGE_ID, n_ctx, cache_dir=str(cache))
