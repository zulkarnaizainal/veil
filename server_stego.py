import argparse
import json
from pathlib import Path

import numpy as np

from model_backends import GPT2_LARGE_ID, is_gpt2_large, load_gpt2_large

DEFAULT_MODEL = (
    Path(__file__).resolve().parent / "models" / "humanizer-12b-Q8_0.gguf"
)
DEFAULT_Q4_MODEL = (
    Path(__file__).resolve().parent / "models" / "humanizer-12b-Q4_K_M.gguf"
)
DEFAULT_PROMPT_FORMAT = Path(__file__).resolve().parent / "humanizer_prompt_format.json"
DEFAULT_PROMPT = (
    "Washington's military career was interrupted in 1776 when he was "
    "called to serve as a delegate to the Continental Congress. In this "
    "capacity, he played a crucial role in the adoption of the "
    "Declaration of Independence. During the Revolutionary War, "
    "Washington faced numerous challenges, including a lack of resources, "
    "a disunited army, and the constant threat of mutiny. Despite these "
    "difficulties, he led his forces to victory."
)
ARITHMETIC_TOTAL = 1 << 20
ARITHMETIC_PRECISION = 32
HUMANIZER_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 0,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
}


def _prepare_prompt(draft, model, prompt_format=DEFAULT_PROMPT_FORMAT):
    """Humanizer uses a rewrite template; GPT-2 Large continues the draft as-is."""
    if is_gpt2_large(model):
        return draft.strip()
    return _format_humanizer_prompt(draft, prompt_format)


def _format_humanizer_prompt(draft, prompt_format=DEFAULT_PROMPT_FORMAT):
    format_path = Path(prompt_format)
    try:
        format_data = json.loads(format_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Humanizer prompt format not found: {format_path}"
        ) from error
    if not isinstance(format_data, dict):
        raise ValueError(
            f"Invalid Humanizer prompt format in {format_path}; expected a JSON object."
        )
    instruction = format_data.get("instr")
    separator = format_data.get("sep")
    if not isinstance(instruction, str) or not isinstance(separator, str):
        raise ValueError(
            f"Invalid Humanizer prompt format in {format_path}; expected string "
            "'instr' and 'sep' fields."
        )
    prefix = f"{instruction}\n\n" if instruction else ""
    return f"{prefix}{draft.strip()}{separator}"


def _load_local_model(model, n_gpu_layers, n_ctx):
    if is_gpt2_large(model):
        print("GPT-2 Large does not use GGUF GPU-layer offload; loading with Transformers.")
        return load_gpt2_large(n_ctx)

    try:
        from llama_cpp import Llama, llama_cpp
    except ImportError as error:
        raise RuntimeError(
            "This mode requires llama-cpp-python in the active Python environment."
        ) from error

    model_path = Path(model)
    if not model_path.is_file():
        raise FileNotFoundError(f"GGUF model file not found: {model_path}")
    gpu_offload_supported = llama_cpp.llama_supports_gpu_offload()
    if n_gpu_layers > 0 and not gpu_offload_supported:
        print(
            "WARNING: this llama-cpp-python build has no GPU offload support. "
            f"--gpu-layers {n_gpu_layers} will run on the CPU. Reinstall "
            "llama-cpp-python with CUDA support to use the NVIDIA GPU."
        )
    elif n_gpu_layers > 0:
        print(f"GPU offload is supported; requesting {n_gpu_layers} layers.")
    return Llama(
        model_path=str(model_path),
        n_gpu_layers=n_gpu_layers,
        n_ctx=n_ctx,
        logits_all=True,
        verbose=False,
    )


def _last_token_logits(llm):
    """Return logits for the most recently evaluated token."""
    last_logits = getattr(llm, "last_logits", None)
    if last_logits is not None:
        return last_logits
    if llm.n_tokens <= 0:
        raise ValueError("The model has no evaluated tokens to sample from.")
    return llm.scores[llm.n_tokens - 1]


def _frame_message(message_bytes):
    framed = bytearray()
    for value in message_bytes:
        if value == 0xFF:
            framed.extend((0xFF, 0x00))
        else:
            framed.append(value)
    framed.extend((0xFF, 0xFF))
    return framed


def _bytes_to_bits(data):
    return [
        (value >> bit_position) & 1
        for value in data
        for bit_position in range(7, -1, -1)
    ]


def _symbol_cumulative(logits, allowed_token_ids):
    """Apply Humanizer top-p sampling and quantize the result for arithmetic coding."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1 or not np.all(np.isfinite(logits)):
        raise ValueError("Model logits must be a finite one-dimensional array.")

    allowed_token_ids = np.asarray(allowed_token_ids, dtype=np.int64)
    allowed_token_ids = allowed_token_ids[
        (allowed_token_ids >= 0) & (allowed_token_ids < len(logits))
    ]
    if allowed_token_ids.size < 2:
        raise ValueError("At least two ordinary model tokens are required.")

    allowed_logits = logits[allowed_token_ids]
    shifted_logits = allowed_logits - np.max(allowed_logits)
    probabilities = np.exp(shifted_logits)
    probabilities /= probabilities.sum()
    descending_positions = np.argsort(probabilities)[::-1]
    descending = allowed_token_ids[descending_positions]
    sorted_probabilities = probabilities[descending_positions]
    sorted_cumulative = np.cumsum(sorted_probabilities)
    keep_count = int(
        np.searchsorted(sorted_cumulative, HUMANIZER_SAMPLING["top_p"], side="left")
    ) + 1
    retained_ids = descending[:keep_count]
    retained_probabilities = sorted_probabilities[:keep_count]
    retained_probabilities /= retained_probabilities.sum()

    weights = np.zeros(len(logits), dtype=np.int64)
    retained_weights = np.floor(
        retained_probabilities * ARITHMETIC_TOTAL
    ).astype(np.int64)
    retained_weights[retained_weights == 0] = 1
    weights[retained_ids] = retained_weights
    difference = ARITHMETIC_TOTAL - int(weights.sum())
    largest = int(retained_ids[0])
    if difference >= 0:
        weights[largest] += difference
    else:
        excess = -difference
        for index in np.argsort(weights)[::-1]:
            removable = max(0, int(weights[index]) - 1)
            reduction = min(excess, removable)
            weights[index] -= reduction
            excess -= reduction
            if excess == 0:
                break
        if excess:
            raise ValueError("Could not quantize top-p token probabilities.")

    cumulative = np.empty(len(weights) + 1, dtype=np.int64)
    cumulative[0] = 0
    np.cumsum(weights, out=cumulative[1:])
    if cumulative[-1] != ARITHMETIC_TOTAL:
        raise ValueError("Quantized token probabilities do not sum to the total.")
    return cumulative


def _ordinary_allowed_token_ids(llm):
    """Return ordinary printable text tokens, excluding control/reserved IDs."""
    if hasattr(llm, "ordinary_allowed_token_ids"):
        return llm.ordinary_allowed_token_ids()
    from llama_cpp import llama_cpp

    normal_attr = llama_cpp.LLAMA_TOKEN_ATTR_NORMAL

    def ordinary_token_ids():
        for token_id in range(llm.n_vocab()):
            if not llm._model.token_get_attr(token_id) & normal_attr:
                continue
            token_text = llm._model.token_get_text(token_id)
            if token_text.strip() and not _is_reserved_token_spelling(token_text):
                yield token_id

    return np.fromiter(
        ordinary_token_ids(),
        dtype=np.int64,
    )


def _is_reserved_token_spelling(token_text):
    """Identify visible spellings used for reserved or multimodal tokens."""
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


def _apply_arithmetic_symbol(low, high, cumulative, token_id):
    interval = high - low + 1
    previous_low = low
    low = previous_low + interval * int(cumulative[token_id]) // ARITHMETIC_TOTAL
    high = (
        previous_low
        + interval * int(cumulative[token_id + 1]) // ARITHMETIC_TOTAL
        - 1
    )
    if high < low:
        raise ValueError("Selected token has an empty arithmetic interval.")
    return low, high


def _read_framed_bytes(bits):
    decoded = bytearray()
    escaped = False
    complete_bits = len(bits) - (len(bits) % 8)
    for offset in range(0, complete_bits, 8):
        value = 0
        for bit in bits[offset : offset + 8]:
            value = (value << 1) | bit
        if escaped:
            if value == 0:
                decoded.append(0xFF)
                escaped = False
            elif value == 0xFF:
                return decoded.decode("utf-8")
            else:
                raise ValueError("Invalid arithmetic end-marker escape.")
        elif value == 0xFF:
            escaped = True
        else:
            decoded.append(value)
    return None


def _arithmetic_encode_message(
    prompt, message, model, n_gpu_layers, n_ctx, prompt_format=DEFAULT_PROMPT_FORMAT
):
    """Map message bits to model tokens using arithmetic coding."""
    llm = _load_local_model(model, n_gpu_layers, n_ctx)
    model_prompt = _prepare_prompt(prompt, model, prompt_format)
    message_bits = _bytes_to_bits(_frame_message(message.encode("utf-8")))
    source_bits = message_bits + [1] + [0] * ARITHMETIC_PRECISION
    bit_position = 0

    def next_source_bit():
        nonlocal bit_position
        bit = source_bits[bit_position] if bit_position < len(source_bits) else 0
        bit_position += 1
        return bit

    top = 1 << ARITHMETIC_PRECISION
    half = top >> 1
    quarter = half >> 1
    three_quarters = quarter * 3
    low, high, code = 0, top - 1, 0
    for _ in range(ARITHMETIC_PRECISION):
        code = (code << 1) | next_source_bit()

    prompt_tokens = llm.tokenize(model_prompt.encode("utf-8"))
    if len(prompt_tokens) >= n_ctx:
        raise ValueError("Prompt fills the model context; no room to encode.")
    llm.reset()
    llm.eval(prompt_tokens)
    allowed_token_ids = _ordinary_allowed_token_ids(llm)
    generated_tokens = []
    emitted_bits = []
    pending_bits = 0
    max_steps = n_ctx - len(prompt_tokens)

    print(f"Arithmetic encoding {len(message.encode('utf-8'))} message bytes...")
    for _ in range(max_steps):
        cumulative = _symbol_cumulative(
            _last_token_logits(llm), allowed_token_ids
        )
        scaled_value = ((code - low + 1) * ARITHMETIC_TOTAL - 1) // (high - low + 1)
        token_id = int(np.searchsorted(cumulative[1:], scaled_value, side="right"))
        if token_id >= len(cumulative) - 1:
            token_id = len(cumulative) - 2
        low, high = _apply_arithmetic_symbol(low, high, cumulative, token_id)
        generated_tokens.append(token_id)

        while True:
            if high < half:
                emitted_bits.append(0)
                emitted_bits.extend([1] * pending_bits)
                pending_bits = 0
                low *= 2
                high = high * 2 + 1
                code = code * 2 + next_source_bit()
            elif low >= half:
                emitted_bits.append(1)
                emitted_bits.extend([0] * pending_bits)
                pending_bits = 0
                low = (low - half) * 2
                high = (high - half) * 2 + 1
                code = (code - half) * 2 + next_source_bit()
            elif low >= quarter and high < three_quarters:
                pending_bits += 1
                low = (low - quarter) * 2
                high = (high - quarter) * 2 + 1
                code = (code - quarter) * 2 + next_source_bit()
            else:
                break

        if _read_framed_bytes(emitted_bits) is not None:
            body = llm.detokenize(generated_tokens).decode(
                "utf-8", errors="strict"
            )
            return body, llm
        llm.eval([token_id])

    raise RuntimeError(
        "Could not encode the end marker before the model context filled. "
        "Increase --context-size or use a shorter message."
    )


def _arithmetic_decode_message(
    prompt,
    cover_text,
    model,
    n_gpu_layers,
    n_ctx,
    prompt_format=DEFAULT_PROMPT_FORMAT,
):
    """Recover message bits from model tokens using arithmetic encoding."""
    llm = _load_local_model(model, n_gpu_layers, n_ctx)
    model_prompt = _prepare_prompt(prompt, model, prompt_format)
    prompt_tokens, cover_tokens, generated_tokens = _tokenize_cover(
        llm, model_prompt, cover_text, model
    )
    if len(cover_tokens) > n_ctx:
        raise ValueError("Cover text exceeds the configured model context.")
    allowed_token_ids = _ordinary_allowed_token_ids(llm)

    llm.reset()
    llm.eval(prompt_tokens)
    top = 1 << ARITHMETIC_PRECISION
    half = top >> 1
    quarter = half >> 1
    three_quarters = quarter * 3
    low, high = 0, top - 1
    pending_bits = 0
    decoded_bits = []

    for token_id in generated_tokens:
        cumulative = _symbol_cumulative(
            _last_token_logits(llm), allowed_token_ids
        )
        if token_id >= len(cumulative) - 1:
            raise ValueError("Cover contains a token outside this model vocabulary.")
        low, high = _apply_arithmetic_symbol(low, high, cumulative, token_id)

        while True:
            if high < half:
                decoded_bits.append(0)
                decoded_bits.extend([1] * pending_bits)
                pending_bits = 0
                low *= 2
                high = high * 2 + 1
            elif low >= half:
                decoded_bits.append(1)
                decoded_bits.extend([0] * pending_bits)
                pending_bits = 0
                low = (low - half) * 2
                high = (high - half) * 2 + 1
            elif low >= quarter and high < three_quarters:
                pending_bits += 1
                low = (low - quarter) * 2
                high = (high - quarter) * 2 + 1
            else:
                break

        message = _read_framed_bytes(decoded_bits)
        if message is not None:
            return message
        llm.eval([token_id])

    raise ValueError(
        "No end marker was found. Use the same model, prompt, and context settings "
        "with an unmodified cover generated by Veil."
    )


def _tokenize_cover(llm, model_prompt, cover_text, model):
    prompt_tokens = llm.tokenize(model_prompt.encode("utf-8"))
    cover_tokens = llm.tokenize((model_prompt + cover_text).encode("utf-8"))
    if cover_tokens[: len(prompt_tokens)] != prompt_tokens:
        if is_gpt2_large(model):
            generated_tokens = llm.tokenize(cover_text.encode("utf-8"))
            cover_tokens = prompt_tokens + generated_tokens
        else:
            raise ValueError(
                "The prompt tokenization is not a prefix of the cover tokenization; "
                "the cover may have been edited or token boundaries changed."
            )
    else:
        generated_tokens = cover_tokens[len(prompt_tokens) :]
    return prompt_tokens, cover_tokens, generated_tokens


def continue_cover_text(
    llm, text, max_tokens, seed=0, n_ctx=1024, context_prefix=""
):
    """Append ordinary local-model continuation after the hidden end marker."""
    if max_tokens < 0:
        raise ValueError("continuation token count must be non-negative.")
    if max_tokens == 0:
        return text
    if n_ctx <= 1:
        raise ValueError("context size must be greater than one to continue text.")

    requested_tokens = min(max_tokens, n_ctx - 1)
    prompt_budget = n_ctx - requested_tokens
    model_context = llm.tokenize((context_prefix + text).encode("utf-8"))
    if len(model_context) > prompt_budget:
        model_context = model_context[-prompt_budget:]
    if not model_context:
        raise ValueError("No prompt tokens remain available for continuation.")

    response = llm.create_completion(
        prompt=model_context,
        max_tokens=requested_tokens,
        **HUMANIZER_SAMPLING,
        seed=seed,
        echo=False,
    )
    continuation = response["choices"][0]["text"]
    return text + continuation


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Encode or decode text with a local GGUF model or GPT-2 Large "
            f"({GPT2_LARGE_ID})."
        )
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    encode_parser = subparsers.add_parser(
        "encode", help="encode using a local GGUF or GPT-2 Large"
    )
    encode_parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="source draft for Humanizer to rewrite; this is not a continuation prefix",
    )
    encode_parser.add_argument("--message", required=True)
    encode_parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help=(
            "GGUF file path, or gpt2-large / openai-community/gpt2-large for the "
            "Hugging Face GPT-2 Large checkpoint"
        ),
    )
    encode_parser.add_argument(
        "--gpu-layers",
        type=int,
        default=5,
        help="number of model layers to offload when the installed backend supports GPU",
    )
    encode_parser.add_argument(
        "--context-size",
        type=int,
        default=1024,
        help="context window for model tokenization and generation",
    )
    encode_parser.add_argument("--prompt-format", type=Path, default=DEFAULT_PROMPT_FORMAT)
    encode_parser.add_argument("--seed", type=int, default=0)
    encode_parser.add_argument(
        "--continuation-tokens",
        type=int,
        default=20,
        help="extra sampled text after the hidden message (0 stops at its end marker)",
    )
    encode_parser.add_argument("--output", type=Path, required=True)

    decode_parser = subparsers.add_parser(
        "decode", help="decode a cover using the same model and prompt settings"
    )
    decode_parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="same source draft used when encoding",
    )
    decode_parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="same GGUF path or gpt2-large id used when encoding",
    )
    decode_parser.add_argument(
        "--gpu-layers",
        type=int,
        default=5,
        help="number of model layers to offload when the installed backend supports GPU",
    )
    decode_parser.add_argument(
        "--context-size",
        type=int,
        default=1024,
        help="must match the context size used during arithmetic encoding",
    )
    decode_parser.add_argument("--prompt-format", type=Path, default=DEFAULT_PROMPT_FORMAT)
    cover_source = decode_parser.add_mutually_exclusive_group(required=True)
    cover_source.add_argument("--cover-file", type=Path)
    cover_source.add_argument("--cover-text")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.mode == "encode":
        encoded_text, local_model = _arithmetic_encode_message(
            args.prompt,
            args.message,
            args.model,
            args.gpu_layers,
            args.context_size,
            args.prompt_format,
        )
        context_prefix = _prepare_prompt(args.prompt, args.model, args.prompt_format)
        cover_text = continue_cover_text(
            local_model,
            encoded_text,
            args.continuation_tokens,
            seed=args.seed,
            n_ctx=args.context_size,
            context_prefix=context_prefix,
        )
        args.output.write_text(cover_text, encoding="utf-8")
        print(f"Cover text saved to {args.output}")
        print("\n--- GENERATED COVER TEXT ---")
        print(cover_text)
    else:
        text = (
            args.cover_file.read_text(encoding="utf-8")
            if args.cover_file
            else args.cover_text
        )
        message = _arithmetic_decode_message(
            args.prompt,
            text,
            args.model,
            args.gpu_layers,
            args.context_size,
            args.prompt_format,
        )
        print(f"Decoded message: {message}")
