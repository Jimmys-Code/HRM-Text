"""Try the HRM-Text-1B model via native Transformers (no FlashAttention 3 needed).

Runs on CPU or any CUDA GPU including Blackwell (sm_120). Loads the published
1B checkpoint from HuggingFace with trust_remote_code and chats with it.

Usage:
    uv run python try_model.py "your prompt"             # auto device (cuda if free, else cpu)
    uv run python try_model.py --cpu "your prompt"        # force CPU
    uv run python try_model.py --gpu "your prompt"        # force CUDA
    uv run python try_model.py --chat                     # interactive loop
    uv run python try_model.py --gpu --max-new 64 ...     # cap generation length

GPU is currently shared with other services. If it OOMs, free some VRAM and
re-run with --gpu, or just use --cpu (slower but always works).
"""
import argparse
import sys
import time

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "sapientinc/HRM-Text-1B"

# Composite condition tokens that select the reasoning/CoT generation style.
CONDITION = "<|quad_end|><|object_ref_end|>"


def pick_device(arg: str) -> str:
    if arg == "cpu":
        return "cpu"
    if arg == "gpu":
        if not torch.cuda.is_available():
            sys.exit("CUDA not available but --gpu was requested.")
        return "cuda"
    # auto: prefer cuda only if it looks like there's room (>3GB free)
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free > 3 * 1024**3:
            return "cuda"
        print(f"[auto] Only {free/1e9:.1f} GB GPU free; falling back to CPU.", flush=True)
    return "cpu"


def build_inputs(tokenizer, model, user_text: str):
    prompt = f"<|im_start|>{CONDITION}{user_text}<|im_end|>"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    # PrefixLM: mark the whole prompt as a bidirectional prefix. Without this
    # the model falls back to pure causal attention and quality drops.
    inputs["token_type_ids"] = torch.ones_like(inputs["input_ids"])
    return inputs


def generate(tokenizer, model, user_text: str, max_new_tokens: int) -> str:
    inputs = build_inputs(tokenizer, model, user_text)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    dt = time.time() - t0
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return f"{text}\n[{len(new_tokens)} tokens in {dt:.1f}s = {len(new_tokens)/dt:.1f} tok/s]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="*", help="prompt text")
    ap.add_argument("--cpu", action="store_const", const="cpu", dest="device")
    ap.add_argument("--gpu", action="store_const", const="gpu", dest="device")
    ap.add_argument("--chat", action="store_true", help="interactive loop")
    ap.add_argument("--max-new", type=int, default=256, help="max new tokens")
    ap.set_defaults(device="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Loading {MODEL_ID} on {device} ({dtype}) ...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=dtype, trust_remote_code=True,
    ).to(device).eval()

    n_params = sum(p.numel() for p in model.parameters())
    extra = ""
    if device == "cuda":
        extra = f", {torch.cuda.memory_allocated()/1e9:.2f} GB VRAM"
    print(f"Loaded {n_params/1e9:.2f}B params on {device}{extra}.\n", flush=True)

    if args.chat:
        print("Interactive chat. Empty line or Ctrl-D to quit.\n")
        while True:
            try:
                user_text = input("you> ").strip()
            except EOFError:
                break
            if not user_text:
                break
            print("hrm> " + generate(tokenizer, model, user_text, args.max_new) + "\n", flush=True)
    else:
        user_text = " ".join(args.prompt) if args.prompt else "Explain why the sky is blue."
        print(f"you> {user_text}")
        print("hrm> " + generate(tokenizer, model, user_text, args.max_new), flush=True)


if __name__ == "__main__":
    main()
