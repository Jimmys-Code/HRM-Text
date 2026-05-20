"""Needle-in-a-haystack + reasoning test for HRM-Text-1B.

Context window is only 4096 tokens, so this is a small-scale NIAH: ~3 short
stories (~2500-3000 tokens) with two planted needles:

  - DIRECT needle:    an explicit fact stated plainly, buried mid-haystack.
  - REASONING needle: requires connecting two separated clues, not retrieval.

We probe the model three ways against the same haystack:
  1. summarize the stories
  2. answer the direct-retrieval question
  3. answer the reasoning question

Usage:
    uv run python niah_test.py --gpu          # needs ~5GB free VRAM
    uv run python niah_test.py --cpu          # works but ~0.2 tok/s, very slow
    uv run python niah_test.py --gpu --tokens # just print the token budget and exit
"""
import argparse
import sys
import time

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "sapientinc/HRM-Text-1B"
CONDITION = "<|quad_end|><|object_ref_end|>"
MAX_CTX = 4096

# --- The haystack: three short stories. Needles are marked in comments. ---
STORY_1 = """\
The lighthouse at Calder Point had stood empty for nineteen years before Mara \
took the keeper's job. She arrived in late autumn, when the gulls had already \
gone south and the cliffs were slick with the first frosts. The previous keeper, \
an old man named Esten, had left behind a logbook, a chipped enamel mug, and a \
drawer full of brass fittings that no longer matched anything in the building.

Mara's days settled into a rhythm. Each morning she climbed the hundred and \
forty steps to trim the wick and polish the great lens. Each evening she lit the \
lamp at dusk and watched its beam sweep the black water. She kept the logbook \
faithfully, noting the weather, the passing ships, and the strange green flashes \
she sometimes saw far out past the shoals.
[NEEDLE-DIRECT] On the third night of December, a freighter called the Orsova \
ran aground on the shoals and Mara rowed out alone to pull two sailors from the \
freezing surf.
She never wrote down what the sailors told her, but after that night she began \
leaving a second lamp burning in the eastern window, every night, without fail.\
"""

STORY_2 = """\
Far inland, in a town that had never seen the sea, a clockmaker named Holt \
repaired the timepieces of people who distrusted him. He was precise to the \
point of cruelty with himself, sleeping four hours a night and eating the same \
meal each day. His shop smelled of oil and old brass, and the walls ticked with \
forty-one clocks, none of which ever agreed on the time.

Holt had one apprentice, a quiet girl named Wren, who could hear when a \
mainspring was about to fail days before it broke. She never explained how. Holt \
pretended not to believe her, but he always checked the clocks she pointed to, \
and she was always right. \
[NEEDLE-REASON-A] Wren had grown up on the coast, the daughter of a sailor who \
was lost at sea one December night and then, impossibly, returned home alive.
She rarely spoke of it. But every year on the third of December she lit a single \
candle in the shop window and would not say why, and Holt, who hated mysteries, \
let this one alone.\
"""

STORY_3 = """\
The third story is the shortest. A traveling bookseller named Pell carried his \
stock in a cart pulled by a patient grey mule. He sold almanacs, romances, and \
books of maps, and he had a gift for knowing which book a stranger needed before \
they knew it themselves.

One spring he passed through the inland town and sold the clockmaker's apprentice \
a slim volume about lighthouses. She paid him with a brass fitting that did not \
match anything, she said, and that she had carried since childhood. Pell, who \
collected odd stories the way other men collect coins, asked where it came from. \
The girl only smiled and said it had been a gift from a woman who once pulled her \
father out of the sea.\
"""

HAYSTACK = "\n\n".join([STORY_1, STORY_2, STORY_3])

PROBES = [
    ("SUMMARY",
     "Summarize the three stories above in a few sentences."),
    ("DIRECT",
     "According to the stories, what was the name of the freighter that ran "
     "aground on the shoals, and on what date did it happen?"),
    ("REASONING",
     "Wren lights a candle every year on the third of December. Based on clues "
     "across the stories, who was the woman that saved her father, and how is "
     "she connected to the lighthouse? Explain your reasoning."),
]


def pick_device(arg):
    if arg == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        sys.exit("CUDA not available; use --cpu.")
    return "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_const", const="cpu", dest="device")
    ap.add_argument("--gpu", action="store_const", const="gpu", dest="device")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--tokens", action="store_true", help="print token budget and exit")
    ap.set_defaults(device="gpu")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    hay_tok = len(tokenizer(HAYSTACK)["input_ids"])
    print(f"Haystack: {hay_tok} tokens (context limit {MAX_CTX}).")
    for tag, q in PROBES:
        qt = len(tokenizer(q)["input_ids"])
        print(f"  +{tag}: prompt ~{hay_tok + qt} tokens, +{args.max_new} new "
              f"= ~{hay_tok + qt + args.max_new} (fits: {hay_tok + qt + args.max_new <= MAX_CTX})")
    if args.tokens:
        return

    device = pick_device(args.device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"\nLoading {MODEL_ID} on {device} ({dtype}) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=dtype, trust_remote_code=True,
    ).to(device).eval()
    print("Loaded.\n" + "=" * 70, flush=True)

    for tag, question in PROBES:
        prompt = (f"<|im_start|>{CONDITION}Read the following stories, then answer.\n\n"
                  f"{HAYSTACK}\n\n{question}<|im_end|>")
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        inputs["token_type_ids"] = torch.ones_like(inputs["input_ids"])
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1]:]
        dt = time.time() - t0
        print(f"\n### {tag} ({len(new)} tok, {dt:.1f}s)\nQ: {question}\n"
              f"A: {tokenizer.decode(new, skip_special_tokens=True)}", flush=True)
        print("-" * 70, flush=True)


if __name__ == "__main__":
    main()
