# common.py -- the FIXED prompt template, answer parser and greedy generation loop.
# Training, validation and the submitted inference script all import this file, so the
# prompt and parser are identical everywhere (a competition requirement).
import re

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 128          # competition cap at inference
EVAL_BATCH_SIZE = 32          # keep fixed so reruns reproduce the same greedy outputs

SYSTEM_PROMPT = "You are a careful assistant that solves integer arithmetic problems."
# PROMPT_VERSION 2: describes the multiplication method in words (no worked numbers), and asks
# for FINAL only on the last line. Version 1 (used by the starter run) is kept for the report.
PROMPT_VERSION = 2
USER_TEMPLATE_V1 = (
    "Compute the value of the expression below. Use the usual order of operations: "
    "parentheses first, then multiplication, then addition and subtraction. "
    "Write short intermediate steps, one per line, and end with a separate final line "
    "of the form 'FINAL: <integer>'.\n\n"
    "Expression: {expression}"
)
USER_TEMPLATE_V2 = (
    "Compute the value of the expression below. Use the usual order of operations: "
    "parentheses first, then multiplication, then addition and subtraction.\n"
    "Work step by step, one short calculation per line. To multiply by a two-digit number, "
    "split it into tens and ones, multiply by each part separately, then add the two results.\n"
    "Do not write FINAL until you are done. The last line must be 'FINAL: <integer>'.\n\n"
    "Expression: {expression}"
)
USER_TEMPLATE = USER_TEMPLATE_V2 if PROMPT_VERSION == 2 else USER_TEMPLATE_V1


def build_messages(expression):
    # Only the expression goes into the prompt -- never the row id or difficulty label.
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(expression=expression)},
    ]


def build_prompt_text(tokenizer, expression):
    return tokenizer.apply_chat_template(
        build_messages(expression), tokenize=False, add_generation_prompt=True
    )


_FINAL_RE = re.compile(r"FINAL:\s*(-?\d[\d,]*)")
_FINAL_LINE_RE = re.compile(r"^\s*FINAL:\s*-?\d[\d,]*\s*$")


def parse_answer(text):
    # Return the integer after the LAST 'FINAL:' in the completion, or None.
    if text is None:
        return None
    matches = _FINAL_RE.findall(text)
    if not matches:
        return None
    try:
        return int(matches[-1].replace(",", ""))
    except ValueError:
        return None


def has_final_line(text):
    # True if some line is exactly 'FINAL: <integer>'.
    return any(_FINAL_LINE_RE.match(l) for l in (text or "").splitlines())


def ends_with_final_line(text):
    # True if the last non-empty line is exactly 'FINAL: <integer>'.
    lines = [l for l in (text or "").splitlines() if l.strip()]
    return bool(lines) and bool(_FINAL_LINE_RE.match(lines[-1]))


def generate_completions(model, tokenizer, expressions, batch_size=EVAL_BATCH_SIZE,
                         max_new_tokens=MAX_NEW_TOKENS, show_progress=True):
    # One greedy completion per expression (no sampling, no reranking).
    import torch
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    outputs = []
    starts = range(0, len(expressions), batch_size)
    if show_progress and tqdm is not None:
        starts = tqdm(starts, desc="generate")
    for i in starts:
        batch = expressions[i:i + batch_size]
        prompts = [build_prompt_text(tokenizer, e) for e in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=tokenizer.pad_token_id,
            )
        outputs.extend(tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                              skip_special_tokens=True))
    tokenizer.padding_side = prev_side
    return outputs
