# predict.py -- exact inference script for the submission.
# Usage:
#   python predict.py --adapter outputs/final_adapter --input data/test.csv --output submission.csv
#   python predict.py --input data/validation.csv --output base_val.csv    # frozen base model
import argparse, json
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import MODEL_ID, EVAL_BATCH_SIZE, MAX_NEW_TOKENS, generate_completions, parse_answer

MISSING = -999999   # written when no 'FINAL:' line is found (scored as incorrect)

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default=None, help="LoRA adapter dir; omit for the frozen base model")
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--raw_output", default=None, help="optional CSV with full completions")
ap.add_argument("--batch_size", type=int, default=EVAL_BATCH_SIZE)
args = ap.parse_args()

torch.manual_seed(0)
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else torch.float32
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter)
model.eval()

df = pd.read_csv(args.input)
texts = generate_completions(model, tok, df["expression"].tolist(),
                             batch_size=args.batch_size, max_new_tokens=MAX_NEW_TOKENS)
preds = [parse_answer(t) for t in texts]
answers = [MISSING if p is None else int(p) for p in preds]

pd.DataFrame({"id": df["id"], "answer": answers}).to_csv(args.output, index=False)
if args.raw_output:
    pd.DataFrame({"id": df["id"], "expression": df["expression"], "completion": texts,
                  "pred": answers}).to_csv(args.raw_output, index=False)

n_missing = sum(p is None for p in preds)
print(f"wrote {args.output}: {len(df)} rows, {n_missing} without a FINAL line")
if "answer" in df.columns:   # validation file -> report accuracy
    correct = (pd.Series(answers) == df["answer"].astype(int)).values
    out = {"overall": float(correct.mean())}
    for d in ["easy", "medium", "hard"]:
        m = (df["difficulty"] == d).values
        out[d] = float(correct[m].mean())
    print(json.dumps(out, indent=2))
