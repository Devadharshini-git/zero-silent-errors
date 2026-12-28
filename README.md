# Zero Silent Errors

Patram reads receipts. Every answer gets a status: **accept**, **review** or **abstain**.

## How it decides
1. Ask Patram each field with 3 different prompts and see if they agree.
2. Find the answer on the page, crop that line, enlarge it, ask Patram again.
3. Check the amounts: subtotal + tax = total, cash - change = total.
4. Look for hidden instructions, blur and skew.
5. A small logistic regression combines these with Patram's token probabilities.
6. The accept threshold is chosen on calibration documents so that the 95% upper bound
   of the error among accepted answers stays under the target (default 2%).

OCR (Tesseract) is used only to locate and check text. **Every answer comes from Patram.**

Hard rules: `NONE`, unreadable format or total disagreement → abstain.
Instruction-like text or wrong arithmetic → review. No calibrator → nothing is accepted.

## Run (GPU: Colab or Kaggle)
Get access to `bharatgenai/Patram1.5-7B` on Hugging Face, then set `HF_TOKEN`.

```bash
sudo apt-get install -y tesseract-ocr fonts-dejavu
pip install -r requirements.txt

python run.py --data cord:validation --limit 3 --out runs/smoke.jsonl   # check this first

python stress.py --out stress/calib --n 30 --seed 1
python stress.py --out stress/test  --n 30 --seed 2
python run.py --data cord:validation        --out runs/calib.jsonl
python run.py --data cord:train --limit 200 --out runs/calib.jsonl
python run.py --data stress/calib           --out runs/calib.jsonl
python run.py --data cord:test              --out runs/test.jsonl
python run.py --data stress/test            --out runs/test.jsonl

python evaluate.py --calib runs/calib.jsonl --test runs/test.jsonl
python app.py                                  # demo; ZSE_SHARE=1 for a public link
python predict.py receipt.jpg --calibrator runs/report/calibrator.joblib
```
`run.py` resumes where it stopped. It makes up to 20 model calls per receipt.

## Test without a GPU
Add `--reader fake` to `run.py`. This is OCR + regex, only to test the code. Its numbers are not results.
`python -m pytest -q` runs the unit tests.

## Real handwriting
Put photos in `stress/handwritten/` with a `manifest.jsonl`, one line per photo:
`{"image": "a.jpg", "condition": "handwritten", "truth": {"total_price": "450"}}`
Use `null` for a field that is not on the page. Remove personal details first.
Add some photos to calibration and keep different ones for test.

## Limits
- Receipts and 5 amount fields only.
- `jitter_writing` is a font trick, not real handwriting.
- Injection detection is a short English pattern list and can be bypassed.
- If all prompts misread the same way and no sum applies, an error can slip through.
- The error bound treats answers as independent; fields on one receipt are not fully independent.
- It holds only for documents like the calibration ones.

## Data
CORD-v2 receipts (`naver-clova-ix/cord-v2`, CC BY 4.0) and a generated stress set.
