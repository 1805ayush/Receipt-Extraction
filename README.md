# Receipt Extraction with Calibrated Confidence

A pipeline that extracts structured JSON from receipt images, attaches
per-field confidence scores, and routes low-confidence fields to a human
review queue. Built on 289 receipts across two sources — 200 synthetic
receipts generated in-house and 89 real Indonesian receipts from the CORD
dataset — with a calibration analysis measuring whether the confidence
scores actually correspond to accuracy.

![Reliability diagram: synthetic vs CORD](reports/figures/reliability_signal_synth_vs_cord.png)

The single most important finding is in that image. On synthetic data the
system is essentially perfectly calibrated (ECE 0.006). On real receipts,
using the same code and the same signals, calibration degrades by a factor
of 25 (ECE 0.150). The distribution shift produces a specific miscalibration
signature that in-distribution testing would never surface.

## Results

|                    | n     | accuracy | avg confidence | ECE   | Brier |
|--------------------|-------|----------|----------------|-------|-------|
| synthetic, all     | 3033  | 99.2%    | 79.8%          | 0.198 | 0.102 |
| synthetic, signal-fired only | 1827  | 99.3%    | 99.5%          | **0.006** | 0.005 |
| CORD, all          | 440   | 93.0%    | 68.2%          | 0.284 | 0.192 |
| CORD, signal-fired only     | 237   | 92.0%    | 83.7%          | **0.150** | 0.142 |

Per-field extraction accuracy sliced by source:

|                    | synthetic | CORD  |
|--------------------|-----------|-------|
| total              | 100.0%    | 95.5% |
| subtotal           | 99.0%     | 88.7% |
| tax                | 99.0%     | 95.0% |
| line item total    | 99.1%     | 97.0% |
| item count         | 100.0%    | 87.6% |

## Architecture

The pipeline is six packages sharing one manifest. Once ingested, extraction
and scoring don't distinguish source.

- schema.py            Pydantic Receipt model — the single source of truth

- config.py            paths; auto-creates data dirs on import
synth/               seedable synthetic receipt generator (US + Indonesian)

- adapters/            CORD ground truth → Receipt

- pipeline/            Gemini call → validate → retry → ExtractionResult

- confidence/          per-field signals → uncalibrated confidence score

- review/              Streamlit review UI

- benchmark/           ECE, Brier score, reliability diagrams

**Extraction** uses Gemini 3.1 Flash-Lite with a freeform JSON prompt (not
`response_schema=`), Pydantic structural validation, and a corrective retry
on validation failure. Freeform was chosen deliberately: it lets the model
omit fields it can't read, which becomes a confidence signal in the next stage.

**Confidence** combines three independent per-field signals — arithmetic
consistency (`items_sum == subtotal`, `subtotal + tax - discount == total`),
field omission relative to a source-conditional prior, and currency magnitude
sanity — into a raw uncalibrated score. No hand-tuned weights. Calibration
analysis measures the mapping from raw score to accuracy.

**Review UI** serves all 289 documents sorted by flag density (most-flagged
first). Reviewer corrections are captured in `results/corrections.jsonl` for
evaluation-set growth.

## Findings worth pulling out

The confidence signal apparatus is well-calibrated on the distribution it
was designed for, and breaks on the distribution it wasn't. Signal-fired
ECE on synthetic is 0.006; on CORD it's 0.150. Building for one distribution
and testing on another is where calibration goes to die.

The direction of miscalibration on CORD is *underconfidence*, not
overconfidence. Average `tax` confidence is 77% on CORD; actual accuracy is
95%. The system is flagging correct predictions for review because CORD's
own ground truth is arithmetically inconsistent 24% of the time — real
receipts have promotional discounts and cashback adjustments that don't
satisfy `subtotal + tax - discount == total`. The arithmetic-check signal
treats that as low confidence in the prediction; it's really low confidence
in the receipt.

An initial synthetic-vs-CORD accuracy gap of 14 points shrank to 5 points
after a bug fix in the money parser. The schema's `_to_decimal` heuristic
was US-centric — it parsed `"60.000"` (Gemini's correct Indonesian-style
extraction) as sixty rather than sixty thousand. Finding this required
diffing individual predictions against ground truth, not staring at the
aggregate.

The end-to-end confidence numbers look worse than the diagnostic ones
because 40% of predictions have no signal firing and get a neutral 0.5.
When those predictions are 100% accurate (as they mostly are on synthetic
header fields), they show up as massively underconfident in the reliability
diagram. Reporting both views separately — signal-fired for diagnosis, all
for end-to-end system behavior — is the honest framing.

## Run it

```bash
conda create -n receipt_extraction_venv python=3.11 -y
conda activate receipt_extraction_venv
pip install -r requirements.txt
export GEMINI_API_KEY="..."   # free tier at aistudio.google.com

# Build the dataset (200 synthetic + 89 CORD test split)
python -m scripts.generate_dataset --n 200 --seed 42 --difficulty-mix realistic --fresh
python -m scripts.ingest_cord --fresh

# Extract → score confidence → calibrate
python -m scripts.run_extraction --sleep 4.0
python -m scripts.score_confidence
python -m scripts.calibration_report --figures reports/figures

# Launch the review UI
streamlit run review/app.py
```

Extraction runs sequentially with a 4-second delay to stay under Gemini
Flash-Lite's 15 RPM free-tier limit; ~13 minutes for 289 documents.

## Limitations

Small per-field samples on CORD make some ECE values noisy — `discount`
at n=7 is directional only. The confidence apparatus doesn't distinguish
"model uncertain" from "ground truth ambiguous"; both produce low confidence.
Correction capture logs raw text without normalization, so a "card" →
"Card" correction gets written verbatim rather than routed through the
same schema coercer that the extractor uses.

