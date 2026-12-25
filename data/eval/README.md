# Hand-Labeling Guide (Phase 3 Evaluation)

Open `data/eval/labeling_sample.csv` in Excel, Google Sheets, or VS Code and fill in the **blank** columns for each row:

* `human_complaint_type` (**required** — pick exactly one):
  * `safety_illness` — suspected illness, allergic reaction, mold, foreign object, glass/plastic/metal, contamination, tampered safety seal
  * `expired_stale` — expired, past best-by date, stale, rancid, spoiled, sour, bad smell/rot
  * `packaging_damage` — crushed, leaking, torn, unsealed, broken container/jar/box, melted in transit
  * `quality_taste` — bad flavor, wrong texture, formula changed, burnt, watery, overly salty/sweet, poor non-safety quality
  * `wrong_missing_item` — wrong flavor/variant, missing items/wrong count, counterfeit suspicion, misleading size
  * `other_complaint` — genuine complaint not fitting above (e.g., price, shipping delay, customer service)
  * `no_complaint` — positive or neutral review with no concrete product complaint
* `human_severity` (*optional*, recommended):
  * `none` (only when `no_complaint`), `low`, `medium`, `high`, `critical`
* `human_notes` (*optional*): brief note on ambiguous reviews or sarcasm.

Notes:
* No LLM predictions or `user_id` values are included in the CSV, so your labels stay unbiased and privacy-safe.
* CSV files under `data/eval/*.csv` are gitignored so raw Amazon review text is never committed.
* After labeling, run:
  ```powershell
  .venv\Scripts\python.exe scripts/score_eval.py --csv data/eval/labeling_sample.csv
  ```
