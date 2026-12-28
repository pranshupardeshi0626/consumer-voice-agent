# Measured Results and Limitations

Everything here is a historical replay of Amazon reviews that end in September 2023, not live monitoring.

## Real Measured Results (Verified Live)

| Table / Metric | Verified Value | Details |
| :--- | ---: | :--- |
| `products` | `30` | `26/30` (86.7%) have valid UPCs; `171–205` active months each |
| `reviews` | `149,692` | Streamed from `14,318,520` raw rows (`933` duplicates dropped, `84` skipped, `2006-03-17` → `2023-09-07`) |
| `review_tags` | `2,509` | All `1–3★` reviews from `2022-10 → 2023-09`, plus the 2022 eval sample, via `gemini-3.5-flash-lite` (`v1.0`); **`2,427` of `2,444` complaints (99.3%) passed the quote check**. The other `65` tags are `no_complaint`, which needs no quote |
| `llm_cache` | `128` | `285,880` input / `180,895` output tokens across cached tagging batches (paid-rate equivalent `~$0.54`) |
| `review_embeddings` | `1,688 / 2,509` | `gemini-embedding-001` (`768` dims, pgvector HNSW). Covers every tagged 2023 review; the `821` reviews tagged later for the Oct–Dec 2022 baseline are not embedded |
| `fda_recalls` / `product_recall_links` | `69` / `75` | All `30` products checked against live openFDA, reading every result page: **`1` product-line match** (`B08F641QFR` Pamela's Baking & Pancake Mix) and **`74` `contextual_only`** |
| `monthly_metrics` / `alerts` | `928` / `82` | Rules `r1.1`: **`14` spike alerts** on fully tagged baselines and **`68` safety reports** for human review (`4` critical, `75` high, `3` warning). The `49` superseded `r1.0` alerts are kept for comparison (see below) |
| `investigations` | `5` | `#3`–`#5` ran under `r1.1`, citing only reviews from the alert month, for `$0.0025`, `$0.0061` (with `4` photo checks), and `$0.0034` (with `2`). The first two ran under older rules: for alert `#66`, only `2` of `8` cited reviews were from the alert month |
| `review_photos` | `381` | Links for all `263` tagged complaint reviews that have photos. `6` have been checked so far, during investigations `#4` and `#5` |
| `weekly_briefs` / `job_runs` | `44` / `33` | Jan–Sep 2023 replay (`b1.1`; `44` older `b1.0` briefs kept). Rerunning the replay added `0` alerts and `0` briefs |
| Tagging accuracy (`n=199`, **provisional**) | **`81.4%`** (Macro F1 **`0.713`**) | Human labels are still being checked, so this may change. Beats `keyword_regex_baseline` (`62.8%`, Macro F1 `0.478`); `98.5%` quotes verified, `42.4%` exact severity match (see breakdown below) |
| Automated tests & lint | `174 passed` / clean | Includes tests against real PostgreSQL: imports, photo checks, Slack delivery, alert feedback, approval gate, database roles, job queue, budget cap, login limits, baseline coverage, and evidence dates |

## Correction: Earlier Spike Alerts Were Overstated
Earlier versions of the README reported `28` "real 3-month baseline spikes". That was wrong. Only `7–9%` of Oct–Dec 2022 reviews had been tagged, against `100%` from January 2023, so baselines were too low and ordinary months looked like spikes.

After tagging the missing `821` reviews, **`10` of those `28` alerts still hold**. For example, the Twinings March 2023 alert is a `+200%` rise, not `+600%`. Rules `r1.1` now refuse to raise a spike unless at least `95%` of `1–3★` reviews are tagged in the alert month and every baseline month.

## Are the Spikes Real or Chance?
A percentage rise looks dramatic on small counts, so each spike also gets a one-sided Fisher exact test: how often would a rise this large happen if nothing had changed? The code matches `scipy` on `3,000` random tables.

| Signal | Rule | Spike alerts |
| :--- | :--- | ---: |
| Strong | `p < 0.01` | `2` of `14` |
| Moderate | `0.01 ≤ p < 0.05` | `3` of `14` |
| Weak, may be chance | `p ≥ 0.05` | `9` of `14` |

Weak spikes are labeled instead of hidden, and code adds a warning to their investigation reports. The test is run on many product-months without correction, so a few low values are expected by luck alone.

## Photo Checks
The AI sees a photo and the product name, never the review text. On a random sample of `80` complaint reviews with photos (one photo each, run on a copy of the database):

* `77` photos were checked. `2` no longer exist and `1` hit an AI error.
* `55` of `77` clearly showed a problem.
* `39` of those `55` (71%) showed the same complaint type as the written review.

This measures agreement between two AI readings, not accuracy. No human has labeled the photos.

## Languages
The tagging prompt was tried on `18` short test sentences in Spanish, French, German, Hindi (both scripts), Japanese, Chinese, Arabic, and Portuguese. All `18` got the expected type, and every complaint quote was verified in the original language. They were written for this check, are not stored in the database, and are easier than real reviews.

## Live Import Check
`120` real Amazon reviews of `3` other products were imported into a copy of the database with live AI. All `23` low-star reviews were tagged with verified quotes and embedded, and `3` alerts were raised, in `12` seconds.

## Tagging Evaluation (Provisional, `n=199`)

> **Provisional:** the project owner is still checking the human labels, so every score in this section may change.

Scored against `199/200` labeled reviews (`1` blank row skipped, `0` invalid, no prompt or baseline tuning before scoring) using `gemini-3.5-flash-lite` (`prompt_version=v1.0`):

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 |
| :--- | ---: | ---: | ---: | ---: |
| `gemini-3.5-flash-lite` | **`0.814`** | **`0.773`** | **`0.742`** | **`0.713`** |
| `keyword_regex_baseline` | `0.628` | `0.527` | `0.514` | `0.478` |

* **Quote verified rate (eval set):** `0.985` | **Severity exact match (`198` labeled):** `0.424`

| `complaint_type` | Support | Predicted | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `safety_illness` | `6` | `10` | `0.400` | `0.667` | `0.500` |
| `expired_stale` | `15` | `17` | `0.824` | `0.933` | `0.875` |
| `packaging_damage` | `33` | `32` | `0.875` | `0.849` | `0.862` |
| `quality_taste` | `96` | `97` | `0.897` | `0.906` | `0.901` |
| `wrong_missing_item` | `18` | `31` | `0.581` | `1.000` | `0.735` |
| `other_complaint` | `21` | `6` | `0.833` | `0.238` | `0.370` |
| `no_complaint` | `10` | `6` | `1.000` | `0.600` | `0.750` |

## Real Bugs Caught & Fixed During Live Testing
1. **Gemini `response_schema` rejected `additionalProperties: false`:** Switched to `response_json_schema` while preserving strict local Pydantic `extra="forbid"` validation.
2. **Model deprecation (`404` on `gemini-2.5-flash`):** Switched default to live-verified `gemini-3.5-flash-lite`.
3. **Socket reset (`WinError 10054`) during bulk tagging:** Added connection/reset retries and a `60s` HTTP timeout in Gemini/OpenAI adapters.
4. **Two false-positive openFDA Class I recalls caught and fixed:** *Nutiva Coconut Oil* vs. *Protein Shake* (shared `gmo`, `non`, `usda`, `vegan`) and *Navitas Goji Berries* vs. *Goji Bar* (shared `dried`, `goji` from ingredient text). Both now have regression tests in [tests/test_rag.py](../tests/test_rag.py).
5. **Slow AI calls moved out of web requests:** one investigation took `14.95s` against a `15s` UI timeout. `POST /api/alerts/{id}/investigate` now queues a job and returns `202`; a worker runs it, retries after rate limits, and recovers jobs from crashed workers.
6. **Approval concurrency hardening:** `submit_decision` locks investigation/alert rows (`FOR UPDATE`), and `create_ticket_gated()` takes the same lock and rejects superseded approvals and unknown `cited_sources`.

## Honest Limitations
1. **Historical cutoff (September 2023):** Data ends `2023-09-07`, and review volume drops >50% after March 2023 (`1,355` in Mar → `609` in Apr → `142` in Aug → `5` in Sep). Not live monitoring.
2. **Provisional eval, small sample & known class weaknesses (`n=199`):** The labels are still being checked. `safety_illness` has only `6` labeled examples (`F1=0.500`, wide uncertainty), `other_complaint` has low recall (`0.238`) because mixed/size/price complaints spill into `quality_taste` or `wrong_missing_item`, `wrong_missing_item` over-predicts (`P=0.581`), and exact severity agreement is `42.4%` (subjective boundary between `low`/`medium`/`high`/`critical`). `1` of `200` rows remained blank.
3. **Safety alerts are deliberately noisy:** every tagged `safety_illness` report raises an alert, but the tagger's provisional precision on that class is only `0.40` (`n=6` labeled). Treat them as a review queue, not confirmed incidents.
4. **`4–5★` reviews untagged:** No `4–5★` reviews are tagged, which can miss defects buried inside mixed high-rating reviews.
5. **Metadata quirks:** `Crystal Light` title is URL-encoded in Amazon's raw metadata; legal brand variants (`Haribo` vs `Haribo of America, Inc.`) were treated separately during selection; `355` rows share exact `(parent_asin, date, lower(text))`.
6. **No SSO or MFA:** accounts are email and password only. Everyone using the web UI shares its address, so the per-address login limit applies to them together.
7. **Imported reviews need history before spikes appear:** a spike needs reviews in each of the `3` previous months. Safety reports alert from the first review.
8. **Some imported reviews may stay untagged:** a review the AI refuses or answers badly is given up on after at most `3` tries. The Import Reviews page shows how many are untagged.
9. **Photo checks can be wrong or change between runs:** one photo of a moldy product was described as mold in one run and as a bent product in another. Photos are supporting evidence only, are labeled as AI descriptions, and are never required for an alert.
10. **Slack and public HTTPS are untested live:** Slack messages are tested against a fake server only, and the HTTPS setup has not been run on a public domain.

