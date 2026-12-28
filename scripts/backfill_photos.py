"""CLI: Find photo links for tagged complaint reviews in the raw Amazon file (about 5 minutes).

Only links are saved. Photos are downloaded and checked later, when an alert is investigated.
"""

from __future__ import annotations

import gzip
import json
import re

from cva.config import get_settings
from cva.db import get_conn
from cva.ingestion.cleaning import normalize_review


def main() -> None:
    settings = get_settings().as_role("worker")
    with get_conn(settings) as conn:
        wanted = {
            r["dedup_key"]: r["review_id"]
            for r in conn.execute(
                "SELECT DISTINCT r.dedup_key, r.review_id FROM reviews r JOIN review_tags t"
                " USING (review_id) WHERE r.has_images AND t.complaint_type <> 'no_complaint'"
                " AND NOT EXISTS (SELECT 1 FROM review_photos p WHERE p.review_id = r.review_id)"
            )
        }
        asins = [r["parent_asin"] for r in conn.execute("SELECT parent_asin FROM products")]
    if not wanted:
        print("Every tagged complaint review with photos already has its links.")
        return

    print(f"Looking for {len(wanted)} reviews with photos...", flush=True)
    pattern = re.compile("|".join(map(re.escape, asins)))
    links: list[tuple[int, str]] = []
    with gzip.open(settings.reviews_path, "rt", encoding="utf-8") as f:
        for line in f:
            if '"images": []' in line or not pattern.search(line):
                continue
            raw = json.loads(line)
            record = normalize_review(raw, salt=settings.user_hash_salt)
            review_id = wanted.pop(record.dedup_key, None) if record else None
            if review_id is None:
                continue
            for image in raw["images"][:3]:
                url = image.get("large_image_url") or image.get("medium_image_url") or ""
                if url.startswith("https://"):
                    links.append((review_id, url))
            if not wanted:
                break

    with get_conn(settings) as conn:
        cur = conn.cursor()
        cur.executemany(
            "INSERT INTO review_photos (review_id, url) VALUES (%s, %s) ON CONFLICT DO NOTHING",
            links,
        )
        conn.commit()
    print(f"Saved {cur.rowcount} photo links. Reviews not found in the file: {len(wanted)}.")


if __name__ == "__main__":
    main()
