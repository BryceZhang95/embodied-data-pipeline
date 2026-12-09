"""Replay the reviewer's episode exclusions when rebuilding the pinned source snapshot."""
import json
import os
import tempfile
from pathlib import Path

DECISIONS = Path(__file__).with_name("reviewed_motion.json")
REASON = "human_review_motion_excluded"

def apply_review(ledger, unit):
    reviews = {row["episode"]: row for row in json.loads(DECISIONS.read_bytes()) if row["unit"] == unit}
    if not reviews:
        return
    matched = set()
    changed = False
    with tempfile.NamedTemporaryFile(dir=ledger.parent, delete=False) as output:
        temp = Path(output.name)
    try:
        with ledger.open("rb") as source, temp.open("wb") as output:
            for line in source:
                row = json.loads(line)
                episode = row["episode_index"]
                if episode in reviews:
                    review = reviews[episode]
                    if episode in matched or review["decision"] != "exclude":
                        raise ValueError(f"Invalid review for {unit}/{episode}")
                    matched.add(episode)
                    reasons = row["exclusion_reasons"]
                    evidence = row["qc_results"]["motion"]["result"]
                    if row["is_trainable"] or row["split"] is not None or REASON not in reasons or evidence.get("human_review") != review:
                        row.update(is_trainable=False, split=None)
                        if REASON not in reasons:
                            reasons.append(REASON)
                        evidence["human_review"] = review
                        line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
                        changed = True
                output.write(line)
        if matched != reviews.keys():
            raise ValueError(f"Missing reviewed episodes in {unit}: {reviews.keys() - matched}")
        if changed:
            os.chmod(temp, ledger.stat().st_mode & 0o777)
            os.replace(temp, ledger)
    finally:
        temp.unlink(missing_ok=True)
