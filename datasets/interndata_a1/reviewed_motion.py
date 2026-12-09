"""Replay the reviewer's episode decisions when rebuilding the pinned source snapshot."""
import json
import os
import tempfile
from pathlib import Path

DECISIONS = Path(__file__).with_name("reviewed_motion.json")
REASON = "human_review_motion_excluded"

def set_decision(row, review):
    reasons = row["exclusion_reasons"]
    split = row["split"]
    eligible = row["is_trainable"]
    decision = review["decision"]
    if decision == "exclude":
        if REASON not in reasons:
            reasons = [*reasons, REASON]
        split, eligible = None, False
    elif decision == "retain":
        if REASON in reasons:
            reasons = [reason for reason in reasons if reason != REASON]
            # A corrected motion verdict only lifts its own gate.
            if not reasons:
                split = review["original_split"]
                if split not in ("train", "validation"):
                    raise ValueError("Restoring a reviewed episode requires its original split")
                eligible = True
    else:
        raise ValueError(f"Unknown motion verdict {decision}")
    evidence = row["qc_results"]["motion"]["result"]
    if (row["split"], row["is_trainable"], row["exclusion_reasons"], evidence.get("human_review")) == (split, eligible, reasons, review):
        return False
    row.update(split=split, is_trainable=eligible, exclusion_reasons=reasons)
    evidence["human_review"] = review
    return True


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
                    if episode in matched:
                        raise ValueError(f"Invalid review for {unit}/{episode}")
                    matched.add(episode)
                    if set_decision(row, review):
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
