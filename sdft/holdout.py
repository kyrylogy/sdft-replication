"""Draw the Tool-Use holdout (Section 4).

    python -m sdft.holdout            # write the manifest and the holdout set
    python -m sdft.holdout --check    # compare the files on disk with a fresh draw

The holdout has 400 examples of the training file. Its first 100 rows are the holdout of the
pilot runs (tag `pilot`), in their order. The other 300 are drawn once with a fixed seed.

47 prompts occur twice in the training file, 23 of them with two different references. No
row of such a pair enters the draw. Three rows of the pilot holdout belong to such a pair, so
their three partners are removed from training. A prompt of the holdout therefore never
occurs in the training set.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

from datasets import load_from_disk

from .paths import DATA, REPO

TRAIN = DATA / "tooluse_data/train_data"
HOLDOUT = DATA / "tooluse_data/holdout_400"
MANIFEST = DATA / "tooluse_data/holdout_400_indices.json"

SEED = 42          # of the pilot draw and of the new draw
PILOT_SIZE = 100   # the first rows of the holdout are the holdout of the pilot runs
SIZE = 400


def draw(prompts: list[str]) -> dict:
    """Manifest of the holdout for the prompts of the training file, in row order."""
    n = len(prompts)
    pilot = sorted(random.Random(SEED).sample(range(n), PILOT_SIZE))

    rows_of = defaultdict(list)
    for i, prompt in enumerate(prompts):
        rows_of[prompt].append(i)
    duplicated = sorted(i for rows in rows_of.values() if len(rows) > 1 for i in rows)

    eligible = sorted(set(range(n)) - set(pilot) - set(duplicated))
    added = sorted(random.Random(SEED).sample(eligible, SIZE - PILOT_SIZE))
    holdout = pilot + added

    in_holdout = set(holdout)
    partners = sorted(i for rows in rows_of.values() if in_holdout & set(rows)
                      for i in rows if i not in in_holdout)
    return {
        "source_dataset": str(TRAIN.relative_to(REPO)),
        "source_rows": n,
        "seed": SEED,
        "k": SIZE,
        "pilot_k": PILOT_SIZE,
        "rows_with_a_duplicated_prompt": len(duplicated),
        "indices": holdout,                  # row i of the holdout set is row indices[i] of the training file
        "removed_from_training": partners,   # their prompt also occurs in the holdout
    }


def build():
    train = load_from_disk(str(TRAIN))
    manifest = draw(train["prompt"])
    return manifest, train.select(manifest["indices"])


def main():
    ap = argparse.ArgumentParser(description="Draw the Tool-Use holdout")
    ap.add_argument("--check", action="store_true", help="compare the files on disk with a fresh draw")
    args = ap.parse_args()

    manifest, holdout = build()
    if args.check:
        on_disk = json.loads(MANIFEST.read_text())
        assert on_disk == manifest, "the manifest on disk differs from a fresh draw"
        assert load_from_disk(str(HOLDOUT)).to_list() == holdout.to_list(), "the holdout set differs"
        print(f"[holdout] OK: {len(holdout)} rows, {len(manifest['removed_from_training'])} more "
              f"rows removed from training")
        return
    holdout.save_to_disk(str(HOLDOUT))
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[holdout] wrote {len(holdout)} rows -> {HOLDOUT.relative_to(REPO)}")
    print(f"[holdout] wrote the manifest -> {MANIFEST.relative_to(REPO)}")


if __name__ == "__main__":
    main()
