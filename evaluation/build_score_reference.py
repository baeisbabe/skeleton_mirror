"""Build the per-template grade reference used by the score window (inference/score_display.py).

For every coach template, the front-camera MediaPipe sequences of the other Fit3D
subjects are cut into repetitions by the *online* segmenter the runtime uses (not the
Fit3D annotations, which keep the rest frames and shift the phases) and scored exactly
as the runtime scores a user repetition: resample to 128 frames, 5 phase windows,
deployed checkpoint, compared with the template's coach repetitions (same phase,
<= 5 reps), averaged x 100. The 0-100 percentiles of these
raw scores become that template's reference, so every exercise gets the same share of
grades on Fit3D people regardless of how its raw scores are spread.

No training. Example:
  python -m evaluation.build_score_reference --root <project root> --output inference\\score_reference.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from app.template_store import fit3d_repetition_bounds, list_template_summaries, load_template_bundle
from inference.pairwise import PairwiseScorer
from inference.rep_scoring import CoachReference, repetition_windows, segment

SUBJECTS = ("s03", "s04", "s05", "s07", "s08", "s09", "s10", "s11")
CAMERA = "65906101"
STEPS = list(range(0, 101, 5))


def score_repetition(scorer: PairwiseScorer, coach: CoachReference, rep: np.ndarray) -> float:
    features = [scorer.encode_window(w) for w in repetition_windows(rep)]
    return float(np.mean([[scorer.score_embeddings(ref[p], features[p]) for ref in coach.features]
                          for p in range(len(features))]))


def build(root: Path, checkpoint: Path, templates_dir: Path, source_root: Path) -> dict[str, object]:
    scorer = PairwiseScorer.load(checkpoint, device="cpu")
    templates: dict[str, object] = {}
    pooled: list[float] = []
    for summary in list_template_summaries(templates_dir):
        bundle = load_template_bundle(summary["template_name"], templates_dir=templates_dir)
        action = bundle["exercise_type"]
        match = re.search(r"[\\/](s\d\d)[\\/]", str(bundle.get("teacher_video_path") or ""))
        coach_subject = match.group(1) if match else None
        coach = CoachReference.build(np.asarray(bundle["teacher_skeletons"]), scorer.encode_window,
                                     boundaries=fit3d_repetition_bounds(bundle.get("teacher_video_path")))
        scores: list[float] = []
        subjects = [s for s in SUBJECTS if s != coach_subject]
        for subject in subjects:
            path = source_root / subject / "sequences" / subject / CAMERA / f"{action}.npz"
            if not path.is_file():
                continue
            seq = np.load(path)["ntu25"].transpose(0, 2, 1)
            for rep in segment(seq, coach.profile):
                scores.append(score_repetition(scorer, coach, rep))
        if len(scores) < 10:
            continue
        pooled.extend(scores)
        templates[summary["template_name"]] = {
            "exercise_type": action,
            "coach_subject": coach_subject,
            "subjects": subjects,
            "n": len(scores),
            "percentiles": [round(float(np.percentile(scores, p)), 2) for p in STEPS],
        }
    return {
        "schema_version": "score_reference_v2",
        "checkpoint": str(checkpoint),
        "camera": CAMERA,
        "segmentation": "online RepSegmenter (same as runtime)",
        "percentile_steps": STEPS,
        "templates": templates,
        "pooled": {"n": len(pooled), "percentiles": [round(float(np.percentile(pooled, p)), 2) for p in STEPS]},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="main checkout with train/, data/, templates/, results/")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--templates-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root
    checkpoint = args.checkpoint or root / "results/fit3d/loso/ctrgcn_v2_r2_beta002/fold_0/body_scale_v2/pairwise_smoothl1/best.pt"
    templates_dir = args.templates_dir or root / "templates/temporal_4bin_directional_frozen"
    result = build(root, checkpoint, templates_dir, root / "data/processed/fit3d_pairwise_full_all4_v1/subjects")
    args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, entry in result["templates"].items():
        print(name, entry["n"], entry["percentiles"][::4])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
