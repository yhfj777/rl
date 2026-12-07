import argparse
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import pandas as pd

from core.agent import Detection
from evaluate import compute_pairwise_tracking_metrics, evaluate_tracking


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_prediction_csv(prediction_path: str) -> Dict[int, List[Detection]]:
    df = pd.read_csv(prediction_path)
    required_columns = {"frame", "x", "z", "v", "pha", "w", "a", "label"}

    if "pred_id" in df.columns:
        track_column = "pred_id"
    elif "trackID" in df.columns:
        track_column = "trackID"
    elif "track_id" in df.columns:
        track_column = "track_id"
    else:
        raise ValueError("Prediction CSV must contain one of: pred_id, trackID, track_id")

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Prediction CSV missing required columns: {sorted(missing)}")

    predictions = defaultdict(list)
    for row in df.itertuples(index=False):
        det = Detection(
            frame=int(getattr(row, "frame")),
            track_id=int(getattr(row, track_column)),
            x=float(getattr(row, "x")),
            z=float(getattr(row, "z")),
            v=float(getattr(row, "v")),
            pha=float(getattr(row, "pha")),
            w=float(getattr(row, "w")),
            a=float(getattr(row, "a")),
            label=int(getattr(row, "label")),
            is_occluded=False,
        )
        predictions[int(getattr(row, track_column))].append(det)

    return dict(predictions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a predicted track CSV with the shared RL metric implementation.")
    parser.add_argument("--predictions", type=str, required=True, help="Path to predicted track CSV")
    parser.add_argument("--ground-truth", type=str, required=True, help="Path to ground truth CSV")
    parser.add_argument("--threshold", type=float, default=2.0, help="Matching distance threshold")
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    if not pred_path.exists():
        raise FileNotFoundError(f"Prediction file not found: {pred_path}")

    predictions = load_prediction_csv(str(pred_path))
    metrics = evaluate_tracking(args.ground_truth, predictions, threshold=args.threshold)
    metrics.update(compute_pairwise_tracking_metrics(args.ground_truth, predictions, threshold=args.threshold))

    logger.info("=" * 50)
    logger.info("CSV Evaluation Results:")
    logger.info("=" * 50)
    logger.info("Predictions: %s", pred_path)
    logger.info("MOT metrics:")
    logger.info("MOTA: %.4f", metrics["MOTA"])
    logger.info("MOTP: %.4f", metrics["MOTP"])
    logger.info("ID Switches: %d", metrics["id_switches"])
    logger.info("Association-level tracking metrics:")
    logger.info("Precision: %.4f", metrics["pair_precision"])
    logger.info("Recall: %.4f", metrics["pair_recall"])
    logger.info("Jmap: %.4f", metrics["jmap"])
    logger.info("Signed Jmap: %.4f", metrics["signed_jmap"])
    logger.info("TP: %d, FP: %d, FN: %d", metrics["pair_TP"], metrics["pair_FP"], metrics["pair_FN"])
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
