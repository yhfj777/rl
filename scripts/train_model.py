"""Train from an explicit configuration with a portable segment schedule."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", choices=("initialization", "paper"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--schedule", type=Path,
                        help="JSON list of segment paths in episode order, relative to this file.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--structure", choices=("FULL", "A1", "AP", "HM"))
    args = parser.parse_args()
    for key in ("config", "data", "validation", "output", "initial_checkpoint",
                "teacher_checkpoint", "schedule"):
        value = getattr(args, key)
        if value:
            setattr(args, key, value.resolve())
    for key in ("config", "data", "validation", "initial_checkpoint", "teacher_checkpoint", "schedule"):
        path = getattr(args, key)
        if path and not path.is_file():
            raise FileNotFoundError(path)
    values = json.loads(args.config.read_text(encoding="utf-8"))
    if values.get("teacher_kl_coef", 0) > 0 and not args.teacher_checkpoint:
        parser.error("This configuration requires --teacher-checkpoint.")
    if args.runtime == "paper" and not args.initial_checkpoint:
        parser.error("Continuation requires a paired --initial-checkpoint.")
    if args.output.exists():
        raise FileExistsError(args.output)
    schedule = []
    if args.schedule:
        for entry in json.loads(args.schedule.read_text(encoding="utf-8")):
            path = (args.schedule.parent / entry).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            schedule.append(str(path))
        if not schedule:
            parser.error("The schedule must contain at least one segment.")
    sys.path[:0] = [str(ROOT / "engines" / args.runtime), str(ROOT / "experiments")]
    args.output.mkdir(parents=True)
    os.chdir(args.output)
    import torch
    from train import PPOTrainer, set_random_seed
    from train_mixture import TrainingDomain
    from config.config import PPOConfig, TrackingConfig, LoggingConfig

    torch.set_num_threads(args.threads)
    set_random_seed(args.seed)
    config = PPOConfig()
    for key, value in values.items():
        setattr(config, key, value)
    if args.structure:
        config.ablation_structure = args.structure
    if args.episodes is not None:
        config.num_episodes = args.episodes
    if args.max_frames is not None:
        config.max_frames_per_episode = args.max_frames
    tracking = TrackingConfig()
    tracking.observation_truth_mode = "label_blind"
    tracking.include_noise_detections = True
    logging = LoggingConfig()
    logging.log_dir = str(args.output / "logs")
    logging.save_dir = str(args.output / "checkpoints")
    domains = [TrainingDomain(path, 1.) for path in dict.fromkeys(schedule)] if schedule else None
    trainer = PPOTrainer(
        str(args.data), config, tracking, logging, torch.device(args.device),
        eval_data_path=str(args.validation),
        teacher_kl_checkpoint=str(args.teacher_checkpoint) if args.teacher_checkpoint else None,
        train_domains=domains, train_domain_schedule=schedule,
    )
    if args.initial_checkpoint:
        trainer.load_checkpoint(str(args.initial_checkpoint), load_optimizer=False,
                                reset_training_state=True)
    record = {"seed": args.seed, "runtime": args.runtime, "configuration": vars(config),
              "data": str(args.data), "validation": str(args.validation),
              "schedule": schedule, "device": args.device}
    (args.output / "configuration.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8")
    trainer.train(config.num_episodes, config.max_frames_per_episode)


if __name__ == "__main__":
    main()
