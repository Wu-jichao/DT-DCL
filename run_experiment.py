"""Run DT-DCL on externally supplied source and target MATLAB files."""

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn

from dtdcl.config import ExperimentConfig
from dtdcl.data.matlab import make_loaders
from dtdcl.engine.training import train
from dtdcl.reporting.csv_logs import epoch_logger, write_final_summary
from dtdcl.reporting.plots import plot_learning_curves


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Source MATLAB file.")
    parser.add_argument("--target", type=Path, required=True, help="Target MATLAB file.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "example.json")
    parser.add_argument("--output", type=Path, required=True, help="A new output directory.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    config = ExperimentConfig.from_json(args.config)

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    cudnn.benchmark, cudnn.deterministic = False, True
    loaders = make_loaders(args.source, args.target, config.batch_size)
    counts = dict(zip(("source_train", "target_train", "target_test"),
                      (len(loader.dataset) for loader in loaders)))
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(config=asdict(config), source_file=args.source.name, target_file=args.target.name,
                    split_sizes=counts, device=str(device), python=platform.python_version(),
                    torch=torch.__version__, cuda=torch.version.cuda, cudnn=cudnn.version())
    with (output / "run_config.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")

    print(f"DT-DCL {config.task} | {device} | split sizes: {counts}")
    runs = []
    with epoch_logger(output / "loss_runs.csv", config, args.target.name, counts["target_test"]) as record:
        for seed in config.seeds:
            print(f"Seed {seed}")
            rows = []

            def log_epoch(epoch, metrics):
                rows.append(record(seed, epoch, metrics))

            train(config, loaders, device, seed, log_epoch)
            runs.append(rows)
            print(f"Seed {seed} | final target test accuracy: {rows[-1]['test_accuracy']:.2f}%")
    write_final_summary(output / "task_summary.csv", config.task, runs)
    plot_learning_curves(output, config, runs)
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
