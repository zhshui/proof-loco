"""Replay paired real and virtual stair courses with the same grass and riser height."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go2-root", type=Path, required=True)
    parser.add_argument("--go2-usd", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--replicas", type=int, default=4)
    controller = parser.add_mutually_exclusive_group(required=True)
    controller.add_argument("--checkpoint", type=Path)
    controller.add_argument("--expert", choices=("blind", "visual"))
    args = parser.parse_args()

    common = [sys.executable, "-u", str(Path(__file__).with_name("run_dagger.py")),
              "--go2-root", str(args.go2_root), "--go2-usd", str(args.go2_usd),
              "--scenes", "grass_stairs", "grass_fake_stairs", "--visible-reliability",
              "--replicas", str(args.replicas), "--steps", "420"]
    if args.checkpoint:
        common.extend(("--mode", "evaluate", "--experiment", "dagger_reliability", "--student-only",
                       "--student-checkpoint", str(args.checkpoint)))
    else:
        common.extend(("--mode", "expert", "--expert", args.expert))

    def evaluate(index_speed):
        index, speed = index_speed
        seed = args.seed + index * args.replicas
        output = args.output / f"speed-{speed}"
        output.mkdir(parents=True, exist_ok=True)
        with (output / "run.log").open("w") as log:
            subprocess.run(common + ["--output", str(output), "--speed", str(speed), "--seed", str(seed)],
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        if args.checkpoint:
            rows = json.loads((output / "heldout-evaluation.json").read_text())["dagger_reliability"]
        else:
            rows = json.loads((output / "expert-evaluation.json").read_text())
        expected = [(scene, offset) for offset in range(seed, seed + args.replicas)
                    for scene in ("grass_stairs", "grass_fake_stairs")]
        actual = [(row["scene"], row["geometry_seed"]) for row in rows]
        if actual != expected:
            raise RuntimeError(f"Incomplete paired rollout at {speed} m/s: {actual}")
        for real, virtual in zip(rows[::2], rows[1::2], strict=True):
            geometry = real["grass_stair_geometry"]
            if geometry != virtual["grass_stair_geometry"] or geometry["crest_m"] >= geometry["grass_min_m"]:
                raise RuntimeError(f"Mismatched grass stair heights at {speed} m/s: {geometry}")
        for row in rows:
            row["command_speed_mps"] = speed
        print(speed, sum(row["success"] for row in rows), "/", len(rows), flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(evaluate, enumerate((0.55, 0.65, 0.75, 0.85, 0.95))))
    destination = args.output / "episodes.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps([row for batch in results for row in batch], indent=2) + "\n")
    temporary.replace(destination)


if __name__ == "__main__":
    main()
