"""Generate synthetic reaching sessions with a choice of spike observation model."""

import argparse
from pathlib import Path

from dataprocessing.io import DEFAULT_OUTPUT_DIR, ensure_dir, save_json, write_csv
from .simulator import SimulationConfig, save_sim_session, simulate_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "synthetic")
    parser.add_argument("--sessions", type=int, default=10)
    parser.add_argument("--trials", type=int, default=96)
    parser.add_argument("--neurons", type=int, default=512)
    parser.add_argument("--observation", choices=("negative_binomial", "poisson"), default="negative_binomial")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.sessions, args.trials, args.neurons) < 1:
        parser.error("Sessions, trials, and neurons must be positive.")
    cfg = SimulationConfig(
        n_sessions=args.sessions, trials_per_session=args.trials, n_neurons=args.neurons,
        observation_model=args.observation, seed=args.seed,
    )
    out = ensure_dir(args.output_dir)
    rows = []
    for index in range(cfg.n_sessions):
        session = simulate_session(cfg, index)
        name = session["session"]
        save_sim_session(out / f"{name}.npz", session, cfg)
        rows.append({"session": name, "quality_class": session["quality_class"]})
        print(name, flush=True)
    save_json(out / "simulator_config.json", cfg.to_dict())
    write_csv(out / "manifest.csv", rows)


if __name__ == "__main__":
    main()
