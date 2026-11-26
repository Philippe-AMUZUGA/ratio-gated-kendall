"""Command-line interface for CSV inputs."""
import argparse
from dataclasses import asdict
import json
import math
import pandas as pd
from . import tau_g, tau_curve, g_star


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rgkendall")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("tau", "gstar", "curve"):
        sub = commands.add_parser(command)
        sub.add_argument("csv")
        sub.add_argument("--true", required=True)
        sub.add_argument("--pred", required=True)
        sub.add_argument("--scale", choices=("life", "log10"), default="log10")
        if command == "tau":
            sub.add_argument("--g", type=float, default=0.0)
        elif command == "gstar":
            sub.add_argument("--tau", type=float, required=True)
            sub.add_argument("--min-pairs", type=int, default=1)
        else:
            sub.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        frame = pd.read_csv(args.csv)
        a, b = frame[args.true], frame[args.pred]
        if args.command == "tau":
            result = asdict(tau_g(a, b, args.g, args.scale))
            result = {k: None if isinstance(v, float) and math.isnan(v) else v
                      for k, v in result.items()}
            print(json.dumps(result, allow_nan=False))
        elif args.command == "gstar":
            print(json.dumps(g_star(a, b, args.tau, args.min_pairs, args.scale)))
        else:
            tau_curve(a, b, scale=args.scale).to_csv(args.out, index=False)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
