"""Command-line interface for CSV inputs."""
import argparse
from dataclasses import asdict
import json
import math
import sys
import pandas as pd
from . import tau_g, tau_curve, g_star, ordering_reliability, ratio_for_reliability

HELP = {
    "tau": "ratio-gated agreement tau_g at one measured gate",
    "gstar": "smallest measured gate g* reaching a tau_g target",
    "curve": "tau_g at every observed measured gate (CSV)",
    "reliability": "ordering reliability R(r) at predicted ratios (CSV)",
    "rstar": "smallest predicted ratio r* reaching a reliability P",
}


def _null(value):
    return None if isinstance(value, float) and math.isnan(value) else value


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rgkendall")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in HELP:
        sub = commands.add_parser(command, help=HELP[command])
        sub.add_argument("csv")
        sub.add_argument("--true", required=True)
        sub.add_argument("--pred", required=True)
        sub.add_argument("--scale", choices=("life", "log10"), default="log10")
        if command == "tau":
            sub.add_argument("--g", type=float, default=0.0)
        elif command == "gstar":
            sub.add_argument("--tau", type=float, required=True)
            sub.add_argument("--min-pairs", type=int, default=1)
        elif command == "curve":
            sub.add_argument("--out", required=True)
        else:
            if command == "reliability":
                sub.add_argument("--ratios", type=float, nargs="+", required=True)
                sub.add_argument("--out", help="CSV file (default: standard output)")
            else:
                sub.add_argument("--reliability", type=float, required=True)
                sub.add_argument("--min-pairs", type=int, default=50)
            sub.add_argument("--groups", help="column of cluster labels for the bootstrap")
            sub.add_argument("--n-boot", type=int, help="bootstrap replicates (none by default)")
            sub.add_argument("--level", type=float, default=0.95)
            sub.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        frame = pd.read_csv(args.csv)
        a, b = frame[args.true], frame[args.pred]
        if args.command == "tau":
            result = {k: _null(v) for k, v in asdict(tau_g(a, b, args.g, args.scale)).items()}
            print(json.dumps(result, allow_nan=False))
        elif args.command == "gstar":
            print(json.dumps(g_star(a, b, args.tau, args.min_pairs, args.scale)))
        elif args.command == "curve":
            tau_curve(a, b, scale=args.scale).to_csv(args.out, index=False)
        else:
            groups = frame[args.groups] if args.groups else None
            options = dict(scale=args.scale, groups=groups, n_boot=args.n_boot,
                           level=args.level, seed=args.seed)
            if args.command == "reliability":
                table = ordering_reliability(a, b, args.ratios, **options)
                table.to_csv(args.out if args.out else sys.stdout, index=False,
                             lineterminator="\n")
            else:
                result = ratio_for_reliability(a, b, args.reliability, args.min_pairs, **options)
                result = {k: _null(v) for k, v in asdict(result).items()}
                print(json.dumps(result, allow_nan=False))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
