"""Launch V1 with python -m scripts.run_ann_v1."""
import argparse
import json
import sqlite3
from pathlib import Path

from src.ann_v1.checkpoint import UnknownRequest
from src.ann_v1.experiment import run
from src.ann_v1.protocol import PROFILES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('mock', 'live'), required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--profile', choices=PROFILES, default='addition')
    review = parser.add_mutually_exclusive_group()
    review.add_argument('--inspect-unknown', action='store_true')
    review.add_argument('--verify-unknown', type=Path, metavar='LOCAL_JSON')
    args = parser.parse_args(argv)
    if args.mode == 'live':
        parser.error('Live execution is not authorized; only the synthetic provider is available.')
    if (args.inspect_unknown or args.verify_unknown) and not args.resume:
        parser.error('Unknown request review requires --resume.')
    try:
        evidence = {} if args.inspect_unknown else None
        if args.verify_unknown:
            evidence = json.loads(args.verify_unknown.read_bytes())
            if not isinstance(evidence, dict) or not evidence:
                raise ValueError('A nonempty verification object is required.')
        summary = run(args.output, resume=args.resume, profile=args.profile, review=evidence)
    except (UnknownRequest, OSError, ValueError, TypeError, sqlite3.Error) as exc:
        parser.exit(1, f'V1 stopped: {exc}\n')
    print(json.dumps(summary, sort_keys=True))


if __name__ == '__main__':
    main()
