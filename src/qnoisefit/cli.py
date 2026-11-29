"""Command-line entry points; local file paths live in configuration files."""
import argparse
from pathlib import Path


def main():
    """Run the local command-line interface using process arguments.

    Returns
    -------
    int
        Zero on successful model listing or fitting.

    Raises
    ------
    FileExistsError
        The output path already exists.
    SystemExit
        Argument parsing displays help or rejects an invalid command line.
    ValueError
        The sample or model name is invalid, or serialization encounters NaN.
    OSError
        A local sample cannot be read or the output cannot be written.
    """
    parser = argparse.ArgumentParser(prog="qnoisefit")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser('models', help='List the general bounded-model registry')
    fit = sub.add_parser('fit', help='Fit a model to a 1-D .npy bounded error sample')
    fit.add_argument('--samples', required=True)
    fit.add_argument('--model', default='beta')
    fit.add_argument('--output', required=True)
    args = parser.parse_args()
    from .stats import registry
    if args.command == 'models':
        print('\n'.join(registry.names))
        return 0
    import numpy as np
    from .io import save_json
    result = registry.fit(args.model, np.load(args.samples, allow_pickle=False))
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    save_json(output, result.to_dict())
    return 0

