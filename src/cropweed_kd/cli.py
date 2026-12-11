"""Command line interface: ``cropweed-kd <command> [options]``.

Each command is the ``main(argv)`` of one module, imported only when that command runs, so
data commands do not pay for importing torch.
"""

from __future__ import annotations

import importlib
import sys

COMMANDS: dict[str, tuple[str, str]] = {
    "convert-phenobench": (
        "cropweed_kd.data.convert.phenobench_fiftyone",
        "convert the Voxel51 PhenoBench export to the official layout",
    ),
    "make-splits": ("cropweed_kd.data.splits", "make or check the pre-registered PhenoBench subsets"),
    "fetch-phenobench": (
        "cropweed_kd.data.fetch",
        "download, convert and verify PhenoBench against the manifest",
    ),
    "smoke": ("cropweed_kd.runtime.smoke", "GPU smoke checks (bf16, torch.compile, SDPA)"),
    "evaluate": (
        "cropweed_kd.eval.panoptic",
        "PhenoBench metrics of a prediction folder, like phenobench-eval",
    ),
    "wheels": ("cropweed_kd.runtime.wheels", "build, store, install and check the compiled extensions"),
    "mask2former": (
        "cropweed_kd.frameworks.detectron2.mask2former",
        "train or probe Mask2Former on PhenoBench with the authors' trainer",
    ),
    "task": ("cropweed_kd.runtime.tasks", "run a named job end to end and upload its report"),
}


def usage() -> str:
    width = max(map(len, COMMANDS))
    lines = ["usage: cropweed-kd <command> [options]", "", "commands:"]
    lines += [f"  {name:<{width}}  {help_}" for name, (_, help_) in COMMANDS.items()]
    lines += ["", "Run 'cropweed-kd <command> --help' for the options of a command."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in {"-h", "--help"}:
        print(usage())
        return 0
    if args[0] in {"-V", "--version"}:
        from cropweed_kd import __version__

        print(__version__)
        return 0
    if args[0] not in COMMANDS:
        print(f"cropweed-kd: unknown command {args[0]!r}\n\n{usage()}", file=sys.stderr)
        return 2
    module = importlib.import_module(COMMANDS[args[0]][0])
    code: int = module.main(args[1:])
    return code


if __name__ == "__main__":
    sys.exit(main())
