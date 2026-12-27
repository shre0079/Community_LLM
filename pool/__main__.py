"""Command line: `python -m pool manager` on one computer, `python -m pool join <link>` on the others."""
import argparse
import asyncio
import contextlib
import getpass
import logging
import platform
import signal
import sys
from pathlib import Path

from pool import __version__
from pool.engine import EngineError
from pool.screen import Problem

HOME = Path.home() / ".gpu-pool"


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pool", description="Share your team's GPUs to run one open model.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    manager = commands.add_parser("manager", help="run the manager app: accept machines and choose the model")
    manager.add_argument("--name", default="GPU pool", help="what the pool is called")
    manager.add_argument("--address", help="how other machines reach this computer (default: its own address)")
    manager.add_argument("--port", type=int, default=7443, help="encrypted port for the machines (default 7443)")
    manager.add_argument("--ui-port", type=int, default=7400, help="port of the screen on this computer (default 7400)")

    join = commands.add_parser("join", help="ask to join a pool, then take part in it")
    join.add_argument("link", help="the join link from the manager, starting with pool://")
    join.add_argument("--name", default=platform.node() or "My machine", help="what the manager sees")
    run = commands.add_parser("run", help="take part again in the pool this machine joined")
    for command in (join, run):
        command.add_argument("--port", type=int, default=7444, help="encrypted port for the other machines (default 7444)")
        command.add_argument("--ui-port", type=int, default=7500, help="port of the screen on this computer (default 7500)")
        command.add_argument("--hardware", type=Path, help=argparse.SUPPRESS)  # for tests

    backup = commands.add_parser("backup", help="save the manager's members and settings to an encrypted file")
    backup.add_argument("file", type=Path)
    restore = commands.add_parser("restore", help="bring a backup back on a new manager computer")
    restore.add_argument("file", type=Path)
    for command, folder in ((manager, "manager"), (backup, "manager"), (restore, "manager"), (join, "machine"), (run, "machine")):
        command.add_argument("--dir", type=Path, default=HOME / folder, help=f"where to keep files (default {HOME / folder})")
    return parser


async def start(args: argparse.Namespace) -> None:
    if args.command == "manager":
        from pool.hardware import local_address
        from pool.manager import Manager

        await Manager(args.dir, args.name, args.address or local_address(), args.port, args.ui_port).run()
    else:
        from pool.agent import Agent, Options

        agent = Agent(Options(args.dir, args.port, args.ui_port, args.hardware))
        if args.command == "join":
            await agent.join(args.link, args.name)
        await agent.run()


async def until_stopped(args: argparse.Namespace) -> None:
    """Runs until Ctrl+C or a request to end, then closes everything in order."""
    task = asyncio.current_task()
    with contextlib.suppress(NotImplementedError):  # Windows
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    with contextlib.suppress(asyncio.CancelledError):
        await start(args)


def save(args: argparse.Namespace) -> None:
    from pool.backup import export_backup, import_backup

    if args.command == "restore":
        import_backup(args.file.read_bytes(), getpass.getpass("Password of this backup: "), args.dir)
        print("Done. Start the manager app now. If its address changed, machines need the new join link.")
        return
    password = getpass.getpass("Choose a password for the backup: ")
    if len(password) < 10:
        raise Problem("Use at least 10 characters. Anyone with this file and its password controls the pool.")
    if getpass.getpass("Again: ") != password:
        raise Problem("The two passwords are not the same.")
    from pool.ca import write_private

    write_private(args.file, export_backup(args.dir, password))
    print(f"Saved to {args.file}.")


def main() -> int:
    args = arguments().parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        if args.command in ("backup", "restore"):
            save(args)
        else:
            with contextlib.suppress(KeyboardInterrupt):
                asyncio.run(until_stopped(args))
        return 0
    except (Problem, EngineError, ValueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
