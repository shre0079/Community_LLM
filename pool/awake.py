"""Keeps a computer from falling asleep while it works for the pool."""
import ctypes
import shutil
import subprocess
import sys


class Awake:
    """Turn it on and off as often as you like. It ends with this program."""

    def __init__(self):
        self.on = False
        self._process: subprocess.Popen | None = None

    def set(self, on: bool) -> None:
        if on == self.on:
            return
        self.on = on
        if sys.platform == "win32":
            continuous, system = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(continuous | (system if on else 0))
        elif on:
            self._process = _blocker()
        elif self._process:
            self._process.terminate()
            self._process.wait()
            self._process = None


def _blocker() -> subprocess.Popen | None:
    import os

    if sys.platform == "darwin":
        argv = ["caffeinate", "-i", "-w", str(os.getpid())]
    elif shutil.which("systemd-inhibit") and shutil.which("tail"):
        argv = ["systemd-inhibit", "--what=idle:sleep", "--who=GPU pool", "--why=Serving the team's model",
                "tail", f"--pid={os.getpid()}", "-f", "/dev/null"]
    else:
        return None
    try:
        return subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None
