"""Record a command as a replayable, timed terminal transcript (asciicast v2)."""
import json
import datetime
import shlex
import os
import pathlib
import subprocess
import sys
import time

name, *command = sys.argv[1:]
path = pathlib.Path("journey") / (name + ".cast")
with path.open("x") as out:
    def write(item):
        print(json.dumps(item), file=out, flush=True)
    now = datetime.datetime.now().astimezone()
    write(dict(version=2, width=110, height=32, title=name, timestamp=int(now.timestamp())))
    start = time.monotonic()
    def log(line):
        line = line.replace(str(pathlib.Path.home()), "~")
        try:
            print(line, end="", flush=True)
        except BrokenPipeError:
            # Keep capturing even if the viewer disconnects.
            with open(os.devnull, "w") as null:
                os.dup2(null.fileno(),sys.stdout.fileno())
        write([round(time.monotonic()-start, 4), "o", line.replace("\n", "\r\n")])
    log(now.isoformat() + "\n")
    log("$ " + shlex.join(command) + "\n")
    try:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
    except OSError as exc:
        log(f"{exc}\nExit status 127\n")
        sys.exit(127)
    with proc as p:
        for line in p.stdout:
            log(line)
    log(f"Exit status {p.returncode}\n")
    sys.exit(p.returncode)
