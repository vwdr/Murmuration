"""Record a command as a replayable, timed terminal transcript (asciicast v2)."""
import json
import pathlib
import subprocess
import sys
import time

name, *command = sys.argv[1:]
path = pathlib.Path("journey") / (name + ".cast")
with path.open("x") as out:
    def write(item):
        print(json.dumps(item), file=out, flush=True)
    write(dict(version=2, width=110, height=32, title=name))
    start = time.monotonic()
    def log(line):
        line = line.replace(str(pathlib.Path.home()), "~")
        print(line, end="", flush=True)
        write([round(time.monotonic()-start, 4), "o", line.replace("\n", "\r\n")])
    log("$ " + " ".join(command) + "\n")
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            log(line)
    log(f"Exit status {p.returncode}\n")
    sys.exit(p.returncode)
