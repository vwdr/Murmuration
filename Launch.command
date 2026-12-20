#!/bin/zsh
set -eu
cd "$(dirname "$0")"
mkdir -p runs/render journey
export XDG_CACHE_HOME="$PWD/runs/cache" MPLCONFIGDIR="$PWD/runs/mpl"
if [[ -x .venv/bin/python ]]; then
  export PATH="$PWD/.venv/bin:$PATH"
elif [[ -x "$HOME/Documents/Statistical Teleodynamics/.venv/bin/python" ]]; then
  export PATH="$HOME/Documents/Statistical Teleodynamics/.venv/bin:$PATH"
  export PYTHONDONTWRITEBYTECODE=1
fi
tag="$(date +%Y%m%d-%H%M%S)-$$"
if command -v clang++ >/dev/null && [[ ! -e runs/render/raster.dylib || raster.cpp -nt runs/render/raster.dylib ]]; then
  python3 record.py "replay-$tag-render" clang++ -std=c++17 -O3 -dynamiclib raster.cpp -o runs/render/raster.dylib || echo "Using the Python renderer"
fi
if python3 record.py "replay-$tag" python3 -u flight.py "$@"; then
  exit 0
else
  player_rc=$?
fi
if (( $# != 0 )); then exit "$player_rc"; fi
echo "Desktop window unavailable (status $player_rc). Exporting all six views instead."
MPLBACKEND=Agg python3 record.py "replay-$tag-frames" python3 flight.py --frames --export runs/flight.json
echo "Frames saved in $PWD/runs/render. Movie preview: $PWD/evidence/guidance/observatory.mp4"
