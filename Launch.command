#!/bin/zsh
set -eu
cd "$(dirname "$0")"
mkdir -p runs journey
export XDG_CACHE_HOME="$PWD/runs/cache" MPLCONFIGDIR="$PWD/runs/mpl"
if [[ -x .venv/bin/python ]]; then
  export PATH="$PWD/.venv/bin:$PATH"
elif [[ -x "$HOME/Documents/Statistical Teleodynamics/.venv/bin/python" ]]; then
  export PATH="$HOME/Documents/Statistical Teleodynamics/.venv/bin:$PATH"
  export PYTHONDONTWRITEBYTECODE=1
fi
python3 record.py "replay-$(date +%Y%m%d-%H%M%S)-$$" python3 replay.py --models warm11 survey11 --seed 30000 "$@"
