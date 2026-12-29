#!/bin/bash
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1 MPLCONFIGDIR="$PWD/.mplconfig"
if [ -x .venv/bin/python ]; then
    .venv/bin/python experiment_gui.py && exit 0
fi
echo "Check the error above or run install_mac.command first."
read -r -p "Press Enter to close."
exit 1
