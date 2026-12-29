#!/bin/bash
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
for py in /Library/Frameworks/Python.framework/Versions/{3.12,3.11,3.10,3.9}/bin/python3 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 python3; do
    if "$py" install.py --check 2>/dev/null; then
        "$py" install.py && exit 0
        echo "Installation failed. Check the error above."
        read -r -p "Press Enter to close."
        exit 1
    fi
done
echo "Install Python 3.12 (64-bit) from python.org first."
read -r -p "Press Enter to close."
exit 1
