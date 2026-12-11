#!/bin/bash
# Runs selfcheck.py (see its header).  Usage: bash selfcheck/selfcheck.sh [--quick|--full] [--keep]
exec python3 -I -B "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/selfcheck.py" "$@"
