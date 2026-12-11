#!/usr/bin/env bash
# Desktop launcher entry: run the control panel with the project's runtime Python.
D="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$D/../run_python.sh" "$D/control_panel.py" "$@"
