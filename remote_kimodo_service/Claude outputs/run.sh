#!/usr/bin/env bash
# Start the Kimodo stack in the foreground of this SSH session.
# Like the venv version, it stops on Ctrl+C or when you log out: containers would
# otherwise outlive the session, so the trap takes them down. No restart policy.
#
#   ./run.sh            start (builds the image the first time)
#   ./run.sh --build    rebuild the image first (after changing ~/kimodo-src or requirements.txt)

set -euo pipefail
cd "$(dirname "$0")"

export HOST_UID="$(id -u)" HOST_GID="$(id -g)"

cleanup() {
    trap - EXIT HUP INT TERM
    echo "stopping Kimodo containers ..."
    docker compose down --timeout 10 >/dev/null 2>&1 || true
}
trap cleanup EXIT HUP INT TERM

docker compose up --abort-on-container-exit "$@"
