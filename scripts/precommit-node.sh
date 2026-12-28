#!/usr/bin/env bash
# Runs prettier or eslint on staged frontend/widget files, using the project's
# own pinned copies.
#
# Skips silently when node_modules is missing. A backend-only contributor should
# not have a commit blocked by a frontend toolchain they have never installed,
# and CI runs the same checks on every push regardless.
set -euo pipefail

tool="$1"; shift
[ "$#" -eq 0 ] && exit 0

status=0
for project in frontend widget; do
    # The files pre-commit passed that belong to this project.
    files=()
    for path in "$@"; do
        case "$path" in "$project"/*) files+=("${path#"$project"/}") ;; esac
    done
    [ "${#files[@]}" -eq 0 ] && continue

    # A directory is not enough: the Docker volume mount leaves an empty
    # node_modules behind on the host. Look for the tool itself.
    if [ ! -x "$project/node_modules/.bin/$tool" ]; then
        echo "skipping $tool for $project: not installed (run npm ci in $project)"
        continue
    fi

    case "$tool" in
        prettier) (cd "$project" && npx --no-install prettier --write "${files[@]}") || status=1 ;;
        eslint)   (cd "$project" && npx --no-install eslint --fix "${files[@]}") || status=1 ;;
        *) echo "unknown tool: $tool" >&2; exit 2 ;;
    esac
done
exit "$status"
