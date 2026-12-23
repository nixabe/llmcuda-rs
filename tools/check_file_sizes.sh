#!/usr/bin/env bash
# Lists source files longer than the limit that do not say why.
#
# The limit is 800 lines of code a file; aim for under 500. A file is
# allowed over it when splitting would separate what must be read together
# (one kernel, one table), and then says so in a comment that starts
# "Over 800 lines:". Tests do not count: neither files of them nor a
# `#[cfg(test)] mod` inside a file.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

limit=800
status=0
while IFS= read -r file; do
    lines=$(awk '
        gated && /^mod [a-z_0-9]+ \{/ { counting = 0 }
        { gated = ($0 == "#[cfg(test)]") }
        BEGIN { counting = 1 }
        counting { n++ }
        /^}/ && !counting { counting = 1 }
        END { print n + 0 }' "$file")
    if ((lines > limit)) && ! grep -q "Over $limit lines: " "$file"; then
        echo "$file: $lines lines, over $limit without a reason"
        status=1
    fi
done < <(git ls-files 'crates/*' |
    grep -E '\.(rs|cu|cuh|h|hpp|cpp|c)$' |
    grep -vE '(^|/)(tests|tests\.rs|benches)(/|$)|_tests\.rs$')
if ((status == 0)); then
    echo "ok: every source file is within $limit lines or says why not"
fi
exit $status
