#!/usr/bin/env bash
# Copies repo-relative paths (data, run directories) from the AMD desktop into this checkout.
#
#   ./pull-from-amd.sh long_data/pit_5m_stream_N1469.bin training/ntp_mtp_runs/ntp_mtp_v13b_pw80_intra_2022
#
# The link is the bottleneck (both machines on Wi-Fi, about 6 MB/s through the access point; extra
# streams do not help), so the transfer compresses with zstd (about 1.4x on the bar streams) and
# resumes partial files after an interruption. Set AMD_HOST/AMD_REPO to override the source.
set -euo pipefail

host="${AMD_HOST:-amd}"
remote_repo="${AMD_REPO:-Documents/repositories/trading_bot_0}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

[[ $# -gt 0 ]] || { sed -n '2,4p' "$0" >&2; exit 2; }
cd "$repo_root"
for path in "$@"; do
    path="${path%/}"
    mkdir -p "$(dirname "$path")"
    rsync -a --partial --info=progress2 --compress --compress-choice=zstd --compress-level=3 \
        "$host:$remote_repo/$path" "$(dirname "$path")/"
done
