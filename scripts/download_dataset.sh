#!/usr/bin/env bash
set -euo pipefail

# Downloads the HouseAccount pricing sample CSV to data/raw/.
# Source: Google Sheets export from the project brief.

DEST="data/raw/houseaccount_pricing_sample.csv"
SHEET_ID="1B1tZILEPD1i_HSkd5rzgPJJYNPaRyBXzs3K3fA9j9pU"
GID="1788027344"
URL="https://docs.google.com/spreadsheets/d/${SHEET_ID}/export?format=csv&gid=${GID}"

mkdir -p "$(dirname "$DEST")"

if [[ -f "$DEST" ]]; then
  echo "Dataset already exists at $DEST. Delete it to re-download."
  exit 0
fi

echo "Downloading dataset → $DEST"
curl -fsSL --output "$DEST.tmp" "$URL"

# Sanity check: must have header and >1000 lines
LINE_COUNT=$(wc -l < "$DEST.tmp")
if [[ "$LINE_COUNT" -lt 1000 ]]; then
  echo "Download produced only $LINE_COUNT lines; expected >1000. Aborting." >&2
  rm "$DEST.tmp"
  exit 1
fi

mv "$DEST.tmp" "$DEST"
echo "Wrote $DEST ($LINE_COUNT lines)"
