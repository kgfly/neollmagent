#!/usr/bin/env bash
# Wrap the `neo` binary and its docs in a .dmg using only tools that ship with
# macOS (hdiutil), so no paid tooling or Apple account is needed.
#
# Expects (from package.yml):
#   VERSION  release version without the leading v, e.g. 1.2.3
#   ARCH     amd64 | arm64
#   incoming/  containing the .tar.gz produced by build-matrix.yml
#
# The result is UNSIGNED and NOT notarized. Gatekeeper will warn on first
# launch; the README documents the `xattr -c` workaround.
set -euo pipefail

: "${VERSION:?VERSION must be set}"
: "${ARCH:?ARCH must be set}"

APP_NAME="NeoLLMAgent"
DMG="dist/neollmagent_${VERSION}_darwin_${ARCH}.dmg"

rm -rf build dist
mkdir -p build dist

echo "==> Extracting the archive"
mkdir -p build/neo
tar xzf incoming/*.tar.gz --strip-components=1 -C build/neo
chmod +x build/neo/neo

echo "==> Staging the disk image"
STAGE="build/dmg-root"
mkdir -p "${STAGE}"
cp build/neo/neo "${STAGE}/neo"
cp build/neo/README.md build/neo/LICENSE "${STAGE}/" 2>/dev/null || true
if [ -d build/neo/docs ]; then
  cp -R build/neo/docs "${STAGE}/"
fi

# `neo` is a command-line tool, so the image ships a one-click helper that puts
# it on PATH -- dragging a bare binary into /usr/local/bin is not possible from
# Finder, which hides that directory.
cat > "${STAGE}/Install neo.command" <<'SCRIPT'
#!/bin/bash
# Copies the `neo` binary next to this script into /usr/local/bin.
set -euo pipefail
cd "$(dirname "$0")"
echo "Installing neo into /usr/local/bin (you may be asked for your password)…"
sudo install -m 0755 neo /usr/local/bin/neo
echo "Done. Try: neo --version"
read -r -p "Press Return to close this window. " _
SCRIPT
chmod +x "${STAGE}/Install neo.command"

echo "==> Building ${DMG}"
hdiutil create \
  -volname "${APP_NAME}" \
  -srcfolder "${STAGE}" \
  -ov -format UDZO \
  "${DMG}"

echo "==> Done"
ls -lh "${DMG}"
