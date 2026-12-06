#!/usr/bin/env bash
# make_release.sh NAME BUILD_DIR TOOLCHAIN_DIR [GEOMETRY]
#
# Freeze one engine build into release/NAME: the engine programs and the libraries they load (copied, not linked),
# the server (serve/), the tools, the engine's data files, llama.cpp's gguf-py, a Python venv, BUILDINFO and
# MANIFEST.sha256.  Nothing in the release points back into engine/ or the build folder, so later builds cannot
# change what a running server uses.  install.sh calls this; you rarely need to run it by hand.
#
#   NAME           release folder name, e.g. xpuway-1.0
#   BUILD_DIR      the CMake build folder (holds xestrata-engine, xestrata-vision, ...)
#   TOOLCHAIN_DIR  the DPC++ install the engine was built with (holds lib/libsycl.so.*)
#   GEOMETRY       the model shape the engine was compiled for (default flash_next)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
N=${1:?usage: make_release.sh NAME BUILD_DIR TOOLCHAIN_DIR [GEOMETRY]}
B=$(cd "${2:?build dir}" && pwd -P)
TC=$(cd "${3:?toolchain dir}" && pwd -P)
G=${4:-flash_next}
E="$HERE/engine"
D="$HERE/release/$N"
PY=${PYTHON:-python3}

[ -e "$D" ] && { echo "release/$N exists: not overwriting (remove it first to rebuild)" >&2; exit 1; }
[ -x "$B/xestrata-engine" ] || { echo "$B/xestrata-engine not found: build the engine first" >&2; exit 1; }

mkdir -p "$D/engine/lib"
for x in xestrata-engine xestrata-vision xestrata-image xestrata-device; do
    [ -f "$B/$x" ] && install -m 755 "$B/$x" "$D/engine/$x"
done
ln -s xestrata-engine "$D/engine/strata"

# The libraries the programs load: oneDNN from the build, the SYCL runtime and its Level Zero adapters from the
# toolchain.  The programs' RPATH is set to $ORIGIN/lib so they find them there.
shopt -s nullglob
for f in "$B"/onednn/lib/libdnnl.so* \
         "$TC"/lib/libsycl.so* "$TC"/lib/libumf.so* "$TC"/lib/libur_loader.so* \
         "$TC"/lib/libur_adapter_level_zero*.so*; do
    case "$f" in *-gdb.py) continue ;; esac
    cp -L "$f" "$D/engine/lib/$(basename "$f")"
done
shopt -u nullglob
RP=$(mktemp --suffix=.cmake)
trap 'rm -f "$RP"' EXIT
echo 'file(RPATH_SET FILE "${F}" NEW_RPATH "$ORIGIN/lib")' > "$RP"
for x in "$D"/engine/xestrata-*; do
    if command -v patchelf >/dev/null; then      # patchelf can add an RPATH to a program that has none
        patchelf --set-rpath '$ORIGIN/lib' "$x" || echo "warning: could not set the RPATH of $x" >&2
    else
        "${CMAKE:-cmake}" -DF="$x" -P "$RP" || echo "warning: could not set the RPATH of $x" >&2
    fi
done
missing=$(for x in "$D"/engine/xestrata-*; do ldd "$x" 2>/dev/null | grep 'not found' || true; done | sort -u)
if [ -n "$missing" ]; then
    echo "warning: libraries not found for the engine programs:" >&2
    echo "$missing" >&2
fi

rsync -a --exclude __pycache__ --exclude '*.pyc' "$E/serve/" "$D/serve/"
rsync -a --exclude __pycache__ --exclude '*.pyc' "$E/tools/" "$D/tools/"
rsync -a "$E/data/" "$D/data/"
if [ -d "$E/third_party/main/llama.cpp/gguf-py" ]; then
    mkdir -p "$D/third_party/main/llama.cpp"
    rsync -a --exclude __pycache__ "$E/third_party/main/llama.cpp/gguf-py/" "$D/third_party/main/llama.cpp/gguf-py/"
fi
cp "$E/requirements.txt" "$D/"

echo "release/$N: creating the Python venv ..."
"$PY" -m venv "$D/.venv"
"$D/.venv/bin/python" -m pip install --quiet --upgrade pip
"$D/.venv/bin/python" -m pip install --quiet -r "$D/requirements.txt"

VERSION=$(cat "$HERE/VERSION" 2>/dev/null || echo unknown)
{
    echo "release:      $N ($(date -Is))"
    echo "xpuway:       $VERSION"
    echo "engine:       $(sha256sum "$D/engine/xestrata-engine" | cut -c1-64)"
    echo "engine says:  $(LD_LIBRARY_PATH="$D/engine/lib" "$D/engine/xestrata-engine" --version 2>/dev/null | head -1)"
    echo "source:       engine/ (XeStrata xe0.2.20-1 + XeMaya + XPUWay patches)"
    echo "compiler:     $("$TC/bin/clang++" --version 2>/dev/null | head -1), free mode"
    echo "geometry:     $G"
    # what xpuway may offer for this release (xpuway release_has): the engine's own strings tell
    F=""
    grep -q STRATA_SHARE_PIECE "$D/engine/xestrata-engine" && F="$F shared-pass"
    echo "features:    $F"
} > "$D/BUILDINFO"
( cd "$D" && find engine serve tools data -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256 )
echo "release/$N:"
cat "$D/BUILDINFO"
du -sh "$D"
