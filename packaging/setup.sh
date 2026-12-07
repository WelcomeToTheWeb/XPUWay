#!/usr/bin/env bash
# XeWay's packaged installer (it runs from the unpacked xeway-VERSION-linux-x86_64.run; build_package.sh makes it).
# One installer for Linux on its own and for Linux inside Windows' WSL2: the engines come prebuilt, nothing compiles.
#
#   sh xeway-VERSION-linux-x86_64.run              check this machine, install or upgrade, link the xeway command
#   sh xeway-...run --deps                         also install missing system packages (apt; asks for sudo)
#   sh xeway-...run --check                        only check this machine; change nothing
#   sh xeway-...run --prefix DIR                   install into DIR (default ~/.local/share/xeway)
#   sh xeway-...run --router                       also turn on the router: one address for every model, on the
#                                                   network (Windows reaches it at http://localhost:32123)
#   sh xeway-...run --uninstall [--purge]          remove the program and the link (--purge: also your configs and
#                                                   presets; downloaded models in ~/.local/share/xestrata always stay)
#   sh xeway-...run --yes                          answer yes to the questions (for scripts: the Windows installer)
#
# An upgrade keeps configs/ and presets/ and every release already installed (a model keeps running the engine it
# was set up with until xeway moves it on); it replaces the program files and adds the new releases.
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"      # the unpacked package
VERSION="$(cat "$SRC/VERSION")"
PREFIX="${XEWAY_PREFIX:-${XPUWAY_PREFIX:-$HOME/.local/share/xeway}}"   # (XPUWAY_PREFIX: the name before 2026-12-07)
OLD_PREFIX="$HOME/.local/share/xpuway"                                 # where XPUWay installed by default
BIN="$HOME/.local/bin"
DO_CHECK_ONLY=0 DEPS=0 ROUTER=0 UNINSTALL=0 PURGE=0 YES=0

say()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
ok()   { printf '  \033[32mok\033[0m   %s\n' "$*"; }
bad()  { printf '  \033[31mmiss\033[0m %s\n' "$*"; }
warn() { printf '  \033[33mnote\033[0m %s\n' "$*"; }
die()  { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }
ask()  { [ "$YES" -eq 1 ] && return 0; local a; read -r -p "$1 [y/N] " a </dev/tty || return 1; [[ "$a" =~ ^[yY] ]]; }

while [ $# -gt 0 ]; do
    case "$1" in
        --check)     DO_CHECK_ONLY=1 ;;
        --deps)      DEPS=1 ;;
        --prefix)    PREFIX="$(realpath -m "${2:?--prefix needs a folder}")"; shift ;;
        --router)    ROUTER=1 ;;
        --uninstall) UNINSTALL=1 ;;
        --purge)     PURGE=1 ;;
        --yes|-y)    YES=1 ;;
        -h|--help)   sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)           die "unknown option $1 (see --help)" ;;
    esac
    shift
done

# ---------------------------------------------------------------------------------------------------------------------
# Uninstall
# ---------------------------------------------------------------------------------------------------------------------
if [ "$UNINSTALL" -eq 1 ]; then
    if ! { [ -f "$PREFIX/VERSION" ] && [ -f "$PREFIX/xeway" ]; }; then
        # only configs and presets left from an earlier uninstall: --purge removes those
        if [ "$PURGE" -eq 1 ] && [ -d "$PREFIX/configs" ] && [ -z "$(ls -A "$PREFIX" | grep -vxE 'configs|presets')" ]; then
            ask "Delete your configs and presets in $PREFIX?" || die "left as it is"
            rm -rf "$PREFIX"; ok "removed $PREFIX"; exit 0
        fi
        die "no XeWay installed in $PREFIX (--prefix DIR?)"
    fi
    say "Removing XeWay $(cat "$PREFIX/VERSION") from $PREFIX"
    # only what THIS install runs: `xeway stop` alone stops every model server on the machine (another checkout's
    # too), so the servers whose config is in $PREFIX/configs, and the router if it runs from $PREFIX
    python3 - "$PREFIX" <<'PY' || true
import importlib.machinery, importlib.util, os, sys
prefix = os.path.realpath(sys.argv[1])
loader = importlib.machinery.SourceFileLoader("xeway_cli", os.path.join(prefix, "xeway"))
spec = importlib.util.spec_from_loader("xeway_cli", loader)
X = importlib.util.module_from_spec(spec)
loader.exec_module(X)
for sv in X.servers():
    if sv.get("config") and os.path.realpath(sv["config"]).startswith(os.path.join(prefix, "configs") + os.sep):
        X.stop(only=sv, say=lambda m: print("  " + m))
r = X.router_proc()
if r is not None:
    try:
        argv = open(f"/proc/{r['pid'] if isinstance(r, dict) else r}/cmdline", "rb").read().split(b"\0")
    except OSError:
        argv = []
    if any(os.path.realpath(a.decode(errors="replace")) == os.path.join(prefix, "xeway") for a in argv if a):
        X.stop_router(say=lambda m: print("  " + m))
PY
    if [ -L "$BIN/xeway" ] && [ "$(readlink "$BIN/xeway")" = "$PREFIX/xeway" ]; then rm -f "$BIN/xeway"; ok "removed $BIN/xeway"; fi
    if [ -L "$BIN/xpuway" ] && [ "$(readlink "$BIN/xpuway")" = "$PREFIX/xeway" ]; then rm -f "$BIN/xpuway"; ok "removed $BIN/xpuway"; fi
    if [ "$PURGE" -eq 1 ]; then
        ask "Delete $PREFIX entirely, your configs and presets too?" || die "left as it is"
        rm -rf "$PREFIX"
        ok "removed $PREFIX"
    else
        if [ -f "$PREFIX/.installed-files" ]; then
            while IFS= read -r f; do rm -f "$PREFIX/$f"; done < "$PREFIX/.installed-files"
        fi
        rm -rf "$PREFIX/release" "$PREFIX/.installed-files"
        find "$PREFIX" -depth -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
        find "$PREFIX" -depth -type d -empty ! -path "$PREFIX/configs" ! -path "$PREFIX/presets" -delete 2>/dev/null || true
        ok "removed the program and its engines; kept $PREFIX/configs and $PREFIX/presets (--purge removes them)"
    fi
    [ -d "$HOME/.local/share/xestrata" ] && warn "downloaded models stay in ~/.local/share/xestrata ($(du -sh "$HOME/.local/share/xestrata" 2>/dev/null | cut -f1)); delete that folder to free the space"
    exit 0
fi

echo "XeWay $VERSION installer"

# ---------------------------------------------------------------------------------------------------------------------
# 1. Checks: the same for native Linux and WSL2, except how the GPU is reached
# ---------------------------------------------------------------------------------------------------------------------
WSL=0
if grep -qiE 'microsoft|wsl' /proc/sys/kernel/osrelease 2>/dev/null || [ -e /dev/dxg ]; then WSL=1; fi
PKGS=()
FAIL=0

say "Checking this machine ($( [ $WSL -eq 1 ] && echo "Linux in Windows' WSL2" || echo "Linux" ))"
[ "$(uname -m)" = x86_64 ] && ok "x86-64" || { bad "an x86-64 machine is required"; FAIL=1; }
GLIBC="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
if [ -n "$GLIBC" ] && [ "$(printf '%s\n2.43\n' "$GLIBC" | sort -V | head -1)" = 2.43 ]; then ok "glibc $GLIBC"
else bad "glibc ${GLIBC:-?}: the engines need 2.43 or newer (Ubuntu 26.04, Fedora 44 or newer)"; FAIL=1; fi
grep -qw avx2 /proc/cpuinfo && ok "CPU has AVX2" || { bad "the CPU lacks AVX2 (required)"; FAIL=1; }
RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
if [ "$RAM_GB" -ge 60 ]; then ok "RAM ${RAM_GB} GiB"
elif [ "$RAM_GB" -ge 30 ]; then warn "RAM ${RAM_GB} GiB: enough for the one-card models (Qwen4-35B, Qwen3.6); Flash-Next wants 48 GB or more"
else warn "RAM ${RAM_GB} GiB: small - see MODELS.md for what fits"; fi
if [ $WSL -eq 1 ]; then
    [ "$RAM_GB" -lt 48 ] && warn "WSL gives Linux half of Windows' RAM unless told otherwise: raise it in %UserProfile%\\.wslconfig ([wsl2] memory=...GB), then wsl --shutdown (the Windows installer offers this)"
fi

if [ $WSL -eq 1 ]; then
    [ -e /dev/dxg ] && ok "/dev/dxg (Windows' GPU driver reaches WSL)" || { bad "no /dev/dxg: update WSL (wsl --update in Windows) and use WSL 2"; FAIL=1; }
    [ -e /usr/lib/wsl/lib/libdxcore.so ] && ok "libdxcore (WSL's GPU library)" || warn "no /usr/lib/wsl/lib/libdxcore.so: the Windows GPU driver may be too old"
else
    if ls /dev/dri/renderD* >/dev/null 2>&1; then ok "render nodes in /dev/dri"
    else bad "no /dev/dri/renderD* (is the xe or i915 driver loaded?)"; FAIL=1; fi
    CAN=0
    for n in /dev/dri/renderD*; do [ -r "$n" ] && [ -w "$n" ] && CAN=1; done
    if [ "$CAN" -eq 1 ]; then ok "you can open the render nodes"
    elif [[ " $(id -nG) " == *" render "* ]]; then ok "you are in the render group"
    elif [ "$DEPS" -eq 1 ]; then
        sudo usermod -aG render "$USER" && warn "added you to the render group: log out and in (or reboot) before starting a model"
    else bad "you are not in the render group:  sudo usermod -aG render $USER  (then log out and in), or --deps"; FAIL=1; fi
    case "$(uname -r)" in
        7.0.0-*) abi=$(uname -r | cut -d- -f2)
                 if [ "${abi:-0}" -ge 40 ] 2>/dev/null; then
                     warn "kernel $(uname -r): Ubuntu's 7.0.0-40 and later have an xe-driver SVM bug; prefer the OEM 7.3 kernel (linux-oem-26.04b)"
                 fi ;;
    esac
fi

LIBS=$( (ldconfig -p || /sbin/ldconfig -p) 2>/dev/null || true)
grep -q 'libze_loader.so.1' <<<"$LIBS" && ok "Level Zero loader" || { bad "Level Zero loader (libze1)"; PKGS+=(libze1); }
if grep -q 'libze_intel_gpu.so.1' <<<"$LIBS"; then
    v=$(dpkg-query -W -f='${Version}' libze-intel-gpu1 2>/dev/null || true)
    ok "Intel GPU compute runtime${v:+ $v}"
else bad "Intel GPU compute runtime (libze-intel-gpu1)"; PKGS+=(libze-intel-gpu1 intel-opencl-icd); fi
if python3 -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    PYV=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])'); ok "python3 $PYV with venv"
else bad "python3 3.10 or newer with venv"; PKGS+=(python3-venv); PYV=""; fi
command -v ffmpeg >/dev/null && ok "ffmpeg (video input)" || { warn "no ffmpeg: video input stays off (it comes with --deps)"; PKGS+=(ffmpeg); }
command -v pdftotext >/dev/null || PKGS+=(poppler-utils)

if [ "${#PKGS[@]}" -gt 0 ]; then
    if command -v apt-get >/dev/null; then CMD="sudo apt-get install -y ${PKGS[*]}"
    elif command -v dnf >/dev/null; then CMD="sudo dnf install -y $(echo "${PKGS[*]}" | sed 's/libze1/oneapi-level-zero/; s/libze-intel-gpu1 intel-opencl-icd/intel-compute-runtime/; s/python3-venv/python3/')"
    else CMD="(your package manager: ${PKGS[*]})"; fi
    if [ "$DEPS" -eq 1 ] && [ "$DO_CHECK_ONLY" -eq 0 ] && command -v apt-get >/dev/null; then
        say "Installing system packages: ${PKGS[*]}"
        sudo apt-get update -qq
        eval "$CMD"
        PYV=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)
    else
        echo; echo "Missing system packages:"; echo "    $CMD"; echo "or run this installer again with --deps"
        case " ${PKGS[*]} " in *" libze1 "*|*" libze-intel-gpu1 "*|*" python3-venv "*) FAIL=1 ;; esac
    fi
fi

if [ "$FAIL" -ne 0 ]; then die "fix the items marked 'miss' above, then run the installer again"; fi
if [ "$DO_CHECK_ONLY" -eq 1 ]; then say "This machine can run XeWay (the GPUs themselves are checked after installing)"; exit 0; fi

# ---------------------------------------------------------------------------------------------------------------------
# 2. Install or upgrade into PREFIX
# ---------------------------------------------------------------------------------------------------------------------
# XPUWay's install (the name before 2026-12-07) moves to XeWay's folder, configs and releases with it; a link keeps the
# old folder's paths (the configs name their engines by absolute path) working
if [ "$PREFIX" = "$HOME/.local/share/xeway" ] && [ ! -e "$PREFIX" ] && [ ! -L "$OLD_PREFIX" ] && [ -f "$OLD_PREFIX/VERSION" ]; then
    mv "$OLD_PREFIX" "$PREFIX" && ln -s "$PREFIX" "$OLD_PREFIX"
    ok "$OLD_PREFIX moved to $PREFIX (the old path links there)"
fi
OLD=""
[ -f "$PREFIX/VERSION" ] && OLD="$(cat "$PREFIX/VERSION")"
if [ -n "$OLD" ]; then say "Upgrading XeWay $OLD to $VERSION in $PREFIX (configs, presets and releases stay)"
else say "Installing XeWay $VERSION into $PREFIX"; fi
if [ -e "$PREFIX" ] && [ -z "$OLD" ] && [ -n "$(ls -A "$PREFIX" 2>/dev/null)" ]; then
    die "$PREFIX holds something that is not XeWay: choose another folder with --prefix"
fi
mkdir -p "$PREFIX"
if [ -n "$OLD" ] && [ -x "$PREFIX/xeway" ] && "$PREFIX/xeway" status 2>/dev/null | grep -q 'server pid'; then
    warn "models are running: they keep running on the old program until they are restarted"
fi

# the program files: copy, and drop files the old version had that this one no longer has
NEWLIST="$SRC/packaging/installed-files.txt"
if [ -f "$PREFIX/.installed-files" ]; then
    { grep -vxF -f "$NEWLIST" "$PREFIX/.installed-files" || true; } | while IFS= read -r f; do
        case "$f" in configs/*|presets/*) ;; *) rm -f "$PREFIX/$f" ;; esac
    done
fi
( cd "$SRC" && tar -cf - --files-from="$NEWLIST" ) | ( cd "$PREFIX" && tar -xf - )
cp "$NEWLIST" "$PREFIX/.installed-files"
chmod +x "$PREFIX/xeway" "$PREFIX/install.sh" 2>/dev/null || true
mkdir -p "$PREFIX/configs" "$PREFIX/presets" "$PREFIX/release"
ok "program files ($(wc -l < "$NEWLIST") files)"

# the engines: each release is added once; an installed one with the same engine is left as it is
for r in "$SRC"/release/*/; do
    name=$(basename "$r")
    dst="$PREFIX/release/$name"
    if [ -d "$dst" ] && cmp -s "$r/BUILDINFO" "$dst/BUILDINFO" && [ -x "$dst/.venv/bin/python" ]; then
        ok "release $name (already installed)"
        continue
    fi
    rm -rf "$dst.new"
    cp -a "$r" "$dst.new"
    echo "  setting up release $name's Python environment ..."
    python3 -m venv "$dst.new/.venv"
    WHEELS="$SRC/wheels/py$PYV"
    if [ -d "$WHEELS" ]; then
        "$dst.new/.venv/bin/python" -m pip install --quiet --no-index --find-links "$WHEELS" -r "$dst.new/requirements.txt" \
            || die "installing release $name's Python packages from the bundled wheels failed"
    else
        warn "no bundled Python packages for python $PYV: downloading them (needs the internet)"
        "$dst.new/.venv/bin/python" -m pip install --quiet -r "$dst.new/requirements.txt" \
            || die "installing release $name's Python packages failed"
    fi
    rm -rf "$dst"
    mv "$dst.new" "$dst"
    ok "release $name ($(sed -n 's/^geometry: *//p' "$dst/BUILDINFO"))"
done

# ---------------------------------------------------------------------------------------------------------------------
# 3. The GPUs, as the engine itself sees them (Level Zero): the one check that tells native and WSL alike
# ---------------------------------------------------------------------------------------------------------------------
say "The GPUs the engine sees"
DEV=$(ls -t "$PREFIX"/release/*/engine/xestrata-device 2>/dev/null | head -1 || true)
NGPU=0
if [ -n "$DEV" ]; then
    LIST=$(env -u ONEAPI_DEVICE_SELECTOR LD_LIBRARY_PATH="$(dirname "$DEV")/lib" timeout 120 "$DEV" --list-devices 2>/dev/null || true)
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        python3 - "$line" <<'PY' && NGPU=$((NGPU + 1)) || true
import json, sys
d = json.loads(sys.argv[1])
if d.get("vendor_id") != 0x8086 or d.get("integrated"):
    sys.exit(1)
print(f"  \033[32mok\033[0m   {d.get('name')} ({d.get('pci') or 'no PCI address'}), {d.get('total_bytes', 0) / 2**30:.1f} GiB VRAM")
PY
    done <<<"$LIST"
fi
if [ "$NGPU" -eq 0 ]; then
    bad "the engine sees no Intel Arc GPU"
    if [ $WSL -eq 1 ]; then
        echo "    In Windows: install the newest Intel Arc driver (intel.com/arc-drivers), then wsl --shutdown and try again."
        echo "    In WSL: Intel's compute runtime must be a build with WSL support, e.g. from Intel's packages:"
        echo "        sudo add-apt-repository ppa:kobuk-team/intel-graphics && sudo apt install libze-intel-gpu1 libze1"
    else
        echo "    Check that the card's driver (xe) is loaded and that you are in the render group (log out and in)."
    fi
    warn "XeWay is installed, but no model can start until the engine sees a GPU"
else
    ok "$NGPU Intel GPU(s) ready"
fi

# ---------------------------------------------------------------------------------------------------------------------
# 4. The command, the router, what next
# ---------------------------------------------------------------------------------------------------------------------
mkdir -p "$BIN"
if [ -e "$BIN/xeway" ] && [ ! -L "$BIN/xeway" ]; then die "$BIN/xeway exists and is not a link: move it away first"; fi
ln -sfn "$PREFIX/xeway" "$BIN/xeway"
ok "$BIN/xeway -> $PREFIX/xeway"
# the command's name before the rename (2026-12-07), for scripts and habits that still call it
if [ ! -e "$BIN/xpuway" ] || [ -L "$BIN/xpuway" ]; then ln -sfn "$PREFIX/xeway" "$BIN/xpuway"; fi
case ":$PATH:" in
    *":$BIN:"*) ;;
    *) warn "$BIN is not on your PATH yet: open a new terminal (Ubuntu adds it at login), or add to ~/.bashrc:"
       echo "      export PATH=\"$BIN:\$PATH\"" ;;
esac
if [ "$ROUTER" -eq 1 ]; then
    "$PREFIX/xeway" router on 32123 network >/dev/null && ok "router on: every model at http://localhost:32123 (it starts with the first model)"
fi

echo
echo "XeWay $VERSION is installed. Next:"
echo "    xeway              the terminal UI: press n for a new setup (it picks, downloads and starts a model)"
echo "    xeway families     the model families it runs (MODELS.md)"
echo "    xeway bench        benchmark a model on your cards (also the TUI's section 6)"
if [ $WSL -eq 1 ]; then
    echo "From Windows, once a model runs: the chat at http://localhost:32123 (router on) or the model's own port;"
    echo "keep models inside WSL (~/.local/share/xestrata), not under /mnt/c: Windows' drives are much slower here."
fi
