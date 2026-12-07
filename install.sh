#!/usr/bin/env bash
# XeWay installer: checks this machine, builds the engine and puts the `xeway` command on your PATH.
#
#   ./install.sh                  everything: checks, compiler, engine, releases, PATH link
#   ./install.sh --check          only check the machine (drivers, groups, tools); changes nothing
#   ./install.sh --deps           also install missing system packages (apt or dnf, asks for sudo)
#   ./install.sh --link           only link ~/.local/bin/xeway (the engine is already built)
#   ./install.sh --build          checks and build only, no link (CI: .github/workflows/installer.yml)
#   ./install.sh --uninstall      remove the link (built releases and models stay)
#   ./install.sh --monitoring     optional: start Intel's XPU Manager + Prometheus + Grafana stack (Docker)
#
# Options:
#   --intel-llvm DIR   use a DPC++ 7.2.1 (or later) you already built (DIR holds bin/clang++, lib/libsycl.so)
#   --only GEOMETRY    build one engine: flash_next (Qwen3.8 Flash-Next, Hy4, Qwen3.6, Inkling, SenseNova)
#                      or qwen4_35b_a3b (Qwen4-35B-A3B).  Default: both
#   --jobs N           parallel compile jobs (default: half the threads, at most RAM/12 GB)
#   --rebuild          rebuild releases that already exist
#   --system           link /usr/local/bin/xeway instead of ~/.local/bin (uses sudo)
#
# Time: the DPC++ compiler builds once (about 15-40 minutes, 3.5 GB), each engine 20-40 minutes.
# Everything stays inside this folder, except the link and the models (~/.local/share/xestrata).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
VERSION="$(cat "$HERE/VERSION")"
ENGINE="$HERE/engine"
BUILD="$HERE/build"
BVENV="$BUILD/venv"
BIN="$HOME/.local/bin"
SUDO_LINK=""
DO_CHECK=1 DO_BUILD=1 DO_LINK=1 DO_MON=0 DEPS=0 UNINSTALL=0 REBUILD=0
MON_DIR="$HERE/monitoring"
MON_REPO="https://github.com/intel/full-system-monitoring.git"
MON_COMMIT="2ec1a2a"          # the version XeWay was tested with
INTEL_LLVM="${XEWAY_INTEL_LLVM:-${XPUWAY_INTEL_LLVM:-}}"   # (XPUWAY_: the name before 2026-12-07)
GEOMETRIES="flash_next qwen4_35b_a3b"
JOBS=""

say()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
ok()   { printf '  \033[32mok\033[0m   %s\n' "$*"; }
bad()  { printf '  \033[31mmiss\033[0m %s\n' "$*"; }
warn() { printf '  \033[33mnote\033[0m %s\n' "$*"; }
die()  { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
    case "$1" in
        --check)      DO_BUILD=0; DO_LINK=0 ;;
        --deps)       DEPS=1 ;;
        --link)       DO_CHECK=0; DO_BUILD=0 ;;
        --build)      DO_LINK=0 ;;
        --uninstall)  UNINSTALL=1 ;;
        --intel-llvm) INTEL_LLVM="$(cd "${2:?--intel-llvm needs a folder}" && pwd -P)"; shift ;;
        --only)       GEOMETRIES="${2:?--only needs flash_next or qwen4_35b_a3b}"; shift ;;
        --jobs)       JOBS="${2:?--jobs needs a number}"; shift ;;
        --rebuild)    REBUILD=1 ;;
        --system)     BIN="/usr/local/bin"; [ "$(id -u)" -eq 0 ] || SUDO_LINK="sudo" ;;
        --monitoring) DO_MON=1; DO_CHECK=0; DO_BUILD=0; DO_LINK=0 ;;
        -h|--help)    sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)            die "unknown option $1 (see --help)" ;;
    esac
    shift
done

link_path() { echo "$BIN/xeway"; }

if [ "$UNINSTALL" -eq 1 ]; then
    DST="$(link_path)"
    if [ -L "$DST" ]; then $SUDO_LINK rm -f "$DST"; echo "removed $DST"
    elif [ -e "$DST" ]; then die "$DST is not a symlink - left alone"
    else echo "nothing to remove: $DST does not exist"; fi
    exit 0
fi

echo "XeWay $VERSION installer"

# ---------------------------------------------------------------------------------------------------------------------
# Optional: GPU monitoring (Intel XPU Manager exporter on :9471, Prometheus, Grafana on :3000; all on 127.0.0.1)
# ---------------------------------------------------------------------------------------------------------------------
setup_monitoring() {
    say "GPU monitoring (Intel's full-system-monitoring stack)"
    command -v docker >/dev/null || die "Docker is needed: https://docs.docker.com/engine/install/ (then add yourself to the docker group)"
    docker compose version >/dev/null 2>&1 || die "the Docker Compose plugin is needed (Ubuntu: sudo apt install docker-compose-v2)"
    docker info >/dev/null 2>&1 || die "cannot talk to Docker: sudo usermod -aG docker $USER (then log out and in), or start the docker service"
    local running
    running=$(docker ps --format '{{.Names}}' | grep -E '^(xpumd|intel-xpu-grafana|intel-xpu-prometheus)$' || true)
    if [ -n "$running" ]; then
        ok "already running here: $(echo $running | tr '\n' ' ')- left as it is"
    else
        if [ ! -d "$MON_DIR/.git" ]; then
            git clone --quiet "$MON_REPO" "$MON_DIR"
            git -C "$MON_DIR" -c advice.detachedHead=false checkout --quiet "$MON_COMMIT"
        fi
        ok "$MON_DIR ($(git -C "$MON_DIR" rev-parse --short HEAD))"
        ( cd "$MON_DIR" && docker compose up -d )
    fi
    if curl -fsS -m 5 http://127.0.0.1:9471/metrics >/dev/null 2>&1; then ok "XPU Manager exporter answers on http://127.0.0.1:9471/metrics"
    else warn "the exporter is not answering yet on :9471 (it can take a few seconds; check: docker logs xpumd)"; fi
    echo
    echo "Grafana: http://localhost:3000 (this machine only; for another computer use an SSH tunnel:"
    echo "    ssh -L 3000:localhost:3000 $(hostname)"
    echo "xeway and the servers' Monitor tab use the exporter automatically."
    if [ -z "$running" ]; then
        echo "Stop it with:  cd $MON_DIR && docker compose down"
    fi
}

if [ "$DO_MON" -eq 1 ]; then
    setup_monitoring
    exit 0
fi

# ---------------------------------------------------------------------------------------------------------------------
# 1. Checks
# ---------------------------------------------------------------------------------------------------------------------
PKG=""
if command -v apt-get >/dev/null; then PKG=apt
elif command -v dnf >/dev/null; then PKG=dnf; fi
MISSING_PKGS=()
need_pkg() { MISSING_PKGS+=("$@"); }

check_machine() {
    local fail=0
    say "Checking this machine"

    [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] && ok "Linux x86-64" || { bad "Linux on x86-64 is required"; fail=1; }
    if grep -qw avx2 /proc/cpuinfo 2>/dev/null; then ok "CPU has AVX2"; else bad "the CPU lacks AVX2 (required)"; fail=1; fi

    local ram_gb; ram_gb=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
    if [ "$ram_gb" -ge 60 ]; then ok "RAM ${ram_gb} GiB"
    elif [ "$ram_gb" -ge 30 ]; then warn "RAM ${ram_gb} GiB: enough for the one-card models (Qwen4-35B, Qwen3.6); Flash-Next wants 48 GB+"
    else warn "RAM ${ram_gb} GiB: small - see MODELS.md for what fits"; fi

    local cards=0 d
    for d in /sys/class/drm/card*/device/vendor; do
        [ -f "$d" ] && [ "$(cat "$d")" = 0x8086 ] && [ -e "$(dirname "$d")/drm" ] && cards=$((cards + 1))
    done
    if [ "$cards" -gt 0 ]; then ok "Intel GPU(s) found: $cards (an integrated GPU counts too)"
    else bad "no Intel GPU found under /sys/class/drm"; fail=1; fi
    if ls /dev/dri/renderD* >/dev/null 2>&1; then ok "render nodes in /dev/dri"
    else bad "no /dev/dri/renderD* (is the xe or i915 driver loaded?)"; fail=1; fi
    if [[ " $(id -nG) " == *" render "* ]]; then ok "you are in the render group"
    else bad "you are not in the render group:  sudo usermod -aG render $USER  (then log out and in)"; fail=1; fi

    local libs; libs=$( (ldconfig -p || /sbin/ldconfig -p) 2>/dev/null || true)
    if grep -q 'libze_loader.so.1' <<<"$libs"; then ok "Level Zero loader (libze1)"
    else bad "Level Zero loader missing"; need_pkg ze-loader; fi
    if grep -q 'libze_intel_gpu.so' <<<"$libs"; then ok "Intel GPU compute runtime (Level Zero)"
    else bad "Intel compute runtime missing"; need_pkg compute-runtime; fi

    local t
    for t in git curl g++ make rsync; do
        if command -v "$t" >/dev/null; then ok "$t"; else bad "$t"; need_pkg "$t"; fi
    done
    if command -v ld.lld >/dev/null; then ok "ld.lld"; else bad "ld.lld (lld, for building DPC++)"; need_pkg lld; fi
    if python3 -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
        ok "python3 $(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])') with venv"
    else bad "python3 3.10+ with venv"; need_pkg python3-venv; fi
    if [ -f /usr/include/zstd.h ]; then ok "zstd headers"; else bad "zstd headers (libzstd-dev)"; need_pkg zstd-dev; fi
    if command -v ffmpeg >/dev/null; then ok "ffmpeg (video input)"; else warn "ffmpeg not found: video input will be off"; fi

    if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
        local names=()
        for p in "${MISSING_PKGS[@]}"; do
            case "$PKG:$p" in
                apt:ze-loader)       names+=(libze1) ;;
                apt:compute-runtime) names+=(libze-intel-gpu1 intel-opencl-icd) ;;
                apt:python3-venv)    names+=(python3-venv) ;;
                apt:zstd-dev)        names+=(libzstd-dev) ;;
                apt:g++)             names+=(build-essential) ;;
                apt:*)               names+=("$p") ;;
                dnf:ze-loader)       names+=(oneapi-level-zero) ;;
                dnf:compute-runtime) names+=(intel-compute-runtime) ;;
                dnf:python3-venv)    names+=(python3) ;;
                dnf:zstd-dev)        names+=(libzstd-devel libzstd-static) ;;
                dnf:g++)             names+=(gcc-c++) ;;
                dnf:*)               names+=("$p") ;;
                *)                   names+=("$p") ;;
            esac
        done
        local cmd=""
        case "$PKG" in
            apt) cmd="sudo apt-get install -y ${names[*]}" ;;
            dnf) cmd="sudo dnf install -y ${names[*]}" ;;
            *)   cmd="(install with your package manager: ${names[*]})" ;;
        esac
        if [ "$DEPS" -eq 1 ] && [ -n "$PKG" ]; then
            say "Installing system packages: ${names[*]}"
            if [ "$PKG" = apt ]; then sudo apt-get update; fi
            eval "$cmd"
            MISSING_PKGS=()
        else
            echo
            echo "Missing system packages. Install them with:"
            echo "    $cmd"
            echo "or run ./install.sh --deps"
            fail=1
        fi
    fi

    # Ubuntu 26.04's 7.0.0-40+ kernels have a known xe-driver SVM bug the engine warns about (see engine/AGENTS.md)
    case "$(uname -r)" in
        7.0.0-*) local abi; abi=$(uname -r | cut -d- -f2)
                 if [ "${abi:-0}" -ge 40 ] 2>/dev/null; then
                     warn "kernel $(uname -r): Ubuntu 7.0.0-40 and later have an xe SVM bug; the engine will warn (prefer -38 or Fedora 44+)"
                 fi ;;
    esac
    return $fail
}

if [ "$DO_CHECK" -eq 1 ]; then
    if ! check_machine; then
        [ "$DO_BUILD" -eq 0 ] && [ "$DO_LINK" -eq 0 ] && exit 1
        die "fix the items marked 'miss' above, then run ./install.sh again"
    fi
    [ "$DO_BUILD" -eq 0 ] && [ "$DO_LINK" -eq 0 ] && { say "All checks passed"; exit 0; }
fi

# ---------------------------------------------------------------------------------------------------------------------
# 2. Build: build tools, DPC++ compiler, llama.cpp source, engine(s), releases
# ---------------------------------------------------------------------------------------------------------------------
release_name() { case "$1" in flash_next) echo "xeway-$VERSION" ;; qwen4_35b_a3b) echo "xeway-$VERSION-qwen4" ;; *) echo "xeway-$VERSION-$1" ;; esac; }

build_all() {
    mkdir -p "$BUILD"

    say "Build tools (CMake and Ninja in $BVENV)"
    if [ ! -x "$BVENV/bin/python" ]; then python3 -m venv "$BVENV"; fi
    "$BVENV/bin/python" -m pip install --quiet --upgrade pip
    "$BVENV/bin/python" -m pip install --quiet -r "$ENGINE/requirements-build.txt" patchelf
    export PATH="$BVENV/bin:$PATH"
    ok "$(cmake --version | head -1), ninja $(ninja --version)"

    say "DPC++ compiler (intel/llvm 7.2.1)"
    if [ -z "$INTEL_LLVM" ]; then
        if [ ! -x "$ENGINE/.tools/intel-llvm/install/bin/clang++" ]; then
            echo "  building it from source into engine/.tools/intel-llvm (once; 15-40 minutes) ..."
            "$BVENV/bin/python" "$ENGINE/tools/intel_llvm_build.py" --yes ${JOBS:+--jobs "$JOBS"}
        fi
        INTEL_LLVM="$ENGINE/.tools/intel-llvm/install"
    fi
    [ -x "$INTEL_LLVM/bin/clang++" ] || die "no clang++ in $INTEL_LLVM/bin"
    ok "$("$INTEL_LLVM/bin/clang++" --version | head -1) ($INTEL_LLVM)"

    say "llama.cpp source (pinned commit, checked by SHA-256)"
    ( cd "$ENGINE" && "$BVENV/bin/python" -I -c 'import sys; sys.path.insert(0, "."); import setup; print(setup.get_llama_cpp())' ) \
        || die "could not fetch llama.cpp's source"
    ok "engine/third_party/main/llama.cpp"

    if [ -z "$JOBS" ]; then
        local ram_gb; ram_gb=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
        JOBS=$(( $(nproc) / 2 )); [ $((ram_gb / 12)) -lt "$JOBS" ] && JOBS=$((ram_gb / 12)); [ "$JOBS" -lt 2 ] && JOBS=2
    fi
    export LD_LIBRARY_PATH="$INTEL_LLVM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

    local g
    for g in $GEOMETRIES; do
        local name; name=$(release_name "$g")
        if [ -e "$HERE/release/$name" ] && [ "$REBUILD" -eq 0 ]; then
            say "Engine $g: release/$name already exists (--rebuild to build it again)"
            continue
        fi
        say "Engine $g (20-40 minutes, $JOBS jobs)"
        local bdir="$BUILD/engine-$g"
        cmake -G Ninja -S "$ENGINE" -B "$bdir" \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_CXX_COMPILER="$INTEL_LLVM/bin/clang++" -DCMAKE_C_COMPILER="$INTEL_LLVM/bin/clang" \
            -DSTRATA_LICENSE=free -DSTRATA_CUDA_ARCHS= -DSTRATA_HIP_ARCHS= -DSTRATA_ONEMKL=OFF \
            -DSTRATA_ENABLE_XE=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON \
            -DSTRATA_GGML_DIR="$ENGINE/third_party/main/llama.cpp" -DSTRATA_GEOMETRY="$g" \
            > "$bdir.configure.log" 2>&1 || { tail -30 "$bdir.configure.log"; die "configure failed (log: $bdir.configure.log)"; }
        cmake --build "$bdir" --target strata strata-image strata-vision strata-device -j "$JOBS" \
            > "$bdir.build.log" 2>&1 || { tail -30 "$bdir.build.log"; die "build failed (log: $bdir.build.log)"; }
        ok "built $bdir/xestrata-engine"
        # Qwen4-35B-A3B's tensor layout (xeway set ID layout tensor): the same source built for the halved shape, its
        # engine a second program in the same release
        local tpdir=""
        if [ "$g" = qwen4_35b_a3b ]; then
            tpdir="$BUILD/engine-${g}_tp2"
            say "Engine ${g}_tp2 (the tensor layout's; 20-40 minutes)"
            cmake -G Ninja -S "$ENGINE" -B "$tpdir" \
                -DCMAKE_BUILD_TYPE=Release \
                -DCMAKE_CXX_COMPILER="$INTEL_LLVM/bin/clang++" -DCMAKE_C_COMPILER="$INTEL_LLVM/bin/clang" \
                -DSTRATA_LICENSE=free -DSTRATA_CUDA_ARCHS= -DSTRATA_HIP_ARCHS= -DSTRATA_ONEMKL=OFF \
                -DSTRATA_ENABLE_XE=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON \
                -DSTRATA_GGML_DIR="$ENGINE/third_party/main/llama.cpp" -DSTRATA_GEOMETRY="${g}_tp2" \
                > "$tpdir.configure.log" 2>&1 || { tail -30 "$tpdir.configure.log"; die "configure failed (log: $tpdir.configure.log)"; }
            cmake --build "$tpdir" --target strata -j "$JOBS" \
                > "$tpdir.build.log" 2>&1 || { tail -30 "$tpdir.build.log"; die "build failed (log: $tpdir.build.log)"; }
            ok "built $tpdir/xestrata-engine"
        fi
        [ "$REBUILD" -eq 1 ] && rm -rf "$HERE/release/$name"
        TP_BUILD_DIR="$tpdir" CMAKE="$(command -v cmake)" "$HERE/tools/make_release.sh" "$name" "$bdir" "$INTEL_LLVM" "$g"
    done
}

if [ "$DO_BUILD" -eq 1 ]; then
    build_all
fi

# ---------------------------------------------------------------------------------------------------------------------
# 3. Link the xeway command
# ---------------------------------------------------------------------------------------------------------------------
if [ "$DO_LINK" -eq 1 ]; then
    say "Linking the xeway command"
    DST="$(link_path)"
    chmod +x "$HERE/xeway"
    $SUDO_LINK mkdir -p "$BIN"
    if [ -e "$DST" ] && [ ! -L "$DST" ]; then die "$DST exists and is not a symlink - move it away first"; fi
    $SUDO_LINK ln -sfn "$HERE/xeway" "$DST"
    ok "$DST -> $HERE/xeway"
    # the command's name before the rename (2026-12-07), for scripts and habits that still call it
    OLD_DST="$(dirname "$DST")/xpuway"
    if [ ! -e "$OLD_DST" ] || [ -L "$OLD_DST" ]; then $SUDO_LINK ln -sfn "$HERE/xeway" "$OLD_DST"; fi
    case ":$PATH:" in
        *":$BIN:"*) ;;
        *) warn "$BIN is not on your PATH; add this to ~/.bashrc and open a new shell:"
           echo "      export PATH=\"$BIN:\$PATH\"" ;;
    esac
    echo
    echo "Done. Next:"
    echo "    xeway            open the terminal UI (Home > New setup picks, downloads and starts a model)"
    echo "    xeway families   the model families XeWay can run (see MODELS.md)"
fi
