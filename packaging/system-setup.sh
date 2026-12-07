#!/bin/sh
# XeWay's deb/rpm install-time steps (the packages' postinst / %post / %preun call it, as root).
#
#   system-setup.sh configure   every release gets its Python environment (release/NAME/.venv) from the bundled wheels
#                               (wheels/pyX.Y; the internet only for a Python the package has no wheels for); the
#                               leftovers of releases an upgrade removed are deleted
#   system-setup.sh remove      delete what configure made (the package manager removes its own files)
#
# Users' configs and presets are in their own ~/.local/share/xeway, models in ~/.local/share/xestrata: never touched.
set -e
P="${XEWAY_PREFIX:-${XPUWAY_PREFIX:-/opt/xeway}}"

case "${1:-}" in
configure)
    PYV=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
    for r in "$P"/release/*/; do
        r=${r%/}
        [ -d "$r" ] || continue
        if [ ! -f "$r/BUILDINFO" ]; then                     # an older version's release: only its .venv is left
            rm -rf "$r"
            continue
        fi
        stamp="py$PYV $(sha256sum "$r/requirements.txt" | cut -c1-16)"
        if [ -x "$r/.venv/bin/python" ] && [ "$(cat "$r/.venv/.xeway-stamp" 2>/dev/null)" = "$stamp" ]; then
            continue
        fi
        echo "xeway: setting up $(basename "$r")'s Python environment ..."
        rm -rf "$r/.venv"
        python3 -m venv "$r/.venv"
        if [ -d "$P/wheels/py$PYV" ]; then
            "$r/.venv/bin/python" -m pip install --quiet --disable-pip-version-check --no-index \
                --find-links "$P/wheels/py$PYV" -r "$r/requirements.txt"
        else
            echo "xeway: no bundled packages for Python $PYV: downloading them"
            "$r/.venv/bin/python" -m pip install --quiet --disable-pip-version-check -r "$r/requirements.txt"
        fi
        echo "$stamp" > "$r/.venv/.xeway-stamp"
    done
    # the engine finds the GPUs through Level Zero: say it now if it cannot, rather than at the first model start
    dev=$(ls -t "$P"/release/*/engine/xestrata-device 2>/dev/null | head -1 || true)
    if [ -n "$dev" ]; then
        n=$(env -u ONEAPI_DEVICE_SELECTOR timeout 60 "$dev" --list-devices 2>/dev/null | grep -c '"integrated": false' || true)
        if [ "${n:-0}" -gt 0 ]; then echo "xeway: the engine sees $n Intel GPU(s)"
        else echo "xeway: note: the engine sees no Intel Arc GPU yet (driver, compute runtime, or the render group: sudo usermod -aG render USER)"; fi
    fi
    echo "xeway: installed. Run 'xeway' (the terminal UI; n sets up a model). Each user's configs: ~/.local/share/xeway"
    ;;
remove)
    rm -rf "$P"/release/*/.venv
    find "$P" -depth -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
    ;;
*)
    echo "usage: $0 configure|remove" >&2
    exit 2
    ;;
esac
