#!/usr/bin/env bash
# packaging/build_package.sh - make XeWay's installer for Linux x86-64 (native, and Linux in Windows' WSL2):
#
#   dist/xeway-VERSION-linux-x86_64.run      one file: a shell header and the package (xz); `sh FILE --help`
#   dist/xeway_VERSION-1_amd64.deb           Ubuntu/Debian: sudo apt install ./xeway_VERSION-1_amd64.deb
#   dist/xeway-VERSION-1.x86_64.rpm          Fedora/RHEL:   sudo dnf install ./xeway-VERSION-1.x86_64.rpm
#   dist/SHA256SUMS
# The .run installs per user (~/.local/share/xeway, no root); the deb and rpm install system-wide into /opt/xeway
# with /usr/bin/xeway, and each user's configs go to ~/.local/share/xeway (xeway: SYSTEM_INSTALL).
#
# The package holds the program files the repository tracks (git ls-files, plus new files not ignored; never configs/
# or presets/, which are yours), the engine's source (LGPL: it goes with the binaries), the newest release of each
# engine shape (release/NAME without its .venv, checked against its MANIFEST.sha256), Python wheels for those releases
# (offline install) and packaging/setup.sh, which the .run starts.  Windows: packaging/windows/Install-XeWay.ps1 takes
# the .run into WSL.
#
#   packaging/build_package.sh [--formats run,deb,rpm] [--release NAME]... [--python 3.14] [--no-wheels] [--out DIR]
#
# --formats       which to make (default: run,deb,rpm; rpm needs rpmbuild: apt install rpm)
#
# --release NAME  a release to ship (repeat it); default: the newest release of each geometry (BUILDINFO)
# --python X.Y    the Python the wheels are for (default: this machine's; Ubuntu 26.04 has 3.14). Repeat for more.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
VERSION="$(cat "$HERE/VERSION")"
OUT="$HERE/dist"
RELEASES=()
PYS=()
WHEELS=1
FORMATS="run,deb,rpm"

while [ $# -gt 0 ]; do
    case "$1" in
        --release)   RELEASES+=("${2:?--release needs a name}"); shift ;;
        --python)    PYS+=("${2:?--python needs X.Y}"); shift ;;
        --no-wheels) WHEELS=0 ;;
        --formats)   FORMATS="${2:?--formats needs e.g. run,deb}"; shift ;;
        --out)       OUT="$(realpath -m "${2:?--out needs a folder}")"; shift ;;
        -h|--help)   sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)           echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done
want() { case ",$FORMATS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
if want rpm && ! command -v rpmbuild >/dev/null; then
    echo "error: rpmbuild is needed for the rpm (sudo apt install rpm), or leave rpm out: --formats run,deb" >&2; exit 1
fi
[ "${#PYS[@]}" -gt 0 ] || PYS=("$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')")

say() { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
die() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/xeway-pkg.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
NAME="xeway-$VERSION"
S="$WORK/$NAME"
mkdir -p "$S"

# ---- the program files ----------------------------------------------------------------------------------------------
say "Program files (tracked by git, plus new files that are not ignored)"
cd "$HERE"
git ls-files -co --exclude-standard -z \
    | tr '\0' '\n' \
    | grep -vE '^(tests/|\.gitignore$|\.github/|configs/[^.]|presets/[^.])' \
    | grep -vE '(^|/)\.(claude|agents|github)/' \
    | while IFS= read -r f; do [ -e "$f" ] && printf '%s\n' "$f"; done \
    | sort > "$WORK/files.txt"
tar -cf - --files-from="$WORK/files.txt" | (cd "$S" && tar -xf -)
cp "$WORK/files.txt" "$S/packaging/installed-files.txt"
echo "packaging/installed-files.txt" >> "$S/packaging/installed-files.txt"
echo "  $(wc -l < "$WORK/files.txt") files, $(du -sh "$S" | cut -f1)"
grep -qE '^configs/.+\.json$|^presets/.+\.json$' "$WORK/files.txt" && die "a config or preset slipped into the file list"

# ---- the engines ----------------------------------------------------------------------------------------------------
if [ "${#RELEASES[@]}" -eq 0 ]; then
    say "Releases: the newest of each geometry"
    declare -A NEWEST=()
    declare -A STAMP=()
    for b in "$HERE"/release/*/BUILDINFO; do
        r=$(basename "$(dirname "$b")")
        g=$(sed -n 's/^geometry: *//p' "$b" | awk '{print $1}'); g=${g:-flash_next}
        t=$(stat -c %Y "$b")
        [ -x "$HERE/release/$r/engine/xestrata-engine" ] || continue
        [ -f "$HERE/release/$r/MANIFEST.sha256" ] || continue
        if [ -z "${STAMP[$g]:-}" ] || [ "$t" -gt "${STAMP[$g]}" ]; then STAMP[$g]=$t; NEWEST[$g]=$r; fi
    done
    for g in "${!NEWEST[@]}"; do RELEASES+=("${NEWEST[$g]}"); done
fi
[ "${#RELEASES[@]}" -gt 0 ] || die "no release to ship (build one with ./install.sh)"
for r in "${RELEASES[@]}"; do
    R="$HERE/release/$r"
    [ -f "$R/MANIFEST.sha256" ] || die "release/$r has no MANIFEST.sha256"
    say "Release $r ($(sed -n 's/^geometry: *//p' "$R/BUILDINFO"))"
    ( cd "$R" && sha256sum --quiet -c MANIFEST.sha256 ) || die "release/$r does not match its MANIFEST.sha256"
    D="$S/release/$r"
    mkdir -p "$D"
    # only what the manifest lists (later experiments in engine/ stay out), plus gguf-py and the release's own notes
    ( cd "$R" && awk '{ $1=""; sub(/^ +/, ""); print }' MANIFEST.sha256 > "$WORK/m.txt" \
        && tar -cf - --files-from="$WORK/m.txt" BUILDINFO MANIFEST.sha256 requirements.txt \
             $( [ -d third_party ] && echo third_party ) ) | (cd "$D" && tar -xf -)
    ln -sfn xestrata-engine "$D/engine/strata"
    # every program finds its libraries in engine/lib (xestrata-device was built without that RPATH)
    PE="$(command -v patchelf || echo "$HERE/build/venv/bin/patchelf")"
    for x in "$D"/engine/xestrata-*; do
        if ! readelf -d "$x" | grep -q 'R.*PATH.*\$ORIGIN/lib'; then
            [ -x "$PE" ] || die "patchelf is needed to set $x's RPATH (pip install patchelf)"
            "$PE" --set-rpath '$ORIGIN/lib' "$x"
            sum=$(sha256sum "$x" | cut -c1-64)
            sed -i "s|^[0-9a-f]\{64\}  engine/$(basename "$x")\$|$sum  engine/$(basename "$x")|" "$D/MANIFEST.sha256"
            echo "  set the RPATH of engine/$(basename "$x")"
        fi
    done
    echo "  $(du -sh "$D" | cut -f1)"
done

# ---- Python wheels: the releases' venvs install offline -------------------------------------------------------------
if [ "$WHEELS" -eq 1 ]; then
    for py in "${PYS[@]}"; do
        say "Python wheels for python $py"
        W="$S/wheels/py$py"
        mkdir -p "$W"
        for r in "${RELEASES[@]}"; do
            python3 -m pip download --quiet --dest "$W" --only-binary=:all: --implementation cp \
                --python-version "$py" --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 \
                --platform manylinux2014_x86_64 --platform any \
                -r "$S/release/$r/requirements.txt" || die "pip download failed for python $py"
        done
        echo "  $(ls "$W" | wc -l) wheels, $(du -sh "$W" | cut -f1)"
    done
fi

mkdir -p "$OUT"
rm -f "$OUT/SHA256SUMS"
ARCHIVES=()

# ---- the .run: a header that checks, unpacks and starts packaging/setup.sh -----------------------------------------
if want run; then
say "Packing the .run"
RUN="$OUT/$NAME-linux-x86_64.run"
tar -C "$WORK" -cf - "$NAME" | xz -T0 -6 > "$WORK/payload.tar.xz"
PSUM=$(sha256sum "$WORK/payload.tar.xz" | cut -c1-64)
PSIZE=$(stat -c %s "$WORK/payload.tar.xz")
USIZE=$(du -sk "$S" | cut -f1)
cat > "$RUN" <<EOF
#!/bin/sh
# XeWay $VERSION installer for Linux x86-64 - native, or Linux in Windows' WSL2.
#   sh $NAME-linux-x86_64.run [--deps] [--router] [--prefix DIR] [--check] [--uninstall [--purge]] [--help]
#   sh $NAME-linux-x86_64.run --extract DIR      only unpack it into DIR
# Built $(date -u +%Y-%m-%d) from XeWay $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo ?); releases: ${RELEASES[*]}
set -e
PSUM=$PSUM
PSIZE=$PSIZE
USIZE_KB=$USIZE
SKIP=\$(awk '/^__XEWAY_PAYLOAD__\$/ { print NR + 1; exit }' "\$0")
command -v xz >/dev/null 2>&1 || { echo "error: xz is needed to unpack: sudo apt install xz-utils" >&2; exit 1; }
if [ "\$1" = "--extract" ]; then
    D="\${2:?--extract needs a folder}"; mkdir -p "\$D"
    tail -n +"\$SKIP" "\$0" | xz -dc | tar -x -C "\$D"
    echo "unpacked into \$D/$NAME (run \$D/$NAME/packaging/setup.sh)"; exit 0
fi
case "\$1" in -h|--help) ;; *)
    if command -v sha256sum >/dev/null 2>&1; then
        echo "checking the package ..."
        [ "\$(tail -n +"\$SKIP" "\$0" | sha256sum | cut -c1-64)" = "\$PSUM" ] || { echo "error: this file is damaged (checksum): download it again" >&2; exit 1; }
    fi ;;
esac
T=\$(mktemp -d "\${TMPDIR:-/tmp}/xeway-install.XXXXXX")
trap 'rm -rf "\$T"' EXIT INT TERM
FREE=\$(df -Pk "\$T" | awk 'NR == 2 { print \$4 }')
[ "\${FREE:-0}" -gt "\$USIZE_KB" ] || { echo "error: \$((USIZE_KB / 1024)) MiB are needed in \$T to unpack (set TMPDIR to a larger folder)" >&2; exit 1; }
echo "unpacking ..."
tail -n +"\$SKIP" "\$0" | xz -dc | tar -x -C "\$T"
rc=0
bash "\$T/$NAME/packaging/setup.sh" "\$@" || rc=\$?
exit \$rc
__XEWAY_PAYLOAD__
EOF
cat "$WORK/payload.tar.xz" >> "$RUN"
chmod +x "$RUN"
rm -f "$WORK/payload.tar.xz"
ARCHIVES+=("$(basename "$RUN")")
cp "$HERE/packaging/windows/Install-XeWay.ps1" "$OUT/" 2>/dev/null || true
fi

# ---- deb and rpm: the same tree under /opt/xeway, system-wide ------------------------------------------------------
if want deb || want rpm; then
    ROOT="$WORK/root"
    mkdir -p "$ROOT/opt" "$ROOT/usr/bin" "$ROOT/usr/share/doc/xeway"
    cp -a "$S" "$ROOT/opt/xeway"
    rm -f "$ROOT/opt/xeway/packaging/installed-files.txt"
    rm -rf "$ROOT/opt/xeway/configs" "$ROOT/opt/xeway/presets"
    echo "installed by the deb/rpm package: each user's configs and presets are in ~/.local/share/xeway" \
        > "$ROOT/opt/xeway/SYSTEM_INSTALL"
    chmod 0755 "$ROOT/opt/xeway/xeway" "$ROOT/opt/xeway/packaging/system-setup.sh"
    ln -s ../../opt/xeway/xeway "$ROOT/usr/bin/xeway"
    ln -s ../../opt/xeway/xeway "$ROOT/usr/bin/xpuway"   # the name before the rename (2026-12-07)
    cp "$HERE/LICENSE" "$ROOT/usr/share/doc/xeway/copyright"
    chmod -R u+rwX,go+rX,go-w "$ROOT"
    SUMMARY="Run large language models on Intel Arc GPUs (XeStrata engine, terminal UI, web chat)"
    DESC="XeWay sets up, downloads and runs local LLMs (Qwen 3.8 Flash-Next, Qwen4-35B-A3B and others) on one or more
Intel Arc / Arc Pro GPUs with the XeStrata SYCL engine, behind an OpenAI- and Anthropic-compatible API, with a
terminal UI, a web chat, a monitor and a benchmark. Engines are prebuilt; each user's configs live in
~/.local/share/xeway and models in ~/.local/share/xestrata."
    MAINT="WelcomeToTheWeb <187766306+WelcomeToTheWeb@users.noreply.github.com>"
    URL="https://github.com/WelcomeToTheWeb/XeWay"
fi

if want deb; then
    say "Packing the .deb"
    DEB="$WORK/deb"
    cp -a "$ROOT" "$DEB"
    mkdir -p "$DEB/DEBIAN"
    {
        echo "Package: xeway"
        echo "Version: $VERSION-1"
        echo "Architecture: amd64"
        echo "Maintainer: $MAINT"
        echo "Installed-Size: $(du -sk "$ROOT" | cut -f1)"
        echo "Depends: libc6 (>= 2.43), libstdc++6, libzstd1, python3 (>= 3.10), python3-venv, libze1, libze-intel-gpu1"
        echo "Recommends: intel-opencl-icd, ffmpeg, poppler-utils"
        echo "Section: science"
        echo "Priority: optional"
        echo "Homepage: $URL"
        echo "Description: $SUMMARY"
        echo "$DESC" | sed 's/^/ /'
    } > "$DEB/DEBIAN/control"
    printf '#!/bin/sh\nset -e\nif [ "$1" = configure ]; then /opt/xeway/packaging/system-setup.sh configure; fi\n' > "$DEB/DEBIAN/postinst"
    printf '#!/bin/sh\nset -e\ncase "$1" in remove|upgrade|deconfigure) /opt/xeway/packaging/system-setup.sh remove ;; esac\n' > "$DEB/DEBIAN/prerm"
    printf '#!/bin/sh\nset -e\nif [ "$1" = purge ]; then rm -rf /opt/xeway; fi\n' > "$DEB/DEBIAN/postrm"
    chmod 0755 "$DEB/DEBIAN/postinst" "$DEB/DEBIAN/prerm" "$DEB/DEBIAN/postrm"
    F="xeway_${VERSION}-1_amd64.deb"
    dpkg-deb --root-owner-group -Zxz -z6 --build "$DEB" "$OUT/$F" >/dev/null
    rm -rf "$DEB"
    ARCHIVES+=("$F")
fi

if want rpm; then
    say "Packing the .rpm"
    R="$WORK/rpm"
    mkdir -p "$R/SPECS" "$R/RPMS"
    ( cd "$ROOT" && find . -mindepth 1 \( -type f -o -type l \) | sed 's|^\.||' ) \
        | grep -v '^/usr/share/doc/' | sed 's/^/"/; s/$/"/' > "$R/files.txt"
    ( cd "$ROOT" && find ./opt/xeway -mindepth 1 -type d | sed 's|^\.||' ) | sed 's/^/%dir "/; s/$/"/' >> "$R/files.txt"
    grep -q '%' <(sed 's/^%dir //' "$R/files.txt") && { echo "error: a file name holds %, which rpm cannot list" >&2; exit 1; }
    cat > "$R/SPECS/xeway.spec" <<SPEC
Name:           xeway
Version:        $VERSION
Release:        1
Summary:        $SUMMARY
License:        MIT AND LGPL-3.0-or-later
URL:            $URL
BuildArch:      x86_64
AutoReqProv:    no
Requires:       glibc >= 2.43, libstdc++, libzstd, python3 >= 3.10, oneapi-level-zero, intel-compute-runtime
Recommends:     ffmpeg-free, poppler-utils
%global debug_package %{nil}
%global __os_install_post %{nil}
%global __arch_install_post %{nil}
%global _build_id_links none
%global _binary_payload w6.xzdio

%description
$DESC

%install
cp -a "$ROOT"/. %{buildroot}/

%post
/opt/xeway/packaging/system-setup.sh configure

%preun
# 0: removed (not an upgrade, whose new %post already ran)
if [ "\$1" -eq 0 ]; then /opt/xeway/packaging/system-setup.sh remove; fi

%posttrans
# an upgrade: the old version's release folders are gone now but for their .venv
/opt/xeway/packaging/system-setup.sh configure >/dev/null 2>&1 || true

%files -f $R/files.txt
%dir /opt/xeway
%dir /usr/share/doc/xeway
%doc /usr/share/doc/xeway/copyright
SPEC
    mkdir -p "$R/db"
    rpmbuild --quiet --define "_topdir $R" --define "_dbpath $R/db" --define "_rpmdir $R/RPMS" -bb "$R/SPECS/xeway.spec"
    F="xeway-${VERSION}-1.x86_64.rpm"
    mv "$R/RPMS/x86_64/$F" "$OUT/$F"
    rm -rf "$R"
    ARCHIVES+=("$F")
fi

( cd "$OUT" && sha256sum "${ARCHIVES[@]}" > SHA256SUMS )
say "Done"
ls -la "$OUT"
