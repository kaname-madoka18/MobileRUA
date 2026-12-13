#!/usr/bin/env bash
# Optional rootless Debian/Ubuntu dependency fetcher that unpacks ORB-SLAM3 /
# Pangolin build & runtime .deb packages into <runtime-dir>/sysroot without apt install.
set -euo pipefail

RUNTIME_DIR="${MOBILERUA_WORKSPACE:-/opt/mobilerua}/runtimes/orbslam3"

while [ $# -gt 0 ]; do
    case "$1" in
        --runtime-dir)
            RUNTIME_DIR="$2"
            shift 2
            ;;
        -h|--help)
            cat <<'EOF'
Usage: prepare_sysroot_deps.sh [--runtime-dir <dir>]

Downloads OpenCV, Eigen3, Boost Serialization, GLEW, Epoxy, EGL/OpenGL,
OpenSSL, BLAS/LAPACK, and runtime shared-library .deb archives on Debian/Ubuntu
and extracts them into <runtime-dir>/sysroot without modifying host packages.
EOF
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

mkdir -p "$RUNTIME_DIR/debs/partial" "$RUNTIME_DIR/sysroot" "$RUNTIME_DIR/logs"

apt-get --download-only -y \
    -o Dir::Cache::archives="$RUNTIME_DIR/debs" \
    -o Dir::Log="$RUNTIME_DIR/logs" \
    install \
    libopencv-dev libeigen3-dev libboost-serialization-dev \
    libglew-dev libegl1-mesa-dev libgl1-mesa-dev

cd "$RUNTIME_DIR/debs"

# Download runtime libraries explicitly in case the simulation/runtime node uses
# a slimmer system image than the build host.
SSL_RUNTIME_PKG="libssl3t64"
if ! apt-cache show libssl3t64 >/dev/null 2>&1; then
    SSL_RUNTIME_PKG="libssl3"
fi

apt-get download \
    libepoxy-dev libepoxy0 libssl-dev "$SSL_RUNTIME_PKG" \
    libopengl0 libopengl-dev libgl-dev libglx-dev libegl-dev \
    libblas3 liblapack3 libgfortran5 libdouble-conversion3 \
    libharfbuzz0b libopenjp2-7 libqhull-r8.0 libgraphite2-3 liblcms2-2

for extra_pkg in libgl1 libglx0 libegl1 libpcre2-16-0 libheif1 libde265-0 libtirpc3t64 libtirpc3; do
    apt-get download "$extra_pkg" >/dev/null 2>&1 || true
done

# Poppler runtime name varies across Ubuntu 22.04/24.04 (libpoppler134 vs others)
for poppler_pkg in libpoppler134 libpoppler118; do
    if apt-cache show "$poppler_pkg" >/dev/null 2>&1; then
        apt-get download "$poppler_pkg"
        break
    fi
done

find "$RUNTIME_DIR/debs" -maxdepth 1 -name '*.deb' -print0 |
    xargs -0 -P8 -I{} sh -c \
    'dpkg-deb --fsys-tarfile "$1" | tar -x --no-same-owner --no-same-permissions --touch -C "$2"' \
    _ '{}' "$RUNTIME_DIR/sysroot"

libdir="$RUNTIME_DIR/sysroot/usr/lib/x86_64-linux-gnu"
for library in blas lapack; do
    if [ -e "$libdir/$library/lib$library.so.3" ]; then
        ln -sfn "$library/lib$library.so.3" "$libdir/lib$library.so.3"
    fi
done

echo "Extracted sysroot dependencies into $RUNTIME_DIR/sysroot"
