#!/usr/bin/env bash
# Build patched ORB-SLAM3 (4452a3c4), Pangolin (3667bb76), and the persistent
# orbslam3_rgbd_native pipe executable inside a self-contained runtime prefix.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

ORB_URL="https://github.com/UZ-SLAMLab/ORB_SLAM3.git"
ORB_REV="4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4"
PANGOLIN_URL="https://github.com/stevenlovegrove/Pangolin.git"
PANGOLIN_REV="3667bb76edcc3e4111d2bee7935ce204f04026d9"

RUNTIME_DIR="${MOBILERUA_WORKSPACE:-/opt/mobilerua}/runtimes/orbslam3"
ORB_SOURCE=""
PANGOLIN_SOURCE=""
SYSROOT=""
JOBS="${ORB_JOBS:-$(nproc)}"
SKIP_PATCH=0

while [ $# -gt 0 ]; do
    case "$1" in
        --runtime-dir)
            RUNTIME_DIR="$2"
            shift 2
            ;;
        --orb-source)
            ORB_SOURCE="$2"
            shift 2
            ;;
        --pangolin-source)
            PANGOLIN_SOURCE="$2"
            shift 2
            ;;
        --sysroot)
            SYSROOT="$2"
            shift 2
            ;;
        --jobs)
            JOBS="$2"
            shift 2
            ;;
        --skip-patch)
            SKIP_PATCH=1
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: build.sh [options]

Options:
  --runtime-dir <dir>      Target runtime output dir (default: $MOBILERUA_WORKSPACE/runtimes/orbslam3)
  --orb-source <dir>       Path to ORB-SLAM3 checkout (default: <runtime-dir>/src/ORB_SLAM3; auto-cloned)
  --pangolin-source <dir>  Path to Pangolin checkout (default: <runtime-dir>/src/Pangolin; auto-cloned)
  --sysroot <dir>          Optional Debian sysroot dir containing ./usr (auto-detected at <runtime-dir>/sysroot)
  --jobs <N>               Parallel build jobs (default: $ORB_JOBS or nproc)
  --skip-patch             Do not apply orbslam3.patch (for already-customized ORB-SLAM3 trees)
EOF
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

mkdir -p "$RUNTIME_DIR"
RUNTIME_DIR=$(cd -- "$RUNTIME_DIR" && pwd)

if [ -z "$ORB_SOURCE" ]; then
    ORB_SOURCE="$RUNTIME_DIR/src/ORB_SLAM3"
fi
if [ -z "$PANGOLIN_SOURCE" ]; then
    PANGOLIN_SOURCE="$RUNTIME_DIR/src/Pangolin"
fi
if [ -z "$SYSROOT" ] && [ -d "$RUNTIME_DIR/sysroot/usr" ]; then
    SYSROOT="$RUNTIME_DIR/sysroot"
fi

clone_pinned() {
    local url="$1"
    local rev="$2"
    local dest="$3"
    if [ -e "$dest" ]; then
        return 0
    fi
    mkdir -p "$(dirname -- "$dest")"
    local staging="${dest}.tmp.$$"
    rm -rf "$staging"
    mkdir -p "$staging"
    git -C "$staging" init -q
    git -C "$staging" remote add origin "$url"
    if git -C "$staging" fetch --depth 1 origin "$rev"; then
        git -C "$staging" checkout --detach FETCH_HEAD
    else
        rm -rf "$staging"
        git clone "$url" "$staging"
        git -C "$staging" checkout --detach "$rev"
    fi
    mv "$staging" "$dest"
}

clone_pinned "$PANGOLIN_URL" "$PANGOLIN_REV" "$PANGOLIN_SOURCE"
clone_pinned "$ORB_URL" "$ORB_REV" "$ORB_SOURCE"

PANGOLIN_SOURCE=$(cd -- "$PANGOLIN_SOURCE" && pwd)
ORB_SOURCE=$(cd -- "$ORB_SOURCE" && pwd)

if [ "$SKIP_PATCH" -eq 0 ]; then
    PATCH_FILE="$SCRIPT_DIR/orbslam3.patch"
    if git -C "$ORB_SOURCE" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        if git -C "$ORB_SOURCE" apply --check --reverse "$PATCH_FILE" >/dev/null 2>&1; then
            echo "orbslam3.patch already applied to $ORB_SOURCE"
        else
            git -C "$ORB_SOURCE" apply "$PATCH_FILE"
        fi
    else
        if patch --dry-run -R -p1 -s -f -d "$ORB_SOURCE" < "$PATCH_FILE" >/dev/null 2>&1; then
            echo "orbslam3.patch already applied to $ORB_SOURCE"
        else
            patch -p1 -d "$ORB_SOURCE" < "$PATCH_FILE"
        fi
    fi
fi

ORB_PREFIX="$RUNTIME_DIR/prefix"
BUILD_ROOT="$RUNTIME_DIR/build"
BIN_DIR="$RUNTIME_DIR/bin"
export TMPDIR="$RUNTIME_DIR/tmp"
mkdir -p "$TMPDIR" "$ORB_PREFIX" "$BUILD_ROOT" "$BIN_DIR" "$RUNTIME_DIR/logs"

CMAKE_PREFIX_PATH_VAL="$ORB_PREFIX"
LD_LIBRARY_PATH_VAL="$ORB_PREFIX/lib:$ORB_SOURCE/lib:$ORB_SOURCE/Thirdparty/DBoW2/lib:$ORB_SOURCE/Thirdparty/g2o/lib"
SYSROOT_USR=""
if [ -n "$SYSROOT" ]; then
    SYSROOT=$(cd -- "$SYSROOT" && pwd)
    SYSROOT_USR="$SYSROOT/usr"
    if [ ! -d "$SYSROOT_USR" ]; then
        echo "Invalid --sysroot (missing usr/): $SYSROOT" >&2
        exit 1
    fi
    CMAKE_PREFIX_PATH_VAL="$ORB_PREFIX;$SYSROOT_USR"
    export PKG_CONFIG_PATH="$SYSROOT_USR/lib/x86_64-linux-gnu/pkgconfig:$SYSROOT_USR/share/pkgconfig:$ORB_PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    export CPLUS_INCLUDE_PATH="$SYSROOT_USR/include:$SYSROOT_USR/include/x86_64-linux-gnu${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    export LIBRARY_PATH="$SYSROOT_USR/lib:$SYSROOT_USR/lib/x86_64-linux-gnu:$SYSROOT/lib:$SYSROOT/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
    LD_LIBRARY_PATH_VAL="$ORB_PREFIX/lib:$SYSROOT_USR/lib:$SYSROOT_USR/lib/x86_64-linux-gnu:$SYSROOT/lib:$SYSROOT/lib/x86_64-linux-gnu:$ORB_SOURCE/lib:$ORB_SOURCE/Thirdparty/DBoW2/lib:$ORB_SOURCE/Thirdparty/g2o/lib"
fi
export CMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH_VAL"
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH_VAL${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cmake -S "$PANGOLIN_SOURCE" -B "$BUILD_ROOT/pangolin" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$ORB_PREFIX" \
    -DCMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH_VAL" \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_TOOLS=OFF \
    -DBUILD_PANGOLIN_PYTHON=OFF \
    -DBUILD_PANGOLIN_FFMPEG=OFF \
    -DBUILD_PANGOLIN_LIBOPENEXR=OFF \
    -DBUILD_PANGOLIN_LIBPNG=OFF \
    -DBUILD_PANGOLIN_LIBJPEG=OFF \
    -DBUILD_PANGOLIN_LIBTIFF=OFF \
    -DBUILD_PANGOLIN_LZ4=OFF \
    -DBUILD_PANGOLIN_ZSTD=OFF \
    -DBUILD_PANGOLIN_LIBRAW=OFF \
    -DBUILD_PANGOLIN_LIBDC1394=OFF \
    -DBUILD_PANGOLIN_OPENNI=OFF \
    -DBUILD_PANGOLIN_OPENNI2=OFF
cmake --build "$BUILD_ROOT/pangolin" -j "$JOBS"
cmake --install "$BUILD_ROOT/pangolin"

cmake -S "$ORB_SOURCE/Thirdparty/DBoW2" -B "$BUILD_ROOT/dbow2" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH_VAL"
cmake --build "$BUILD_ROOT/dbow2" -j "$JOBS"

cmake -S "$ORB_SOURCE" -B "$BUILD_ROOT/orb_slam3" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH_VAL" \
    -DBUILD_ORB_EXAMPLES=OFF
cmake --build "$BUILD_ROOT/orb_slam3" --target g2o -j "$JOBS"
cmake --build "$BUILD_ROOT/orb_slam3" --target ORB_SLAM3 -j "$JOBS"

cmake -S "$SCRIPT_DIR" -B "$BUILD_ROOT/pipe" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH_VAL" \
    -DORB_ROOT="$ORB_SOURCE" \
    -DRUNTIME_OUTPUT_DIR="$BIN_DIR"
cmake --build "$BUILD_ROOT/pipe" -j "$JOBS"

if [ ! -f "$ORB_SOURCE/Vocabulary/ORBvoc.txt" ]; then
    tar -xzf "$ORB_SOURCE/Vocabulary/ORBvoc.txt.tar.gz" -C "$ORB_SOURCE/Vocabulary"
fi

{
    printf '%s\n' '#!/usr/bin/env bash'
    printf '%s\n' 'set -euo pipefail'
    printf '%s\n' 'BIN_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)'
    printf 'ORB_PREFIX=%q\n' "$ORB_PREFIX"
    printf 'ORB_SOURCE=%q\n' "$ORB_SOURCE"
    if [ -n "$SYSROOT_USR" ]; then
        printf 'ORB_SYSROOT_ROOT=%q\n' "$SYSROOT"
        printf 'ORB_SYSROOT=%q\n' "$SYSROOT_USR"
        printf '%s\n' 'export LD_LIBRARY_PATH="$ORB_PREFIX/lib:$ORB_SYSROOT/lib:$ORB_SYSROOT/lib/x86_64-linux-gnu:$ORB_SYSROOT_ROOT/lib:$ORB_SYSROOT_ROOT/lib/x86_64-linux-gnu:$ORB_SOURCE/lib:$ORB_SOURCE/Thirdparty/DBoW2/lib:$ORB_SOURCE/Thirdparty/g2o/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'
    else
        printf '%s\n' 'export LD_LIBRARY_PATH="$ORB_PREFIX/lib:$ORB_SOURCE/lib:$ORB_SOURCE/Thirdparty/DBoW2/lib:$ORB_SOURCE/Thirdparty/g2o/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'
    fi
    printf '%s\n' 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1'
    printf '%s\n' 'exec "$BIN_DIR/orbslam3_rgbd_native" "$@"'
} > "$BIN_DIR/orbslam3_rgbd"
chmod +x "$BIN_DIR/orbslam3_rgbd"

echo "Built ORB-SLAM3 v3 runtime successfully:"
echo "  executable:  $BIN_DIR/orbslam3_rgbd"
echo "  native:      $BIN_DIR/orbslam3_rgbd_native"
echo "  vocabulary:  $ORB_SOURCE/Vocabulary/ORBvoc.txt"
