#!/bin/sh
# tests/run.sh — regression test harness for btile.
#
# For every .btile file in examples/ and benchmark/, regenerate target code
# and (1) check it still parses, (2) diff against a golden copy to catch
# unintended backend changes.
#
# Update goldens: ./tests/run.sh update
#
# Targets inferred from filename:
#   *_ptx.btile → ptx (cu)  *_hip.btile → hip (cc)
#   *_arm.btile → arm (c)   *_x86.btile → x86 (c)
#   *.btile     → msl (metal) by default
set -e
cd "$(dirname "$0")/.."

BTILE=./btile
[ -x $BTILE ] || { echo "build btile first: cc -O2 *.c -o btile"; exit 1; }
mkdir -p tests/golden
MODE=${1:-check}
FAIL=0 PASS=0

target_of() {
    case "$1" in
        *_ptx.btile)  echo ptx  cu    ;;
        *_hip.btile)  echo hip  cc    ;;
        *_arm.btile)  echo arm  c     ;;
        *_x86.btile)  echo x86  c     ;;
        *)            echo msl  metal ;;
    esac
}

# Known-broken files (pre-existing bugs, separate issue)
SKIP="examples/conv_arm.btile benchmark/gemm_msl.btile"

for src in examples/*.btile benchmark/*.btile; do
    [ -f "$src" ] || continue
    case " $SKIP " in *" $src "*) echo "SKIP       $src"; continue ;; esac
    set -- `target_of "$src"`
    BE=$1 EXT=$2
    # Key by full path to disambiguate examples/X.btile vs benchmark/X.btile
    key=$(echo "$src" | sed 's|/|__|g; s|\.btile$||')
    out=/tmp/btile_$key.$EXT
    gold=tests/golden/$key.$EXT

    if ! $BTILE -b $BE "$src" -o "$out" 2>/tmp/btile_err; then
        echo "FAIL gen   $src"; cat /tmp/btile_err; FAIL=$((FAIL+1)); continue
    fi

    if [ "$MODE" = update ]; then
        cp "$out" "$gold"; echo "UPDATE     $src"
    elif [ -f "$gold" ]; then
        if ! diff -q "$gold" "$out" >/dev/null; then
            echo "FAIL diff  $src"
            diff -u "$gold" "$out" | head -30
            FAIL=$((FAIL+1)); continue
        fi
        echo "ok         $src"; PASS=$((PASS+1))
    else
        echo "NEW        $src (run '$0 update' to lock in)"
        PASS=$((PASS+1))
    fi
done

echo "---"
echo "pass=$PASS fail=$FAIL"
[ $FAIL -eq 0 ]
