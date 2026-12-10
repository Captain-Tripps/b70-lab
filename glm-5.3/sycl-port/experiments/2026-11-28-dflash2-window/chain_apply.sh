#!/bin/bash
# Rebuild the live GLM DFlash chain source from the saved patches, on a copy of the recipe L14 tree.
# Order = the live chain: al16 -> winq stack (winq, spinfence, pti, mvb, mvb2, tp, tp2) -> iq3xxs -> q6 recenter -> drafter xmx.
set -e
W=/mnt/d/maya-sycl/glm-dflash-rebuild-20261210
P=$W/patches
A=$W/tree-a        # through iq3xxs
T=$W/tree          # final (q6 recenter writes a new tree)
[ -e $A ] || [ -e $T ] && { echo "tree-a or tree exists - refusing"; exit 1; }
cp -a /mnt/d/maya-sycl/recipe-test/tree $A
rm -f $A/link/generate.exe
PY=/mnt/c/Python314/python.exe; w() { wslpath -w "$1"; }
CORE=$(w $A/src/core); KF=$(w $A/src/kernels/cuda/glm_fast.dp.cpp)
cd $P/winq
echo "== al16";      $PY $(w $P/decode-lessons/glm_r3_al16.py) $KF
echo "== winq";      $PY glm_winq.py $CORE glm_winq.hpp
echo "== spinfence"; $PY glm_spinfence.py $KF
echo "== pti";       $PY glm_pti.py $CORE
echo "== mvb";       $PY glm_mvb.py $CORE
echo "== mvb2";      $PY glm_mvb2.py $CORE
echo "== tp";        $PY glm_tp.py $CORE glm_tp.hpp
echo "== tp2";       $PY glm_tp2.py $CORE $KF
echo "== iq3xxs";    $PY $(w $P/iq3xxs-down/glm_iq3xxs_sign.py) $(w $A)
echo "== q6 recenter (new tree)"; $PY $(w $P/q6-recenter/q6-byte-recenter-patch.py) $(w $A) $(w $T)
mkdir -p $T/link
cp $T/src/core/glm_dflash.dp.cpp $W/glm_dflash.pre-xmx.cpp
echo "== drafter xmx"; $PY $(w $P/drafter-xmx/engine/dflash-xmx-patch.py) $(w $T)
echo "== xmx diff vs saved diff"
diff -u $W/glm_dflash.pre-xmx.cpp $T/src/core/glm_dflash.dp.cpp | tr -d '\r' | grep -E '^[+-]' | grep -vE '^(\+\+\+|---)' > $W/xmx-mine.txt || true
tr -d '\r' < $P/drafter-xmx/engine/glm_dflash.dp.cpp.diff | grep -E '^[+-]' | grep -vE '^(\+\+\+|---)' > $W/xmx-saved.txt
cmp -s $W/xmx-mine.txt $W/xmx-saved.txt && echo "XMX DIFF IDENTICAL ($(wc -l < $W/xmx-mine.txt) lines)" || { echo "XMX DIFF DIFFERS"; diff $W/xmx-saved.txt $W/xmx-mine.txt | head -20; }
echo "== changed files vs recipe tree"
for f in $(cd $T && find src -type f \( -name '*.cpp' -o -name '*.hpp' \)); do
  o=/mnt/d/maya-sycl/recipe-test/tree/$f
  [ -f $o ] || { echo "NEW $f"; continue; }
  cmp -s $o $T/$f || echo "MOD $f"
done
echo CHAIN_APPLIED
