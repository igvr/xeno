#!/bin/bash
# After pass 1: the served pack from the checkpoint, the allocation plan and pass 1's layers (docs/RECIPE.md, step 5).
#   1. CEEPUQ layer files: pass 1's layers byte-copied into <pack>/ceepuq/L<l>.ceepuq (xeno-ceepuq-import)
#   2. the pack: xeno-convert with the plan (CEEPUQ-coded experts left out, 'x' experts exact F4I in the node segments,
#      'g' experts and every layer's shared expert exact MXFP4 on the GPU), the main layers' attention on the GPU,
#      DSpark drafter experts F4I, the token embedding as a row file
#   3. Engram metadata, the tables, the plan and pass 1's layer metadata (routing counts) into the pack
#   4. the placement plan (xeno-plan: the coldest CEEPUQ experts into the DDR tier until every node fits) and serve.json
#
#   CK=<checkpoint> PLAN=<allocate.py plan> PASS1=<pass1.py --out> PACK=<new pack dir> \
#   NODE_GB=<8 values> DDR_GB=<per DDR group> [DDR_GROUPS=0,0,0,0,0,0,0,0] recipe/build_pack.sh
#
# NODE_GB: node memory free for the model per node after a clean boot, with the 1 GiB page pools of the pack set up
# (`xeno topo` lists it); DDR_GB: free DDR per DDR group (DDR_GROUPS: the group of every node, default by socket).
# The other xeno-plan settings default to the served pack's: RESERVE_GB, RUNTIME_GB, DDR_RESERVE_GB, CHUNK, CONTEXT.
# BUILD: the CMake build tree (default build/). ENGRAM_REUSE: a directory with engram_l<L>.bin of an earlier pack
# to hard-link instead of writing ~200 GB again. Steps whose output exists are skipped (rerun after a failure).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CK:?checkpoint directory}" "${PLAN:?allocate.py plan}" "${PASS1:?pass1.py --out directory}" "${PACK:?pack directory}"
: "${NODE_GB:?node memory per node, GB}" "${DDR_GB:?DDR per DDR group, GB}"
BUILD=${BUILD:-build}
PY=${PY:-python3}
TABLES=${TABLES:-recipe/tables/ceepuq_tables_s256.bin}
RESERVE_GB=${RESERVE_GB:-0.49}
RUNTIME_GB=${RUNTIME_GB:-0.421,0.421,0.421,0.421,0.282,0.282,0.282,0.282}
DDR_RESERVE_GB=${DDR_RESERVE_GB:-1.0}
CHUNK=${CHUNK:-2048}
CONTEXT=${CONTEXT:-1048576}
say() { echo "$(date '+%F %T') $*"; }

[ -f "$PASS1/pass1.log" ] && grep -qx DONE "$PASS1/pass1.log" || { say "$PASS1: pass 1 has not written DONE"; exit 1; }
NL=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['layers']))" "$PLAN")
[ "$(ls "$PASS1"/layer_*.json | wc -l)" = "$NL" ] || { say "$PASS1: not $NL layer files"; exit 1; }
mkdir -p "$PACK"

say "1/4 CEEPUQ layer files"
"$BUILD/apps/xeno-ceepuq-import" --recipe "$PASS1" --tables "$TABLES" --out "$PACK/ceepuq"

say "2/4 the pack"
if [ ! -f "$PACK/manifest.json" ]; then
  # the plan + every layer's shared expert on the GPU: xeno-convert's "gpu" list
  $PY - "$PLAN" "$PACK/convert_plan.json" <<'PYEOF'
import json, sys
p = json.load(open(sys.argv[1]))
p["gpu"] = sorted(set(p.get("gpu", [])) | {f"l{l}.shared" for l in p["layers"]})
json.dump(p, open(sys.argv[2], "w"))
PYEOF
  "$BUILD/apps/xeno-convert" --arch dsv4 --src "$CK" --out "$PACK" --nodes 8 --experts "plan:$PACK/convert_plan.json" \
    --drafter-experts f4i --embed-file --gpu-attn --no-o-split ${ENGRAM_REUSE:+--engram-reuse "$ENGRAM_REUSE"}
fi

say "3/4 Engram metadata, tables, plan, routing counts"
[ -f "$PACK/engram_meta.bin" ] || $PY scripts/engram_meta.py --ckpt "$CK" --out "$PACK/engram_meta.bin"
cp "$TABLES" "$PACK/$(basename "$TABLES")"
cp "$PLAN" "$PACK/recipe_plan.json"
mkdir -p "$PACK/recipe"
cp "$PASS1"/layer_*.json "$PACK/recipe/"

say "4/4 placement plan and serve.json"
"$BUILD/apps/xeno-plan" --ceepuq "$PACK/ceepuq" --pack "$PACK" --counts "$PACK/recipe" --node-gb "$NODE_GB" \
  --ddr-gb "$DDR_GB" ${DDR_GROUPS:+--ddr-groups "$DDR_GROUPS"} --reserve-gb "$RESERVE_GB" --runtime-gb "$RUNTIME_GB" \
  --ddr-reserve-gb "$DDR_RESERVE_GB" --prefill-chunk "$CHUNK" --context "$CONTEXT" --engram-cache-rows 65536 \
  --out "$PACK/placement.json"
$PY - "$PACK/serve.json" "$(basename "$TABLES")" "$CONTEXT" "$CHUNK" <<'PYEOF'
import json, sys
json.dump({"ceepuq": "ceepuq", "ceepuq-tables": sys.argv[2], "ceepuq-plan": "placement.json",
           "context": int(sys.argv[3]), "prefill-chunk": int(sys.argv[4]), "o-share": 2}, open(sys.argv[1], "w"), indent=2)
PYEOF
say "pack built: $PACK ($(du -sh "$PACK" | cut -f1)). Next: sudo scripts/setup-host.sh $PACK, then xeno chat --pack $PACK"
