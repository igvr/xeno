#!/bin/bash
# Reads the checkpoint's layer shards into the page cache ahead of a pass (pass0.py / pass1.py read them from a slow
# disk): stays AHEAD shards in front of the pass's finished layers (<out>/layer_XX.json), so the cache never has to
# drop a shard the pass has not used yet. Layer l is in shard l + 3 (model-00003 = layer 0); shards 47 / 48 (the Engram
# tables, 203 GB, random row reads) are left to the pass.
#   prestage.sh <checkpoint dir> <pass out dir> [ahead = 6]
CK=$1; OUT=$2; AHEAD=${3:-6}
next=3
while [ $next -le 46 ]; do
  done_layers=$(ls "$OUT"/layer_*.json 2>/dev/null | wc -l)
  if [ $next -le $((done_layers + 3 + AHEAD)) ]; then
    f=$(printf "%s/model-%05d-of-00048.safetensors" "$CK" $next)
    [ $next -ge $((done_layers + 3)) ] && dd if="$f" of=/dev/null bs=16M status=none
    next=$((next + 1))
  else
    sleep 5
  fi
done
