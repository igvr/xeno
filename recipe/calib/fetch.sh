#!/bin/sh
# Raw sources for the coding / cyber / RE / terminal calibration set -> $1
set -e
OUT=${1:?usage: fetch.sh <raw dir>}
PY=${PY:-python3}  # a python with numpy / torch
dl() { repo=$1; shift; $PY -I -c "
import sys
from huggingface_hub import hf_hub_download
for f in sys.argv[2:]:
    print(hf_hub_download(sys.argv[1], f, repo_type='dataset', local_dir=sys.argv[1].replace('/','__').join(['$OUT/',''])))
" "$repo" "$@"; }
T=synthetic_tasks/skill_based
dl nvidia/Nemotron-Terminal-Corpus $T/medium/security/data_filtered.parquet $T/easy/security/data_filtered.parquet \
   $T/medium/system_administration/data_filtered.parquet $T/medium/debugging/data_filtered.parquet \
   $T/medium/software_engineering/data_filtered.parquet $T/medium/file_operations/data_filtered.parquet
dl open-thoughts/OpenThoughts-Agent-v1-SFT data/train-00000-of-00001.parquet
dl SWE-bench/SWE-smith-trajectories data/ticks-00000-of-00008.parquet
dl LLM4Binary/decompile-ghidra-100k data/train-00000-of-00001.parquet
dl LLM4Binary/decompile-bench data-00000-of-00017.arrow
dl Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset CyberSec-Dataset_escaped.jsonl
dl CyberNative/Code_Vulnerability_Security_DPO secure_programming_dpo.json
dl AlicanKiraz0/All-CVE-Records-Training-Dataset all_cve_database.jsonl
dl open-r1/codeforces-cots solutions/train-00000-of-00010.parquet
dl codeparrot/github-code-clean data/train-00000-of-00880.parquet data/train-00001-of-00880.parquet data/train-00002-of-00880.parquet
dl HuggingFaceTB/smollm-corpus cosmopedia-v2/train-00000-of-00104.parquet
echo FETCH DONE
