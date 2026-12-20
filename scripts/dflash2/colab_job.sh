# DFlash 2 on a Colab T4 (Nanbeige 4.3-3B): identity, reference check, speed.
#
#   scripts/run_job.sh start /content/job scripts/dflash2/colab_job.sh
#
# Needs the binaries in /content/amafloat/bin (scripts/colab_setup.sh bin TARBALL) and this
# repository's scripts/ in /content/scripts. Results: /content/results/dflash2/.
# SKIP_IDENTITY=1: only the CHAT --hz run the reference check needs; ROUNDS: speed rounds (3).
set -o pipefail
S=/content/scripts
B=/content/amafloat/bin
R=/content/results/dflash2
M=/content/models
mkdir -p "$R"
step() { echo "RUNNING: $1" > "$JOB_STATUS"; echo "== $1 ($(date +%T))"; }

step download
bash $S/colab_setup.sh model nanbeige AmaLS367/Nanbeige4.3-3B-AmaFloat
bash $S/colab_setup.sh model nanbeige-df Nanbeige/Nanbeige4.3-3B-Dflash2
step "compress drafter"
mkdir -p $M/nanbeige-df-amaf
$B/amafloat compress $M/nanbeige-df $M/nanbeige-df-amaf
cp $M/nanbeige-df/config.json $M/nanbeige-df-amaf/
$B/amafloat info $M/nanbeige-df-amaf/model.amaf | tee $R/drafter-info.txt
nvidia-smi -lgc 1590 || true

CHAT="Explain to a curious teenager why the sky is blue and why sunsets are red, with an everyday analogy."
CODE="Write a Python function that parses an ISO 8601 date string without external libraries, with docstring and tests."
MATH="Solve step by step: a train leaves at 9:40 at 72 km/h, a second one at 10:15 at 90 km/h on the same track. When does the second catch up?"
run() {  # NAME PROMPT EXTRA...
    local name=$1 prompt=$2
    shift 2
    $B/amafloat-run --model $M/nanbeige --weights $M/nanbeige --ctx 2048 --chat --prompt "$prompt" --max-tokens 400 "$@" > "$R/$name.txt" 2>&1
    awk '/^--- output ---/{f=1;next} /^prefill: /{f=0} f' "$R/$name.txt" > "$R/$name.out"
    echo "$name: $(grep -E '^(decode|spec) ' "$R/$name.txt" | tr '\n' ' ')"
}

step identity
ok=0 n=0
ids=(CHAT CODE MATH); [ -n "${SKIP_IDENTITY:-}" ] && ids=(CHAT)
for p in "${ids[@]}"; do
    for q in bf16 hz; do
        [ -n "${SKIP_IDENTITY:-}" ] && [ $q = bf16 ] && continue
        hz=(); [ $q = hz ] && hz=(--hz)
        run "id-$p-$q-plain" "${!p}" "${hz[@]}"
        AMAF_DFLASH_DUMP="$R/dump-$p-$q.jsonl" run "id-$p-$q-dflash" "${!p}" "${hz[@]}" --dflash $M/nanbeige-df-amaf
        n=$((n + 1))
        if cmp -s "$R/id-$p-$q-plain.out" "$R/id-$p-$q-dflash.out"; then ok=$((ok + 1)); else echo "DIFFERENT: $p $q"; fi
    done
done
echo "identity: $ok of $n identical" | tee $R/identity.txt

step "reference check"
bash $S/colab_setup.sh model nanbeige-orig Nanbeige/Nanbeige4.3-3B
pip install -q -U "transformers>=5.19" 2>&1 | tail -2
python3 $S/dflash2/ref_check.py $M/nanbeige-orig $M/nanbeige-df $R/dump-CHAT-hz.jsonl | tee $R/ref-check-chat.txt | tail -3

step speed
for round in $(seq 1 "${ROUNDS:-3}"); do
    for p in CHAT CODE MATH; do
        for q in bf16 hz; do
            hz=(); [ $q = hz ] && hz=(--hz)
            run "sp-$p-$q-plain-$round" "${!p}" "${hz[@]}"
            run "sp-$p-$q-spec-$round" "${!p}" "${hz[@]}" --spec
            run "sp-$p-$q-dflash-$round" "${!p}" "${hz[@]}" --dflash $M/nanbeige-df-amaf
        done
    done
done
grep -H -E '^(decode|spec) ' $R/sp-*.txt > $R/speed.txt
echo "done"
