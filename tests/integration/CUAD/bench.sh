#!/usr/bin/env bash
# bench.sh: "claude alone" vs "claude + corpus" on the CUAD contracts.
#
#   straight runs  →  CUAD_v1/         (510 PDFs, no map)
#   corpus runs    →  CUAD_v1-corpus/  (same 510 PDFs + pre-built .corpus-out/)
#
# Keeping the prompt cache fair (see corpus/tests/integration/CUAD/README.md):
#   * Every claude call uses IDENTICAL flags; only the folder and the -p text
#     differ. --exclude-dynamic-system-prompt-sections moves the per-folder bits
#     (cwd, memory path, env) out of the system prompt into the first user
#     message, so both folders share one cached tools + system-prompt prefix.
#   * Each pair starts with a cheap warm-up call in each folder, so neither run
#     pays the ~13k-token system-prompt cache write that the other skips.
#   * Pairs alternate order (S→C, C→S, …) to cancel ordering effects.
#   * Each run's first API call is checked: if it wrote more than
#     COLD_THRESHOLD tokens to the cache it's flagged COLD, and a cache-adjusted
#     cost (that write re-priced at the read rate) is reported alongside.
#
# Usage:  ./bench.sh [-n PAIRS] [PROMPT]
#         ./bench.sh -s bench-<timestamp>    # re-summarize existing logs only
# Output: ./bench-<UTC timestamp>/  with per-run stream-json logs, answers,
#         summary.tsv / summary.txt, and meta.txt
#
# Cost columns:
#   cost      what the API billed
#   adj_cost  cost with a COLD first call re-priced as if it had been warm
#   neutral   cost as if the cache behaved perfectly WITHIN the run and never
#             helped ACROSS runs: call 1 as billed; each later call reads the
#             previous call's whole context from cache and writes only the new
#             tokens. Removes mid-run cache misses and hits on earlier runs'
#             identical prefixes, the two biggest sources of noise.
#
# Env overrides: MODEL (claude-opus-5-5), COLD_THRESHOLD (5000), and $/M-token
#   rates RATE_CW (8.00) RATE_CR (0.20) RATE_IN (4.00) RATE_OUT (20.00).

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRAIGHT_DIR="$HERE/CUAD_v1"
CORPUS_DIR="$HERE/CUAD_v1-corpus"
MODEL="${MODEL:-claude-opus-5-5}"
COLD_THRESHOLD="${COLD_THRESHOLD:-5000}"
RATE_CW="${RATE_CW:-8.00}"
RATE_CR="${RATE_CR:-0.20}"
RATE_IN="${RATE_IN:-4.00}"
RATE_OUT="${RATE_OUT:-20.00}"

PAIRS=3
SUMMARIZE_ONLY=""
while getopts "n:s:h" opt; do
  case "$opt" in
    n) PAIRS="$OPTARG" ;;
    s) SUMMARIZE_ONLY="$OPTARG" ;;
    h) sed -n '2,34p' "$0"; exit 0 ;;
    *) exit 2 ;;
  esac
done
shift $((OPTIND - 1))
PROMPT="${1:-pull from this set of documents a textbook example of IP ownership and summarize it}"

STRAIGHT_PROMPT="$PROMPT"
CORPUS_PROMPT="use the command 'corpus --find' for the following prompt and answer from its output first if you can, following any file references it outputs to go deeper. the prompt: $PROMPT"

# Identical for every call. Don't add per-run flags: anything that changes the
# tools or system prompt splits the cached prefix between the two kinds of run.
FLAGS=(
  --model "$MODEL"
  --tools "Bash,Read,Grep,Glob"
  --permission-mode auto
  --allowedTools "Bash(corpus:*)"
  --strict-mcp-config --mcp-config '{"mcpServers":{}}'
  --exclude-dynamic-system-prompt-sections
  --no-session-persistence
  --output-format stream-json --verbose
)

die() { echo "bench.sh: $*" >&2; exit 1; }
command -v jq >/dev/null || die "jq not on PATH"

if [ -n "$SUMMARIZE_ONLY" ]; then
  OUT="$(cd "$SUMMARIZE_ONLY" && pwd)" || die "no such dir: $SUMMARIZE_ONLY"
  PAIRS="$(ls "$OUT"/straight-*.jsonl 2>/dev/null | wc -l | tr -d ' ')"
else
command -v claude >/dev/null || die "claude not on PATH"
if ! command -v corpus >/dev/null; then
  VENV_BIN="$(cd "$HERE/../../.." && pwd)/.venv/bin"   # repo root's venv
  [ -x "$VENV_BIN/corpus" ] || die "corpus not on PATH or in $VENV_BIN"
  export PATH="$VENV_BIN:$PATH"          # Claude's Bash tool inherits this
fi
[ -d "$STRAIGHT_DIR/full_contract_pdf" ] || die "missing $STRAIGHT_DIR/full_contract_pdf"
[ -d "$CORPUS_DIR/full_contract_pdf" ]   || die "missing $CORPUS_DIR/full_contract_pdf"
[ -d "$CORPUS_DIR/.corpus-out" ]         || die "missing $CORPUS_DIR/.corpus-out (run 'corpus .' there first)"
[ ! -e "$STRAIGHT_DIR/.corpus-out" ]     || die "$STRAIGHT_DIR/.corpus-out exists; the straight folder must not have a map"

OUT="$HERE/bench-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

show_tools() {
  jq -r --unbuffered 'select(.type=="assistant") | .message.content[] | select(.type=="tool_use")
    | "      \(.name): \(.input.command // .input.file_path // .input.pattern // (.input|tostring))"'
}

# run_claude <dir> <log> <prompt>
run_claude() {
  ( cd "$1" && claude -p "$3" "${FLAGS[@]}" ) | tee "$2" | show_tools \
    || echo "      (claude exited with an error; see $2)"
}

warm_up() {
  echo "  warm-up (both folders)"
  run_claude "$STRAIGHT_DIR" "$OUT/warmup-$1-straight.jsonl" "reply with ok" >/dev/null
  run_claude "$CORPUS_DIR"   "$OUT/warmup-$1-corpus.jsonl"   "reply with ok" >/dev/null
}
run_straight() { echo "  straight #$1  ($STRAIGHT_DIR)"; run_claude "$STRAIGHT_DIR" "$OUT/straight-$1.jsonl" "$STRAIGHT_PROMPT"; }
run_corpus()   { echo "  corpus #$1  ($CORPUS_DIR)";     run_claude "$CORPUS_DIR"   "$OUT/corpus-$1.jsonl"   "$CORPUS_PROMPT"; }

{
  echo "prompt:   $PROMPT"
  echo "model:    $MODEL"
  echo "straight: $STRAIGHT_DIR"
  echo "corpus:   $CORPUS_DIR  ($(command -v corpus))"
  echo "claude:   $(claude --version 2>/dev/null)"
  echo "flags:    ${FLAGS[*]}"
  echo "started:  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$OUT/meta.txt"

for i in $(seq 1 "$PAIRS"); do
  echo; echo "pair $i/$PAIRS"
  warm_up "$i"
  if [ $((i % 2)) -eq 1 ]; then run_straight "$i"; run_corpus "$i"
  else                          run_corpus "$i";   run_straight "$i"; fi
done
echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/meta.txt"

fi

# ---------------------------------------------------------------- summary
# Row per run: kind # cost tokens turns secs denials write1 read1 adj_cost neutral
summarize() {
  local f="$1" kind="$2" n="$3"
  if [ ! -s "$f" ]; then printf '%s\t%s\tFAILED\t\t\t\t\t\t\t\t\n' "$kind" "$n"; return; fi
  jq -rs --arg kind "$kind" --arg n "$n" --argjson cold "$COLD_THRESHOLD" \
         --argjson cw "$RATE_CW" --argjson cr "$RATE_CR" --argjson ci "$RATE_IN" --argjson co "$RATE_OUT" '
    (map(select(.type=="result")) | last) as $r
    # one usage record per API call (stream-json repeats it per content block)
    | (map(select(.type=="assistant") | .message | {id, u: .usage})
       | reduce .[] as $x ([]; if length > 0 and .[-1].id == $x.id then . else . + [$x] end)
       | map(.u)) as $calls
    | if $r == null or ($calls | length) == 0 then [$kind, $n, "FAILED", "", "", "", "", "", "", "", ""] else
      ($r.usage) as $u
      | $calls[0] as $u1
      | ($u1.cache_creation_input_tokens // 0) as $w1
      | ($calls | map(.input_tokens + .cache_creation_input_tokens + .cache_read_input_tokens)) as $ctx
      | ((($u1.input_tokens * $ci + $w1 * $cw + $u1.cache_read_input_tokens * $cr)
         + ([range(1; $ctx | length) | $ctx[. - 1] * $cr + ([$ctx[.] - $ctx[. - 1], 0] | max) * $cw] | add // 0)
         + ($calls | map(.output_tokens) | add) * $co) / 1e6) as $neutral
      | [ $kind, $n, $r.total_cost_usd,
          ($u.input_tokens + $u.cache_creation_input_tokens + $u.cache_read_input_tokens + $u.output_tokens),
          $r.num_turns, ($r.duration_ms / 1000), ($r.permission_denials | length),
          $w1, ($u1.cache_read_input_tokens // 0),
          (if $w1 > $cold then $r.total_cost_usd - $w1 * ($cw - $cr) / 1e6 else $r.total_cost_usd end),
          $neutral ]
      end
    | @tsv' "$f"
}

ROWS="$OUT/summary.tsv"
printf 'kind\t#\tcost\ttokens\tturns\tsecs\tdenials\twrite1\tread1\tadj_cost\tneutral\n' > "$ROWS"
for i in $(seq 1 "$PAIRS"); do
  summarize "$OUT/straight-$i.jsonl" straight "$i" >> "$ROWS"
  summarize "$OUT/corpus-$i.jsonl"   corpus   "$i" >> "$ROWS"
  for k in straight corpus; do
    jq -r 'select(.type=="result") | .result' "$OUT/$k-$i.jsonl" > "$OUT/$k-$i.answer.md" 2>/dev/null || true
  done
done

echo
awk -F'\t' -v cold="$COLD_THRESHOLD" '
  NR == 1 { printf "%-9s %2s %9s %9s %9s %9s %6s %7s %4s %8s %8s  %s\n", "run", "#", "cost", "adj_cost", "neutral", "tokens", "turns", "secs", "deny", "write1", "read1", "cache"; next }
  $3 == "FAILED" { printf "%-9s %2s   FAILED\n", $1, $2; next }
  {
    state = ($8 > cold) ? "COLD" : "warm"; if (state == "COLD") ncold++
    printf "%-9s %2s %9.4f %9.4f %9.4f %9d %6d %7.1f %4d %8d %8d  %s\n", $1, $2, $3, $10, $11, $4, $5, $6, $7, $8, $9, state
    n[$1]++; c[$1] += $3; t[$1] += $4; u[$1] += $5; s[$1] += $6; a[$1] += $10; z[$1] += $11
  }
  END {
    print ""
    printf "%-9s %2s %9s %9s %9s %9s %6s %7s\n", "mean", "n", "cost", "adj_cost", "neutral", "tokens", "turns", "secs"
    for (k in n) printf "%-9s %2d %9.4f %9.4f %9.4f %9d %6.1f %7.1f\n", k, n[k], c[k]/n[k], a[k]/n[k], z[k]/n[k], t[k]/n[k], u[k]/n[k], s[k]/n[k]
    if (n["straight"] && n["corpus"]) {
      sc = c["straight"]/n["straight"]; cc = c["corpus"]/n["corpus"]
      sa = a["straight"]/n["straight"]; ca = a["corpus"]/n["corpus"]
      st = t["straight"]/n["straight"]; ct = t["corpus"]/n["corpus"]
      su = u["straight"]/n["straight"]; cu = u["corpus"]/n["corpus"]
      ss = s["straight"]/n["straight"]; cs = s["corpus"]/n["corpus"]
      sz = z["straight"]/n["straight"]; cz = z["corpus"]/n["corpus"]
      printf "\nsavings: cost %.1f%%  adj_cost %.1f%%  neutral %.1f%%  tokens %.1f%%  turns %.1f%%  time %.1f%%\n", 100*(sc-cc)/sc, 100*(sa-ca)/sa, 100*(sz-cz)/sz, 100*(st-ct)/st, 100*(su-cu)/su, 100*(ss-cs)/ss
    }
    if (ncold) printf "\nWARNING: %d run(s) started COLD (first-call cache write > %d tokens); compare adj_cost.\n", ncold, cold
    else print "\nall runs started warm"
  }' "$ROWS" | tee "$OUT/summary.txt"

echo; echo "output: $OUT"
