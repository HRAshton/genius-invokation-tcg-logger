# Offline Ollama frame-routing experiment

The probe asks a local vision model to select readable frames for existing
recognition tools. It writes proposals to JSONL and never changes replay state
or invokes gameplay input. The model's phase and tool choices are hypotheses.
The `proposal` field retains the raw answer. `tool_requests` excludes requests
incompatible with the proposed starting-hand, menu or result screen. A wrong
phase can therefore suppress a useful request.
Card identification is routed only for the starting hand or a proposed card
presentation, so ordinary character portraits do not trigger it.

Install Ollama and make `qwen3-vl:2b-instruct` available locally. Start the
server on `127.0.0.1:11434`. Python dependencies, FFmpeg and FFprobe are also
required. From the repository root in PowerShell

```powershell
$env:PYTHONPATH = 'src'
python -B -m gil_replay.ollama_probe 'match.mkv' --out artifacts/probe.jsonl --limit 2
python -B -m gil_replay.ollama_corpus 'A:\tmp\mahamatra' --out artifacts/pilot.jsonl --sessions 4 --windows 1 --images 2
```

The corpus command expects session directories containing MKV segments. It
selects evenly spaced sessions in sorted order, the middle segment of each,
and evenly spaced windows within that segment. Source-relative timestamps
are estimated from the seek position and sampling rate. Existing output files
are never overwritten. Use `--timeout` for slow inference and `--context` to
adjust the Ollama context size. Increasing images can exceed the context or
available VRAM. The corpus command prints counts and latency statistics.

JSONL contains unlabelled model proposals, latency and Ollama timing fields.
These do not measure accuracy. Inspect source frames and annotate visible
facts before calculating precision or recall. The sequential model loop is
for offline experiments and has no real-time throughput guarantee.

## Initial pilot

On a GTX 1650 (4 GiB), the local `qwen3-vl:2b-instruct` Q4_K_M model
produced valid JSON for four two-image windows from four sessions. Warm
requests took 31.3–34.4 seconds each; the first smoke request took 107.5
seconds including model loading. The model digest was
`afc393e3572c07db0bc84aa460d928a16c75f3fbb9ca9e0dccc4fbd2dafb573e`.
These are small-sample timings and depend on cache and hardware state.

The initial prompt requested all five tools on every window, including a
starting-hand screen with no board counters. Manual inspection also found
visible animation and selection in examples labelled stable. The phase guard
and prompt guidance were added after this pilot. A structured-generation
HTTP 500 occurred during follow-up testing, so the client retries that status
once. The pilot has no ground-truth annotations and establishes no accuracy
or live-processing claim.
