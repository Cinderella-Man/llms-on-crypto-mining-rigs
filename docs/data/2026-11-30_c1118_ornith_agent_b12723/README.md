# Ornith on the upstream b12723 candidate: one coding-agent run against the control (C1118 gate 26, Q1851; 2026-11-30)

**In plain words.** The v5 engine's candidate merge of upstream llama.cpp's tag b12723 (`pascal-p106-v5-cand-b12723`
`caf27fdae`) has to show, before `pascal-p106-v5` moves to it, that it runs each release model's coding-agent sessions
as well as the current engine. This folder is Ornith-1.5-122B Pascal N2P GGUF's run (a backward-compatibility check):
one coding-agent run of Ornith's v5 preset on the candidate, then one run of the same command on the control build,
on one boot of the second rig.

**Status:** running. The class rule below was fixed and pushed before the candidate's tasks ended.

## The runs

| Run | Arm | Engine | `llama-server` md5 |
|---|---|---|---|
| 1 | `o5new` | the candidate `caf27fdae` (`pascal-p106-v5` `2d839da1d` with upstream b12723 merged) | `664f7fecc154b80a90f830ba5e76f378` |
| 2 | `o5ref` | the control `eee615cdb` (`pascal-p106-v5-cand-b12674`) | `2727faf28b5b34dfe42399a9d431da67` |

Both through [run/ornith_preset.sh](run/ornith_preset.sh): Ornith's v5 preset as it stands
([release/ornith-v5/settings.env](../../../release/ornith-v5/settings.env): the Q8_0 attention cache and pull
request 9's three attention switches), the 12 bug-fix tasks of [bench/agent_check](../../../bench/agent_check/README.md)
at 49,152 tokens. The started command is C1102's `kdp` arm's (`o5kdpa`, `o5kdpb`,
[2026-11-25_c1102_kdp_agent](../2026-11-25_c1102_kdp_agent/README.md)) byte for byte, the engine's path the only
difference between the two runs here.

**Why the control is `eee615cdb`:** `pascal-p106-v5` is `2d839da1d`, the candidate's merge base, but no rig holds a
build of it that was made the way the candidate was (its Docker tarball is on the build machine only). `eee615cdb` is on
the rig, is the engine C1102's runs of this preset used, and rows 12c and 12d of the same gate took it as the control.
`2d839da1d`'s seven merges on top of it change no model graph and no kernel a release file runs with their switches
unset (log flushing, a test seed, host profile anchors, a test's tie rule, a test fault's factor, the 64-row tile behind
`GGML_CUDA_MMQ_J64_I64`, an NVML probe at start).

## The class rule (fixed before the candidate's tasks ended)

[run/class.py](run/class.py): one run of each engine on the same rig and boot gives neither a spread of its own, so the
band per measure is the larger of the gap between C1102's two runs of this same started command on `eee615cdb`
(`o5kdpa`, `o5kdpb`: one rig, one boot) and 1 % of the control's value. A measure is a gain or a loss only where the
candidate differs from the control by more than the band, else negligible. Measures: minutes a task at equal work
(`v3ka`'s work), generation tok/s, ms a decode step at the two runs' shared mix of contexts, prompt tok/s, first token
median, p90 and on a task's first turn, prompt tokens read a task, reply tokens re-read a task, the longest first-token
wait. On C1102's own tables the rule classes `o5kdpb` against `o5kdpa` negligible on every measure.

**The gate passes** when the candidate passes all 12 tasks with no server error and no measure is a loss.

## Files

| File | What |
|---|---|
| [run/ornith_preset.sh](run/ornith_preset.sh) | one run of Ornith's v5 preset on the engine `BIN` (arm `NAME`) |
| [run/class.py](run/class.py) | the class of the candidate's run against the control's, with C1102's gap (at least 1 %) as the band |
| [run/tables.sh](run/tables.sh) | this folder's tables from the runs' collected logs, and with both runs the class |
