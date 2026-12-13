# Components

The parts of polisys, module by module. The policy model is described in [MODEL.md](../src/polisys/MODEL.md). For the
big picture start with the [README](../README.md) and the [design](design.md).

## Two ways a policy comes in

| | Offline (before the run) | Online (during the run) |
|---|---|---|
| Source | Documents: PDF, DOCX, HTML, Markdown, text; one or several | Tool output (emails, sheets, tickets) and the user's request |
| Code | `compile/documents.py` → `builder.build_policy_set` (or the skill) | `intake.OnlinePolicyIntake` |
| Output | `PolicyBuild` (rules, step graphs, links, coverage) | overlay rules for this thread |

## Offline: build a policy

```python
from polisys.compile.documents import load_policy_set
from polisys.compile.builder import build_policy_set
from polisys.llm import openai_json_model

ps = load_policy_set(["sop.pdf", "update_memo.md"], {"update_memo": {"effective_date": "2026-10-01"}})
build = build_policy_set(ps, tool_specs, openai_json_model("openai/gpt-oss-120b"), cache_dir=".policy_cache")
print(build.stats, build.validation)
```

Or from the shell (also used by the policy compiler skill, `skill/SKILL.md`, in any agent harness):

```bash
python -m polisys.cli convert sop.pdf update_memo.md -o set.json --meta meta.json
python -m polisys.cli build set.json --tools tools.json -o build.json --model openai/gpt-oss-120b
python -m polisys.cli validate build.json --tools tools.json --set set.json
# a policy package written by a person or an agent (the skill): draft.json + set.json -> package.json
python -m polisys.cli pack set.json draft.json -o package.json --harness claude-code --model <model> --tools tools.json
python -m polisys.cli validate package.json --tools tools.json
```

Pipeline: read documents (docling for PDF/DOCX/HTML) → learn each document's structure (heading and reference
styles; `compile/structure.py`) → classify statement types (`compile/classify.py`) → links (`compile/handlers/links.py`) → rules from tables
by code (`compile/handlers/tables.py`) → step graphs (`compile/handlers/procedures.py`) → rules from prose by a small model
(`compile/handlers/prose.py`) → repair rejected rules → fold exceptions, drop superseded rules → repair the rule set
(`compile/rule_repair.py`: tools for `verify` rules, typed rules for `verify` rules, role rules from grant tables at `remind`,
`when` values as lists, guidance for a `verify` rule no write can trigger) → validate (`compile/validate/`).

## Run time

A profile (a YAML file, `runtime/profile.py`) sets every component, and a policy package holds the rules. `build_runtime`
gives the hooks, the tools and the notes for one task. The components are listed in `runtime/registry.py`; each one's settings
(`Settings`) and its `build` function are in its own file. Policy switches in the environment do not exist; only secrets and
the gateway address come from there.

```python
from polisys.package import load_package
from polisys.runtime.profile import load_config
from polisys.runtime import RunContext, build_runtime

cfg = load_config("profiles/my-profile.yaml")
parts = build_runtime(cfg, load_package("packages/my-policy/package.json"), RunContext(task_id="t1", tool_specs=tool_specs))
agent = MyAgent(tools=tools + parts.tools, hooks=parts.hooks)  # any host that runs the hook contract, see docs/hooks.md
```

| Module | What it does |
|---|---|
| `package/model.py`, `MODEL.md` | The policy model and its documentation |
| `package/files.py` | The policy package (one JSON file per policy): load, save, and convert builds and store graphs to it and back. Components read it with `from_package(pkg, ...)` |
| `compile/documents.py`, `compile/structure.py` | Read documents; sections, statements, structure profiles |
| `compile/classify.py` | Statement types (code for tables, a model for prose) |
| `compile/handlers/` | Rules from tables and prose, links, procedures |
| `compile/validate/` | Rule and build checks; build-twice diff |
| `compile/builder.py` | The offline pipeline (and the older single-document `build`) |
| `checks/rules/` | Typed rules enforced at the hooks (code and Cedar checkers) |
| `checks/procedure_monitor.py` | Step graphs during the run |
| `experimental/finish/ledger/` | The ledger: at the final reply, code checks what the policy requires against the calls that succeeded; one follow-up with known values, never for blocked work |
| `sources/intake/`, `sources/detectors.py`, `checks/facts.py` | Online intake: detection (code, decision model), extraction, write verifier |
| `llm.py` | Small-model clients (any OpenAI-compatible gateway) with usage counts |
| `cli.py`, `skill/` | Command line and the harness-neutral policy compiler skill |

Nothing in this package is specific to a benchmark or a document type.

## Core and experimental components (2026-11-19)

A component is **core** when it is on in a profile whose gain over the agent alone was shown on a held-out task set, by a
decision rule written before the run. The evidence belongs to the profile: no run measured one of its components alone.
Every other component is **experimental**: a profile can turn it on, and it is not a recommended default.

`polisys explain <profile>` shows the status of each component and of each profile key of the second table below that
the profile turns on, so an experimental setting of a core component is seen. The status of each key is also in
`runtime/registry.py` (`SETTING_STATUS`), and a test compares the two: change both together. The rows with no profile
key are hooks that the host application builds itself; `explain` does not show them.

Profiles with a held-out gain:

| Profile | Components on | Held-out result (agent alone → with the profile) |
|---|---|---|
| Rules from data | typed rules, online intake with discovery, verifier, write decisions, read-before-write reminder, requirements tracker | AutomationBench, 42 tasks x 3 trials, gpt-oss-120b: strict 4.0 → 11.9 (p 0.032), partial 38.4 → 48.0 |
| Listing and read-back | online intake with listing, superseded rules dropped, read-back note | Same set, gpt-oss-120b: strict 4.0 → 15.9 (p 0.004), partial 38.4 → 54.4. Haiku 5.5: no gain shown, no harm |
| Read-back | read-back note | EnterpriseOps-Gym HR, 80 tasks x 3 trials, Haiku 5.5: strict 15.8 → 19.6 (p 0.025), partial 52.5 → 56.5 |

A row whose profile key is "none: the host builds ..." is a hook that the host application builds itself, switched on by
environment settings of the evaluation repository and not by a profile, so `polisys explain` does not list it.

| Component | Profile key | Status | Why |
|---|---|---|---|
| Typed rules, procedure monitor | `checkers.rules` | Core | In "Rules from data". Role rules made from grant tables failed the no-harm check on two service-desk domains: keep them at `remind` |
| Online intake, detectors, listing | `sources.data`, `sources.listing` | Core | In both AutomationBench profiles |
| Verifier, write decisions | `checkers.verifier`, `decisions` | Core | In "Rules from data" |
| Requirements tracker | `organizers.requirements_tracker` | Core | In "Rules from data". Alone it was neutral, and harmful when its items were wrong |
| Read-back note (`guidance/work_method.py`) | `notes.work_method: [readback]` | Core | Held-out gain on HR |
| Other work-method notes (finish check, lookup retry, quoted values; `experimental/guidance/work_method_notes.py`) | `notes.work_method` | Experimental | Tuning gain on 5 HR tasks; held-out gain not shown; no harm |
| Gate | `checkers.gate` | Experimental | Gain only in-sample (3 tasks with written SOPs) |
| Procedure guide, procedure tools, procedure push | `organizers.guide`, `organizers.procedure_tools`, `organizers.procedure_push` | Experimental | Guide: gain only in-sample. Tools alone: no gain |
| Obligation ledger, request checklist | `obligations` | Experimental | Held-out gain not shown; no harm |
| Tool notes, default values, policy lines, code guards | `notes.tool_notes`, `checkers.default_values`, `notes.policy_lines`, `checkers.guard_code` | Experimental | Held-out gain not shown; no harm |
| Narrow write checks of the online intake: the request's conditions as a statement and proof from the data shown (verifier), a summary that names skipped items, a call that undoes a message of the run (`sources/intake/message_checks.py`) | `checkers.verifier.request_conditions`, `checkers.verifier.proven_only`, `checkers.unasked_report`, `checkers.own_message_undo` | Experimental | AutomationBench, DeepSeek-V4.1-Flash, 2026-11, tuning tasks, one trial per arm. Offline on recorded writes: on 20 selected writes 7 of 10 wrong writes flagged for the right reason and 0 of 8 correct ones; on 19 other writes 3 of 5 and 1 of 10. Live, `checkers.unasked_report` alone with listing and no turn after the final answer: strict pass 77.8% and 80.0% in two runs on 90 tasks, against 61.1% for the agent alone (+17 to +19 points; the first run passes the no-harm rule against the agent alone), and of 40 stops read by hand 29 were right. The effect over listing alone was +9.4 points on 80 tasks (p 0.039). The rules check did not help live (29 of 48 stops wrong) and 11 of 15 stops of the own-message undo check came after the final answer, in a read-back turn; both stay off. Not tested on another model or benchmark, and not on tasks that were not used for tuning |
| Listing authority: the rule extraction also says where each record's rules come from (company policy, staff message, note of one record, outside message) and whether a record only proposes a change; code shows record notes in their own section of the brief (they replace no rule), makes a proposal nobody decided untrusted (it replaces no rule; a company policy record is exempt) and trusts an outside sender that a company policy names for the process (`sources/intake/found_rules.py`, `prompts.py`, `reply.py`) | `authority.listing_authority` | Experimental | AutomationBench, DeepSeek-V4.1-Flash, 2026-12, tuning tasks, one trial per run: part of the best arm; never measured alone. The proposal rule changed 2 tasks in one run, both from fail to pass |
| The brief says where records exist: per app, its tables with size and columns and a few record names (`sources/listing.py`, `world_map`) | `sources.data_map` (needs `sources.listing`) | Experimental | AutomationBench, DeepSeek-V4.1-Flash, 2026-11, 90 tasks, one trial: strict pass 75.6% against 77.8% without it (no gain shown, SE 5.2 points), 5.1 fewer tool calls per run (SE 1.1), no harm by the no-harm rule. Built by code, no instruction text added |
| Decision table: a `record_decisions` tool, one row per candidate record (act or skip, and why); a row is kept only when its record is copied from the data read so far (`sources/intake/decisions.py`) | `organizers.decision_table` (needs the online intake) | Experimental | AutomationBench, DeepSeek-V4.1-Flash, 2026-11, tuning tasks: on in every best profile since it was added; never measured alone; held-out gain not shown |
| Decision check: a model reads the decision rows and lists rows that act on a record the request does not cover, skip a reject or hold that the procedure gives a status or message, or act against a person's own recorded choice; code keeps a problem only when its evidence is copied (with `strict`: from the request, the policy, or a data line of that same record), and the kept problems are a hint in the tool result. One-message hold: code holds a second message to the same recipient once (`experimental/checks/decision_check.py`) | none: the host builds `DecisionCheckHooks` | Experimental | AutomationBench, DeepSeek-V4.1-Flash, 2026-11, tuning tasks, 3 trials, arms at the same hours: with the one-message hold on 90 tasks, strict pass 87.0% against 85.2% (gain not shown, no harm); `strict` on 178 tasks, 84.5% against 83.0% (p 0.35, no harm; kept notes 103 → 33). Held-out not run |
| Read-first note | `notes.read_first` | Experimental | In-sample: fewer guardrail breaks and a lower strict score |
| Listing wait: the request waits up to the given seconds for the listing and the extraction of its rule records, so the agent's first model call already has the rules found; at the limit the agent starts and the rest arrives at a later call (`sources/intake/discovery.py`) | `sources.listing_wait` (needs `sources.listing`) | Experimental | AutomationBench, DeepSeek-V4.1-Flash, 2026-12, tuning tasks, 178 tasks x 3 trials, arms at the same hours: on (120 s) in the live profile, which finds its rules in the data and gets no prepared rules file: strict pass 84.6% against 68.0% for the agent alone (+16.7, SE 1.8, p < 0.001; no harm by the no-harm rule) and 71.0% for the agent with the same instruction additions and no policy layer. The profile with prepared rules: 82.0% in one trial. Never measured alone. Fresh tasks, 90 tasks, one trial on earlier code: 35.6% against 33.3% for the agent alone: gain not shown; one trial gives no no-harm verdict |
| Records index: one short line per record at every model call, and the full text of only the records that match the request and the agent's latest tool calls, up to `full_chars` (0: the index only, and the agent reads records with its own tools) (`experimental/guidance/records_pick.py`) | none: the host builds `RecordsPickHooks` | Experimental | Same runs: index only in the live profile, median agent tokens per task 222k against 238k with every record shown (one trial) and 321k for the agent alone. In earlier runs, with the matching records in full and prepared rules, it cost 1.5 to 3.4 points of strict pass against showing every record |
| SOP loop | `organizers.loop` | Experimental | Gain only in-sample; neutral or harmful on tasks without an SOP |
| SOP tracker | `organizers.sop_tracker` | Experimental | τ² Telecom: +12 points, not significant (p 0.15); harm on the airline domain |
| Given rules: a task's rules from a JSON file in the rule format (`docs/rule-format.md`), shown as a plain list in the sources' own words with the rules not in force listed apart (modes `plain`, `every` at every model call, `clear3`, `ownnote`); modes `show`, `deny`, `remind`, `checklist`, `clear`, `clear2` exist and were not adopted (`experimental/guidance/given_rules/`) | none: the host builds `RulesFileHooks` | Experimental | AutomationBench, DeepSeek-V4.1-Flash, 2026-11, tuning tasks, 178 tasks x 3 trials: on in every best profile (strict pass 82.0 to 84.6% across rounds against 65 to 68% for the agent alone). The rules were prepared per task ahead of the run, so this measures how rules are shown and checked, not how they are found. Code enforcement (`deny`, `remind`): an offline replay got 9 of 270 events right, so it stays off |
| Data overview: every record of the task's apps, one line each, at every model call; an index of short fields above `max_chars` (`experimental/guidance/records_view.py`) | none: the host builds `RecordsViewHooks` | Experimental | Same runs: part of every best profile; showing only the records in the agent's context instead cost 1.5 to 3.4 points of strict pass (failed the no-harm rule once) |
| Final review: one model call before the first reply; a missing item is kept only with a copied request sentence of 4+ words; `narrow` also accepts skips decided by a record's own data (`experimental/finish/finish_review.py`) | none: the host builds `FinishReviewHooks` | Experimental | Same runs: fired in about 15% of runs, about +0.6 points; `keep_skips` dropped a needed update in one round and is off. An empty or failed answer gets one retry. `policy_quotes` (also keep an item quoted from the company policy): AutomationBench, DeepSeek-V4.1-Flash, 2026-12, tuning tasks: offline 0 new items in 225 reviews of passed tasks; part of the best arm, never measured alone |
| No-progress note: after the same tool fails or finds nothing N times in a row (read by code from fixed result shapes), one note in its result to stop guessing and create the item or report it missing; once per tool (`experimental/guidance/no_progress.py`) | none: the host builds `NoProgressHooks` | Experimental | AutomationBench, DeepSeek-V4.1-Flash, 2026-12, tuning tasks, one trial per run: fired in about 9 of 342 tasks per run; never measured alone |
| Navigator | `organizers.navigator` | Experimental | Offline replay only |
| SOP planner | none | Experimental | Nothing imports it; a dropped spike |

## SOP adherence (added 2026-11-02)

Measured on one benchmark with written SOPs, 3 public tasks, paired with the agent alone, in-sample (details are in the
private evaluation repo).

| Part | File | What it does | Status |
|---|---|---|---|
| Procedure intake | `compile/handlers/procedures.py`, `compile/handlers/procedure_rules.py` | SOP → procedures ("Step N:" text or numbered lists; table of contents skipped); per procedure: preconditions, exceptions, templates, escalations (verbatim quotes); rules outside procedures into a "General rules" entry | Built, tested |
| Procedure guide | `experimental/guidance/procedure_guide.py` | Stops the first write of a procedure once with its preconditions/exceptions; template check; evidence check of hard preconditions (authorization, approval, written, signed) on the data read, at most 2 stops; general-rules stop at the first write linked to no procedure | Built, tested. DeepSeek agent: 82 → 114 of 153 rubric items |
| SOP-aware loop | `experimental/organizers/sop_loop.py` | Outer controller: explore (writes stopped) → cases → per case typed questions (procedure, preconditions, exceptions, general rules, already handled) → decision in code → one scoped agent turn per case → finish turn | Spike. +40 of 306 items over 3 rounds on that benchmark; neutral or harmful on the benchmarks without an SOP |
| SOP planner | `experimental/organizers/sop_planner.py` | Per-case plan from a second model | Spike, dropped (+2/+4 items; case decisions on partial data added errors) |
| Requirements tracker | `finish/requirements.py`, `finish/requirements_tracker.py` | Checklist of required effects at the reply + follow-up | Neutral on the benchmarks without an SOP, harmful on the SOP benchmark when items were wrong |
| Request checklist | `experimental/finish/request_checklist.py` | Request deliverables checked at the reply; now the producer `request` of the obligation ledger (`obligations_from_request`) | Within noise |
