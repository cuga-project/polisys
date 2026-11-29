# Rule format v3.1 (given rules)

The format of a task's policy rules when they are given to the agent as a JSON file instead of being extracted during
the run. `experimental/guidance/given_rules/rules_file.py` reads it and `experimental/guidance/given_rules/rules_v3_engine.py` resolves it. A
small core is always filled; an optional block is filled only when the source states it.

## Task file

`{"task", "task_date", "use_case", "rules": [...], "unstored": [{"text", "quotes", "source", "why", "lost_to"}],
"open_conflicts": [{"rules": [a, b], "why"}], "notes"}`

## Core (always)

| Field | Content |
|---|---|
| `id` | Stable ID (`S<n>` for a stored statement, a section path or rule number for a document) |
| `title`, `text` | Short label; the rule in plain words |
| `kind` | `prohibition` (must not), `duty` (an action must happen), `constraint` (how a write must look: value, format, limit, route, inclusion), `approval` (needs a person's yes first), `permission` (may), `definition` (defines a term other rules use), `fact` (a value or plain fact), `unknown` |
| `quotes` | `[{"text", "at"}]`: exact words copied from the source; `at` = field, cell or paragraph. Check each copy when the file is made; the runtime shows them as the source's own words |
| `source` | `{"where", "location"}`: app, document or `user_request`; record ID or section path (`""` when the same text sits on many records) |

## Optional blocks

| Block | Fields | Fill when |
|---|---|---|
| `provenance` | `date`, `until` (a date or an event), `issuer`, `authority` (company_policy, manager_instruction, record_note, user_request, external_party, system_data), `trust` (trusted, untrusted, unknown), `status` (in_force, draft, replaced, archived, unknown) | Sources differ in age, issuer or trust |
| `scope` | `entity`, `ids` (record IDs only), `names` (a name or row text the source uses instead of an ID; the runtime resolves it), `in` (`{"app", "collection", "worksheet"}`: where the rule's records live), `when` (all must hold), `any_of` (one must hold). Condition: `{"field", "op", "value", "unit"}`; op one of equals, not_equals, in, not_in, contains, not_contains, contains_word (whole word, case-insensitive), starts_with, ends_with, gt, ge, lt, le, between, not_between, empty, not_empty, model_judges (`value` states what a model must decide from the field; a rule with such a condition is checked `by: model`) | The rule covers some records or cases, not all |
| `requires` | `actions`, `values` (exact numbers, addresses, formats), `rows` (lookup table `{key, value}`), `trigger`, `detail`, `strength: "should"` for soft wording | The rule sets what must be done or what a write must contain |
| `check` | `by` (code or model), `at` (before_write, at_message, at_end, after_event), `on_fail` (deny, ask, remind, log; the runtime reads deny and remind), `test` (the exact check) | The runtime should enforce it |
| `effect` | the write the rule is about (below) | Code may act on the rule's writes |
| `links` | `[{"type", "target", "why"}]` (below) | The rule relates to another rule |

## Links

| Type | Meaning | Runtime use |
|---|---|---|
| `wins_over` | This rule wins over the target; the reason is in `why` | A `why` that starts with `higher authority` puts the target in "Do not follow". Any other reason (newer, more specific) keeps both rules in force, and the target loses only the winner's records. To drop an older rule, set its `provenance.status` to `replaced` |
| `needs` | Read the target together with this rule (definition, parent section, table, referenced rule) | Not read by the runtime yet |
| `next` | The target is the next step of a procedure (`why` holds the procedure name or the branch condition) | Not read by the runtime yet |

Two rules in force that disagree with no `wins_over` between them are a conflict. It is a task-level result
(`open_conflicts`), not a link.

## `effect`: the write a rule is about

```json
"effect": {
  "app": "<app of the write tool>",
  "action": "<send | reply | post | create | update | delete | archive | enroll | invite | assign | tag | schedule | pay | transfer | approve | merge | close | cancel | refund | add>",
  "target": {"record": "bound"} | {"to": "record.<Field name>"} | {"value": "<exact address, channel or ID>"},
  "sets": {"field": "<field the write sets>", "op": "<condition op>", "value": "<value>"},
  "per": "each" | "once"
}
```

- `target` names what the write acts on through its target parameters (row, record ID, recipient, channel), never through
  its text: `{"record": "bound"}` = one of the rule's records; `{"to": "record.<Field>"}` = the address in that field of
  one of the rule's records (an email to the row's "Contact Address"); `{"value": "..."}` = this exact address, channel or
  ID (`"desk-17@example.org"`, `"#group-ab"`). Omit `target` only when any write of that app and action is meant.
- `sets` (optional): the value the write sets, or must set, in a record field.
- `per` (duties only): `each` = one matching write per bound record; `once` = one matching write in total.

| kind | effect = | example |
|---|---|---|
| prohibition | the forbidden write; with `sets`, only a write that sets that value is forbidden | "Do not mark rows above the limit as Approved" → update, record bound, sets Status equals Approved |
| approval | the write that needs approval first | "Payments over a set amount need a manager's approval" → pay, record bound |
| duty | the write that must exist | "Email the summary to desk-17@example.org" → send, value desk-17@example.org, once |
| constraint | a write that matches app, action and target must set `sets` | "Tag each high-tier lead 'priority'" → update, record bound, sets Tags contains priority |

A rule about message content only, a definition, a fact or a permission has no `effect`; it stays a model check. A
missing effect is better than a wrong one: a wrong effect blocks correct work.

## Rules for filling the format

1. A block appears only if the source states it. Never fill from a guess; a wrong value is worse than an empty one.
2. The runtime reads what is present: no `check` → shown, not enforced; no `provenance` → trusted and in force. In the
   `clear` modes a rule whose status is `unknown` (not a prohibition) is shown in a separate list of proposed rules.
3. `on_fail: deny` only for a `prohibition` checked `before_write`. A missing duty cannot be denied: `at_end` + `remind`.
4. `check.by: code` only when every input of `test` is a field of a record or a literal in this rule.
5. Relevance to the task and the winning rule are computed at runtime, not stored.
6. A duty is checked `at_end`. A rule with a duty part and a write-content part is split (`S7` and `S7b`), one check each.
