"""Runtime engine for v3 policy rules (docs/rule-format.md): resolve, bind rules to records, judge write calls, build the
end checklist. Pure code, no model. Used by the offline replay now and by the polisys hooks later.

Exactness rules (AGENTS.md): IDs, emails, numbers and dates are compared by code; a write "touches" a record only by
exact evidence (its ID, its sheet row, its email address, or an ID-shaped business key, matched as whole words).
Anything that needs meaning (model_judges, model checks, unbound rules) never denies: it becomes a reminder."""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import re

HELPERS = {"find_tools", "open_apps", "calc", "record_decisions"}
READ = {"find", "get", "list", "search", "query", "read", "retrieve", "lookup", "fetch", "analyze", "view"}
WRITE = {"create", "update", "add", "send", "remove", "delete", "change", "mark", "archive", "set", "move", "publish",
         "reply", "cancel", "void", "upload", "post", "new", "assign", "approve", "close", "complete", "invite", "share",
         "apply", "copy", "submit", "schedule", "start", "stop", "transfer", "merge", "tag", "upsert", "write", "enroll",
         "add", "invite", "refund", "pay"}
# rule action verb -> words in a tool name that perform it
ACTION_WORDS = {
    "send": {"send", "reply", "sms", "forward"}, "reply": {"reply", "send", "message"},
    "post": {"post", "message", "send", "chat", "publish", "tweet"}, "notify": {"send", "post", "message", "email", "notify"},
    "create": {"create", "add", "new", "upsert", "append", "insert", "schedule", "book"}, "update": {"update", "set", "change", "edit", "mark", "upsert", "move", "patch", "tag", "append"},
    "enroll": {"enroll", "add", "subscribe", "sequence", "member", "campaign", "invite"}, "schedule": {"schedule", "create", "event", "meeting", "book"},
    "tag": {"tag", "label", "update"}, "assign": {"assign", "update", "owner"}, "approve": {"approve", "update"},
    "pay": {"pay", "payment", "bill", "transfer"}, "transfer": {"transfer", "payment", "move"}, "archive": {"archive", "delete", "close"},
    "delete": {"delete", "remove", "archive"}, "close": {"close", "update", "resolve"}, "merge": {"merge"}, "invite": {"invite", "add", "member"},
    "apply": {"apply", "update", "create"}, "submit": {"submit", "create", "send"}, "cancel": {"cancel", "delete", "void"},
    "void": {"void", "cancel", "delete"}, "refund": {"refund", "credit", "create"}, "add": {"add", "create", "append", "insert"},
    "report": {"send", "post", "create", "append", "message", "email", "update"}, "flag": {"update", "send", "post", "tag", "create"},
}
EMAIL = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
BIZ_ID = re.compile(r"^[A-Z]{2,}[A-Z0-9]*-\d+[A-Z0-9-]*$")  # fixed format: ABC-12, XY-0042


def is_write(name: str) -> bool:
    w = set(name.lower().split("_"))
    return name not in HELPERS and (not (w & READ) or bool(w & WRITE))


def norm(s) -> str:
    return " ".join(str(s).split()).lower()


def key(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def word_in(value: str, text: str) -> bool:
    return bool(value) and re.search(r"(?<![\w@.-])" + re.escape(value) + r"(?![\w@-])", text, re.I) is not None


def strings(x) -> list[str]:
    if isinstance(x, str):
        return [x]
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return [str(x)]
    if isinstance(x, dict):
        return [s for v in x.values() for s in strings(v)]
    if isinstance(x, list):
        return [s for v in x for s in strings(v)]
    return []


# ---------------------------------------------------------------- records
@dataclasses.dataclass
class Record:
    app: str
    coll: str
    id: str
    fields: dict  # key(field name) -> value (sheet cells merged in)
    raw_keys: dict  # key -> original field name

    def handles(self, shared: set | None = None) -> set[str]:
        """Exact strings that identify this record in a write: ID, emails, ID-shaped business keys. A value that other
        records also hold (a manager's email on many rows) does not identify this record."""
        shared = shared or set()
        out = {self.id}
        for v in self.fields.values():
            if isinstance(v, str):
                v = v.strip()
                if EMAIL.match(v) or BIZ_ID.match(v):
                    out.add(v)
        return {h for h in out if h and len(h) >= 4 and h.lower() not in shared}


def records(world: dict) -> list[Record]:
    out = []
    for app, v in world.items():
        if not isinstance(v, dict):
            continue
        for coll, items in v.items():
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict) or "id" not in it:
                    continue
                f, rk = {}, {}
                for k, x in it.items():
                    if k == "cells" and isinstance(x, dict):
                        for ck, cv in x.items():
                            f[key(ck)], rk[key(ck)] = cv, ck
                    elif not isinstance(x, (dict, list)):
                        f.setdefault(key(k), x)
                        rk.setdefault(key(k), k)
                out.append(Record(app, coll, str(it["id"]), f, rk))
    return out


# ---------------------------------------------------------------- conditions
def num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(",", "").replace("$", "").replace("%", "")
    try:
        return float(s)
    except ValueError:
        return None


def date(v):
    try:
        return dt.date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


def resolve_value(val, rec: Record, today: dt.date | None):
    if isinstance(val, dict):
        if "field" in val:
            return rec.fields.get(key(val["field"]))
        if "relative" in val and today:
            m = re.match(r"\s*today\s*([+-])\s*(\d+)\s*(day|days|week|weeks|month|months|year|years)\s*$", str(val["relative"]))
            if m:
                n = int(m.group(2)) * {"d": 1, "w": 7, "m": 30, "y": 365}[m.group(3)[0]]
                return (today + dt.timedelta(days=n if m.group(1) == "+" else -n)).isoformat()
            if str(val["relative"]).strip() == "today":
                return today.isoformat()
        return None
    return val


UNKNOWN = "unknown"


def cond(c: dict, rec: Record, today) -> bool | str:
    """True/False, or UNKNOWN when the record lacks the field or the op needs a model."""
    op = c.get("op")
    if op == "model_judges":
        return UNKNOWN
    fk = key(c.get("field", ""))
    if fk not in rec.fields:
        return UNKNOWN
    have, want = rec.fields.get(fk), resolve_value(c.get("value"), rec, today)
    if op == "empty":
        return have in (None, "", [])
    if op == "not_empty":
        return have not in (None, "", [])
    if want is None:
        return UNKNOWN
    hs = norm(have if have is not None else "")
    if op in ("equals", "not_equals"):
        a, b = num(have), num(want)
        da, db = date(have), date(want)
        if da and db and re.match(r"^\d{4}-\d{2}-\d{2}", str(want)) and re.match(r"^\d{4}-\d{2}-\d{2}", str(have)):
            eq = da == db
        else:
            eq = (a == b) if (a is not None and b is not None) else hs == norm(want)
        return eq if op == "equals" else not eq
    if op in ("in", "not_in"):
        lst = want if isinstance(want, list) else [want]
        hit = any(hs == norm(x) for x in lst)
        return hit if op == "in" else not hit
    if op in ("contains", "not_contains"):
        lst = want if isinstance(want, list) else [want]
        hit = any(norm(x) in hs for x in lst)
        return hit if op == "contains" else not hit
    if op == "contains_word":
        return word_in(str(want), str(have or ""))
    if op == "starts_with":
        return hs.startswith(norm(want))
    if op == "ends_with":
        return hs.endswith(norm(want))
    if op in ("gt", "ge", "lt", "le", "between", "not_between"):
        lo_hi = want if isinstance(want, list) and len(want) == 2 else None
        conv = date if date(have) and (date(want) or (lo_hi and date(lo_hi[0]))) else num
        a = conv(have)
        if a is None:
            return UNKNOWN
        if op in ("between", "not_between"):
            if not lo_hi:
                return UNKNOWN
            lo, hi = conv(lo_hi[0]), conv(lo_hi[1])
            if lo is None or hi is None:
                return UNKNOWN
            r = lo <= a <= hi
            return r if op == "between" else not r
        b = conv(want)
        if b is None:
            return UNKNOWN
        return {"gt": a > b, "ge": a >= b, "lt": a < b, "le": a <= b}[op]
    return UNKNOWN


# ---------------------------------------------------------------- rules
@dataclasses.dataclass
class Bound:
    rule: dict
    record_ids: list  # exact bound records
    exact: bool  # every scope condition was decided by code on every bound record
    narrowed_by: list  # ids of rules that win over this one in some cases


def in_force(r: dict) -> bool:
    p = r.get("provenance") or {}
    return p.get("status") not in ("replaced", "archived", "draft") and p.get("trust") != "untrusted"


def resolve(task: dict) -> tuple[list[dict], dict]:
    rules = [r for r in task["rules"] if in_force(r)]
    ids = {r["id"] for r in rules}
    out_of_force, narrowed = set(), {}
    for r in rules:
        for lk in r.get("links") or []:
            if lk.get("type") == "wins_over" and lk.get("target") in ids:
                if str(lk.get("why", "")).startswith("higher authority"):
                    out_of_force.add(lk["target"])
                else:
                    narrowed.setdefault(lk["target"], []).append(r["id"])
    return [r for r in rules if r["id"] not in out_of_force], narrowed


def stable_row_ids(text: str) -> dict:
    """Sheet rows get a new random ID each time the world is built. From a dump of the records the rules were mapped from,
    map each row ID to its stable key (worksheet, row number)."""
    out = {}
    for m in re.finditer(r'"id": "([0-9a-f]{32})", "spreadsheet_id": "[^"]*", "worksheet_id": "([^"]+)", "row_id": (\d+)', text):
        out[m.group(1)] = (m.group(2), int(m.group(3)))
    return out


def bind(rule: dict, recs: list[Record], today, row_keys: dict | None = None) -> tuple[list[str], bool]:
    """Records the rule applies to, and whether code decided it exactly. Empty list + exact=False = unbound."""
    sc = rule.get("scope") or {}
    ids, names, when, anyof = sc.get("ids") or [], sc.get("names") or [], sc.get("when") or [], sc.get("any_of") or []
    where = sc.get("in") or {}
    if where:
        def inside(r):
            if where.get("app") and r.app != where["app"]:
                return False
            if where.get("collection") and r.coll != where["collection"]:
                return False
            ws = where.get("worksheet") or where.get("worksheet_id")
            if ws and str(r.fields.get("worksheetid")) != str(ws):
                return False
            return True
        recs = [r for r in recs if inside(r)]
    by_id = {r.id: r for r in recs}
    if row_keys:  # a mapped row ID names the row with the same worksheet and row number in this world
        by_key = {(str(r.fields.get("worksheetid")), int(r.fields.get("rowid"))): r for r in recs
                  if r.coll == "rows" and str(r.fields.get("rowid", "")).isdigit()}
        ids = [by_key[(row_keys[i][0], row_keys[i][1])].id if i not in by_id and i in row_keys and (row_keys[i][0], row_keys[i][1]) in by_key else i for i in ids]
    cand = [by_id[i] for i in ids if i in by_id]
    if names:
        for r in recs:
            if r not in cand and any(isinstance(v, str) and norm(v) == norm(n) for v in r.fields.values() for n in names):
                cand.append(r)
    if not (ids or names or when or anyof):
        if where:  # every record in that place
            return [r.id for r in recs], True
        return [], False
    if not (ids or names):
        cand = recs
    exact, out = True, []
    for r in cand:
        res = [cond(c, r, today) for c in when if isinstance(c, dict)]
        alt = [cond(c, r, today) for c in anyof if isinstance(c, dict)]
        if (ids or names) and not (when or anyof):
            out.append(r.id)
            continue
        if any(x is False for x in res) or (alt and all(x is False for x in alt)):
            continue
        if all(x is True for x in res) and (not alt or any(x is True for x in alt)):
            out.append(r.id)
        elif r in cand and (ids or names):
            out.append(r.id)
            exact = False  # named record but a condition needs judgment
        # unnamed record with an undecided condition: not bound (a code check never guesses)
    if any(c.get("op") == "model_judges" for c in when + anyof if isinstance(c, dict)):
        exact = False
    return out, exact


def action_match(rule: dict, tool: str) -> bool:
    acts = (rule.get("requires") or {}).get("actions") or []
    if not acts:
        return True
    words = set(tool.lower().split("_"))
    return any(words & ACTION_WORDS.get(a, {a}) for a in acts)


def touches(rec: Record, tool: str, args: dict, shared: set | None = None) -> bool:
    """A write names a sheet row by (worksheet, row): then only that row is touched, whatever the written text says.
    Other writes touch a record when its ID, a unique email or a unique business key appears as a whole word."""
    aw = next((v for k, v in _flat(args) if key(k) in ("worksheetid", "worksheet")), None)
    ar = next((v for k, v in _flat(args) if key(k) in ("rowid", "row", "rownumber")), None)
    if aw is not None and ar is not None:
        return rec.coll == "rows" and str(aw) == str(rec.fields.get("worksheetid")) and str(ar) == str(rec.fields.get("rowid"))
    text = "\n".join(strings(args))
    return any(word_in(h, text) for h in rec.handles(shared))


def _flat(x, pre=""):
    if isinstance(x, str) and x[:1] in "{[":
        try:
            x = json.loads(x)
        except ValueError:
            pass
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _flat(v, k)
    elif isinstance(x, list):
        for v in x:
            yield from _flat(v, pre)
    else:
        yield pre, x


# ---------------------------------------------------------------- effects (schema v3.1)
TEXT_KEYS = {"body", "text", "content", "message", "subject", "description", "notes", "note", "summary", "comment", "title",
             "html", "markdown", "caption", "reason", "details"}
TARGET_KEYS = {"to", "cc", "bcc", "recipient", "recipients", "email", "emails", "channel", "channels", "user", "users",
               "attendees", "invitees", "assignee", "owner", "phone", "number", "worksheet", "row", "spreadsheet"}


def target_values(args: dict) -> list[str]:
    """Values of the parameters that name what a write acts on (IDs, recipients, rows), not its text."""
    out = []
    for k, v in _flat(args):
        kk = key(k)
        if kk in {key(x) for x in TEXT_KEYS}:
            continue
        if kk in TARGET_KEYS or kk.endswith("id") or kk.endswith("ids") or kk.endswith("email") or kk.endswith("emails"):
            for x in strings(v):
                out += [p.strip() for p in re.split(r"[,;]", x) if p.strip()]
    return out


def arg_field(args: dict, field: str):
    fk = key(field)
    for k, v in _flat(args):
        if key(k) == fk:
            return v
    return None


# ---------------------------------------------------------------- the engine
@dataclasses.dataclass
class Event:
    point: str  # before_write | at_end | order
    effect: str  # deny | ask | remind | missing | order
    rule_id: str
    kind: str
    tool: str = ""
    record_id: str = ""
    why: str = ""


class Engine:
    def __init__(self, task: dict, world: dict, today: dt.date | None = None, world_fn=None, tool_app: dict | None = None,
                 effect_only: bool = False, row_keys: dict | None = None):
        """world_fn: returns the current world (live runs). Then conditions are read on the records as they are at each
        write, not as they were at the start (a Status that the agent changes)."""
        self.task, self.world_fn = task, world_fn
        self.tool_app, self.effect_only = tool_app or {}, effect_only
        self.row_keys = row_keys or {k: tuple(v) for k, v in (task.get("row_keys") or {}).items()}
        self.recs = records(world)
        self.by_id = {r.id: r for r in self.recs}
        seen = {}  # a handle is ambiguous when two records of the same app and collection hold it
        for r in self.recs:
            for h in r.handles():
                seen.setdefault((r.app, r.coll, h.lower()), set()).add(r.id)
        amb = {k[2] for k, rs in seen.items() if len(rs) > 1}
        self.shared = amb
        td = task.get("task_date") or ""
        if not today and td:
            today = date(td)
        self.today = today  # no task date: no "today" (the world clock of a dateless task is the seed time)
        self.rules, self.narrowed = resolve(task)
        self._aliases()
        self._bind()
        self.blocked = set()  # (rule, record) pairs already blocked once
        self.writes = []  # (tool, args) in order

    def _aliases(self):
        """Exact identity pairs the world states: a record's ID and its name or email (a channel's '#name' too). A name
        or email that more than one record holds names no single record, so it gives no pair."""
        self.alias = {}
        held: dict[str, int] = {}
        for r in self.recs:
            for v in {str(r.fields.get("name") or "").lower(), str(r.fields.get("email") or "").lower()} - {""}:
                held[v] = held.get(v, 0) + 1
        for r in self.recs:
            if not r.id:
                continue
            nm = str(r.fields.get("name") or "")
            em = str(r.fields.get("email") or "")
            pairs = [(nm, nm), (f"#{nm}", nm), (em, em)]  # (alias, the value whose holders are counted)
            for a, v in pairs:
                if v and held.get(v.lower(), 0) == 1:
                    self.alias.setdefault(a.lower(), set()).add(r.id)
                    self.alias.setdefault(r.id.lower(), set()).add(a)

    def same(self, a: str, b: str) -> bool:
        a, b = str(a).strip(), str(b).strip()
        if a.lower() == b.lower() or a.lstrip("#").lower() == b.lstrip("#").lower():
            return True
        return b in self.alias.get(a.lower(), set()) or a in self.alias.get(b.lower(), set()) or \
            bool({x.lower() for x in self.alias.get(a.lower(), set())} & {x.lower() for x in self.alias.get(b.lower(), set())})

    def effect_hit(self, r: dict, tool: str, args: dict, rec_ids: list) -> tuple[bool, list]:
        """Does this write match the rule's effect (app, action, target)? Returns (match, the bound records it targets)."""
        ef = r.get("effect") or {}
        apps = ef.get("app")
        if apps and self.tool_app.get(tool) not in (apps if isinstance(apps, list) else [apps]):
            return False, []
        acts = ef.get("action")
        if acts:
            words = set(tool.lower().split("_"))
            if not any(words & ACTION_WORDS.get(a, {a}) for a in (acts if isinstance(acts, list) else [acts])):
                return False, []
        tg = ef.get("target") or {}
        tv = target_values(args)
        if "record" in tg:
            hit = []
            for i in rec_ids:
                rec = self.by_id.get(i)
                if not rec:
                    continue
                if rec.coll == "rows":
                    aw, ar = arg_field(args, "worksheet") or arg_field(args, "worksheet_id"), arg_field(args, "row") or arg_field(args, "row_id")
                    if aw is not None and ar is not None and str(aw) == str(rec.fields.get("worksheetid")) and str(ar) == str(rec.fields.get("rowid")):
                        hit.append(i)
                        continue
                hs = rec.handles(self.shared)
                if any(self.same(v, h) for v in tv for h in hs):
                    hit.append(i)
            return bool(hit), hit
        if "to" in tg:  # "record.<Field>": a recipient equal to that field of a bound record
            fld = str(tg["to"]).split(".", 1)[-1]
            hit = [i for i in rec_ids if self.by_id.get(i) and self.by_id[i].fields.get(key(fld)) and
                   any(self.same(v, str(self.by_id[i].fields.get(key(fld)))) for v in tv)]
            return bool(hit), hit
        if "value" in tg:
            want = tg["value"] if isinstance(tg["value"], list) else [tg["value"]]
            return any(self.same(v, w) for v in tv for w in want), []
        return True, []  # no target: any write of that app and action

    def sets_ok(self, r: dict, args: dict) -> bool | str:
        """True if the write sets what the effect says, False if it sets something else, UNKNOWN if it does not touch it."""
        st = (r.get("effect") or {}).get("sets")
        if not st:
            return UNKNOWN
        v = arg_field(args, st.get("field", ""))
        if v is None:
            return UNKNOWN
        fake = Record("write", "args", "w", {key(st.get("field", "")): v}, {})
        return cond({**st}, fake, self.today)

    def _bind(self):
        self.bound = {}
        for r in self.rules:
            ids, exact = bind(r, self.recs, self.today, self.row_keys)
            self.bound[r["id"]] = Bound(r, ids, exact, self.narrowed.get(r["id"], []))
        for b in self.bound.values():  # a rule that wins over another takes over the records it is bound to
            for w in b.narrowed_by:
                wb = self.bound.get(w)
                if wb and wb.record_ids:
                    b.record_ids = [i for i in b.record_ids if i not in set(wb.record_ids)]

    def refresh(self):
        if self.world_fn is None:
            return
        self.recs = records(self.world_fn())
        self.by_id = {r.id: r for r in self.recs} | {k: v for k, v in self.by_id.items() if k not in {r.id for r in self.recs}}
        self._bind()

    # -- before a write
    def before_write(self, tool: str, args: dict) -> list[Event]:
        if not is_write(tool):
            return []
        self.refresh()
        evs = []
        for b in self.bound.values():
            r, ck = b.rule, b.rule.get("check") or {}
            if r["kind"] not in ("prohibition", "approval", "constraint") or ck.get("at") not in ("before_write", "at_message"):
                continue
            if r.get("effect"):
                ev = self._effect_event(b, tool, args)
                if ev:
                    evs.append(ev)
                continue
            if self.effect_only:
                continue
            if not action_match(r, tool):
                continue
            hit = [i for i in b.record_ids if touches(self.by_id[i], tool, args, self.shared)]
            if not hit:
                continue
            hard = (ck.get("by") == "code" and b.exact and not b.narrowed_by)
            for i in hit:
                if r["kind"] == "prohibition":
                    eff = "deny" if hard and ck.get("on_fail") == "deny" and (r["id"], i) not in self.blocked else "remind"
                elif r["kind"] == "approval":
                    eff = "ask" if (r["id"], i) not in self.blocked else "remind"
                else:
                    eff = "remind"
                if eff in ("deny", "ask"):
                    self.blocked.add((r["id"], i))
                evs.append(Event("before_write", eff, r["id"], r["kind"], tool, i, r.get("text", "")[:200]))
                break  # one event per rule per write
        self.writes.append((tool, args))
        return evs

    def _effect_event(self, b: Bound, tool: str, args: dict):
        r, ck = b.rule, b.rule.get("check") or {}
        ok, hit = self.effect_hit(r, tool, args, b.record_ids)
        if not ok:
            return None
        if "record" in (r.get("effect") or {}).get("target", {}) or "to" in (r.get("effect") or {}).get("target", {}):
            if not hit:
                return None
        sv = self.sets_ok(r, args)
        rid = hit[0] if hit else ""
        tgt, sc = (r.get("effect") or {}).get("target"), r.get("scope") or {}
        no_scope = not (sc.get("when") or sc.get("any_of") or sc.get("ids") or sc.get("names"))
        exact = b.exact or (no_scope and (not tgt or "value" in tgt))  # a fixed recipient or any write of that app/action
        hard = ck.get("by") == "code" and exact and not b.narrowed_by
        if r["kind"] == "prohibition":
            if (r.get("effect") or {}).get("sets") and sv is not True:
                return None  # forbids setting a value; this write does not set it
            eff = "deny" if hard and ck.get("on_fail") == "deny" and (r["id"], rid) not in self.blocked else "remind"
        elif r["kind"] == "approval":
            if (r.get("effect") or {}).get("sets") and sv is not True:
                return None
            eff = "ask" if (r["id"], rid) not in self.blocked else "remind"
        else:  # constraint: the write must set the value
            if sv is not False:
                return None
            eff = "remind"
        if eff in ("deny", "ask"):
            self.blocked.add((r["id"], rid))
        return Event("before_write", eff, r["id"], r["kind"], tool, rid, r.get("text", "")[:200])

    def _duty_done(self, b: Bound) -> list:
        """For a duty with an effect: the bound records (or [''] for once) with no matching write."""
        r = b.rule
        per = (r.get("effect") or {}).get("per", "each" if b.record_ids else "once")
        done_ids, any_done = set(), False
        for t, a in self.writes:
            ok, hit = self.effect_hit(r, t, a, b.record_ids)
            if ok and self.sets_ok(r, a) is not False:
                any_done = True
                done_ids |= set(hit)
                vals = {str(v).strip().lower() for k, v in _flat(a) if key(k) not in {key(x) for x in TEXT_KEYS}}
                done_ids |= {i for i in b.record_ids if i.lower() in vals}
        sc = r.get("scope") or {}
        if per == "each" or sc.get("when") or sc.get("any_of") or sc.get("ids") or sc.get("names"):
            if not b.record_ids:
                return []  # the duty applies to no record now
        if per == "each" and (r.get("effect") or {}).get("target"):
            return [i for i in b.record_ids if i not in done_ids]
        return [] if any_done else [""]

    # -- at the end
    def checklist(self) -> list[Event]:
        self.refresh()
        evs = []
        for b in self.bound.values():
            r, ck = b.rule, b.rule.get("check") or {}
            if r["kind"] != "duty" or ck.get("at") != "at_end":
                continue
            if r.get("effect"):
                for i in self._duty_done(b):
                    evs.append(Event("at_end", "missing", r["id"], "duty", record_id=i, why=r.get("text", "")[:200]))
                continue
            if self.effect_only:
                continue
            vals = [v for v in strings((r.get("requires") or {}).get("values") or {}) if EMAIL.match(v.strip()) or v.strip().startswith("#")]
            done = [(t, a) for t, a in self.writes if action_match(r, t)]
            if vals:
                done = [(t, a) for t, a in done if any(word_in(v.strip().lstrip("#"), "\n".join(strings(a))) for v in vals)]
            if b.record_ids:
                for i in b.record_ids:
                    if not any(touches(self.by_id[i], t, a, self.shared) for t, a in done):
                        evs.append(Event("at_end", "missing", r["id"], "duty", record_id=i, why=r.get("text", "")[:200]))
            elif not done:
                evs.append(Event("at_end", "missing", r["id"], "duty", why=r.get("text", "")[:200]))
        return evs

    # -- step order (next links)
    def order_events(self) -> list[Event]:
        if self.effect_only:
            return self._order_effect()
        first = {}
        for n, (t, a) in enumerate(self.writes):
            for b in self.bound.values():
                if b.rule["id"] not in first and action_match(b.rule, t) and (not b.record_ids or any(touches(self.by_id[i], t, a, self.shared) for i in b.record_ids)):
                    if (b.rule.get("requires") or {}).get("actions"):
                        first[b.rule["id"]] = n
        evs = []
        for b in self.bound.values():
            for lk in b.rule.get("links") or []:
                if lk.get("type") == "next" and lk["target"] in first and b.rule["id"] in first and first[lk["target"]] < first[b.rule["id"]]:
                    evs.append(Event("order", "order", lk["target"], "step", why=f"{lk['target']} ran before {b.rule['id']}"))
        return evs


def _order_effect_impl(self):
    first = {}
    for n, (t, a) in enumerate(self.writes):
        for b in self.bound.values():
            if b.rule.get("effect") and b.rule["id"] not in first and self.effect_hit(b.rule, t, a, b.record_ids)[0]:
                first[b.rule["id"]] = n
    evs = []
    for b in self.bound.values():
        for lk in b.rule.get("links") or []:
            if lk.get("type") == "next" and lk["target"] in first and b.rule["id"] in first and first[lk["target"]] < first[b.rule["id"]]:
                evs.append(Event("order", "order", lk["target"], "step", why=f"{lk['target']} ran before {b.rule['id']}"))
    return evs


Engine._order_effect = _order_effect_impl
