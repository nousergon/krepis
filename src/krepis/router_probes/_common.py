"""What the router probes share: the account every run finishes through,
secret-free failure text, the validated registry and its wire names, the
Postgres row writer, and the host I/O a run reaches through (injected, so
tests never touch a network, a database or a bucket)."""
from __future__ import annotations

import fcntl
import json
import logging
import stat
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import NamedTuple, Protocol, TypeVar, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from krepis.generate_litellm_proxy_config import (
    capability_group_name,
    capability_subsets,
    generate,
)
from krepis.model_registry import Registry, entry_transport
from krepis.model_registry import load_registry as _load_registry
from krepis.safe_errors import failure, invalid_fields
from krepis.strict_config import json_document

from .settings import RouterProbeSettings

#: How often a probe runs, unless it says otherwise.
CADENCE_MINUTES = 1440
#: Findings and reasons named in one summary line; the check carries them all.
SUMMARY_ITEMS = 12


def log_step(logger: logging.Logger, step: str, *, run_id: str, outcome: str, **fields: object) -> None:
    """One structured line per key step: what ran, on what, the outcome, the run id."""
    logger.info(json.dumps({"step": step, "run_id": run_id, "outcome": outcome, **fields},
                           sort_keys=True, default=str))


class Unmeasured(RuntimeError):
    """Input a run could not examine. The text is ours (codes, table and column names), so it is publishable."""


def cause(exc: BaseException) -> str:
    """What a record may say about *exc*: our own refusal, or types, places and settings field names."""
    if isinstance(exc, Unmeasured):
        return str(exc)
    if isinstance(exc, ValidationError):
        return f"ValidationError ({invalid_fields(exc, RouterProbeSettings)})"
    return failure(exc)


def _checked(registry: Registry) -> Registry:
    """*registry*, refused when any row or group would go unexamined."""
    ids = cast("Mapping[object, object]", registry.models)
    if (not ids or len(ids) != len(cast("list[object]", registry.doc["models"]))
            or not all(isinstance(mid, str) and mid for mid in ids)):
        raise Unmeasured("registry has no models or rows without a unique id")
    groups = [cast("list[str]", m) if isinstance(m, list) else [] for m in cast("dict[str, object]", registry.groups).values()]
    if not groups or not all(m and set(m) <= set(registry.models) for m in groups):
        raise Unmeasured("registry model_groups must be present and list known model ids")
    return registry


def load_registry(settings: RouterProbeSettings) -> Registry:
    return _checked(_load_registry(settings.registry_path))


def native_registry(registry: Registry) -> Registry | None:
    """The registry's native section, held to the same rules; every row must declare the native transport."""
    if "native_registry" not in registry.doc:
        return None
    native = _checked(Registry(registry.path, registry.doc["native_registry"]))
    if any(entry_transport(row) != "native" for row in native.models.values()):
        raise Unmeasured("native_registry has a row without the native transport")
    return native


class Route(NamedTuple):
    """What a requested wire name addresses."""

    #: A group, or a model's own id.
    group: str
    #: A chaos probe target: its calls fail by design.
    chaos: bool


def wire_routes(registry: Registry) -> dict[str, Route]:
    """Every name the generated proxy config serves, and every API model by its own id."""
    config = generate(registry.path)
    served = {str(d["model_name"]) for d in cast("list[dict[str, object]]", config["model_list"])}
    served |= set(cast("dict[str, dict[str, str]]", config["router_settings"])["model_group_alias"])
    owner = {mid: mid for mid in registry.models}
    for group, members in registry.groups.items():
        for name in (group, *(f"{group}-{mid}" for mid in members),
                     *(capability_group_name(group, caps) for caps in capability_subsets())):
            _ = owner.setdefault(name, group)
    if not served <= set(owner):
        raise Unmeasured("the generated proxy config has a name outside every model and group")
    own = {mid for mid, row in registry.models.items() if entry_transport(row) == "api"}
    chaos = {mid for mid, row in registry.models.items() if row.get("chaos_probe") is True}
    chaos |= {group for group, members in registry.groups.items() if set(members) <= chaos}
    return {name: Route(owner[name], owner[name] in chaos) for name in own | served}


def checked_dir(path: Path, owners: Collection[int] | None = None) -> Path:
    """A directory the host provides for one writer. Refused when it is missing, a
    link, writable by anyone else, or (given *owners*) not owned by one of them."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        raise Unmeasured(f"state directory {path.name} is missing") from None
    if not stat.S_ISDIR(st.st_mode) or st.st_mode & 0o022 or (owners is not None and st.st_uid not in owners):
        raise Unmeasured(f"state directory {path.name} must be its writer's own and writable by no one else")
    return path


S = TypeVar("S", bound="State")


class State(BaseModel):
    """One small JSON document a step leaves for a later step or run."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    @classmethod
    def parse(cls: type[S], text: str) -> S:
        """The document, or ``ValueError``; pydantic alone would keep the last of two equal keys."""
        doc = cls.model_validate_json(text)
        _ = json_document(text)
        return doc


def read_state(path: Path, model: type[S]) -> S:
    """The document at *path*; a missing or malformed one is refused by file name."""
    try:
        return model.parse(path.read_text())
    except FileNotFoundError:
        raise Unmeasured(f"state file {path.name} is missing") from None
    except ValueError:
        raise Unmeasured(f"state file {path.name} is malformed") from None


@contextmanager
def exclusive(directory: Path) -> Generator[None]:
    """One holder at a time per state directory; the kernel frees the lock when its holder dies."""
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def run_stamp(when: datetime) -> str:
    return when.strftime("%Y%m%dT%H%M%SZ")


class _End(NamedTuple):
    outcome: str  # "ok" | "attention" | "error" | "unmeasured"
    detail: str = ""
    #: The lasting condition that a person is told about; "" for one that only the check shows.
    condition: str = ""
    #: Short fixed cause name carried on the check finding as condition.
    cause: str = ""


class Notice(NamedTuple):
    """What an alert says of a run's findings, beside what they are."""

    impact: str
    action: str
    auto_fix: str = "none"
    severity: str = "WARNING"
    #: Empty lists the findings themselves.
    issue: str = ""


DEFAULT_NOTICE = Notice(impact="calls that depend on these are refused or answered wrongly",
                        action="open the check and repair what it names")


class Account:
    """What a run owes and how each item ended: the only source of its check status and exit code.

    An owed item ends once, as measured and ok, as a finding, or as unmeasured
    with a reason. One that never ended is unmeasured, and so is a run that
    owed no measurement: its own writes (:meth:`deliver`) are kept apart and
    never count as one. The check is ``error`` when anything owed was not measured.

    The exit code says whether the job worked, not what it saw. 0: all ok. 3: delivered, with something to
    tell, be it a finding or one item that was not measured (not 1, so a unit with ``SuccessExitStatus=3``
    still fails on a crash). 2: it measured nothing at all, or one of its writes did not arrive.

    A unit that counts 3 as success tells nobody. The check does, to whoever reads the checks, and
    :meth:`finish` sends one alert for the items that are failing or that name a condition, on 2 as well.
    """

    def __init__(self, logger: logging.Logger, run_id: str, owed: Iterable[str] = (), *,
                 switched_off: Sequence[str] = ()) -> None:
        """*switched_off*: what the registry says is out of use on purpose. Named in the summary, never owed."""
        self.logger = logger
        self.run_id = run_id
        self.switched_off = switched_off
        self.published = False
        self._ends: dict[str, _End | None] = {}
        self._undelivered: dict[str, str] = {}
        for item in owed:
            self.owe(item)

    @classmethod
    def refused(cls, logger: logging.Logger, run_id: str, exc: BaseException) -> Account:
        """The account of a run whose input could not be read, so nothing else is known to be owed."""
        account = cls(logger, run_id, ["input"])
        account.unmeasured("input", cause(exc))
        return account

    def owe(self, item: str) -> None:
        if item in self._ends:
            raise ValueError(f"{item} is owed twice")
        self._ends[item] = None

    def _end(self, item: str, end: _End) -> None:
        if self._ends[item] is not None:
            raise ValueError(f"{item} ended twice")
        self._ends[item] = end

    def ok(self, item: str) -> None:
        self._end(item, _End("ok"))

    def find(self, item: str, detail: str, *, failing: bool = False, condition: str = "", cause: str = "") -> None:
        """End *item* as a finding. A failing one, or one with a *condition*, is alerted; *condition* is
        its name in the alert's key, for an item whose own name changes from run to run."""
        self._end(item, _End("error" if failing else "attention", detail, condition or (item if failing else ""), cause))

    def unmeasured(self, item: str, reason: str, *, condition: str = "", cause: str = "") -> None:
        """End *item* without a measurement. One with a *condition* is alerted like a finding."""
        self._end(item, _End("unmeasured", reason, condition, cause))

    def tally(self, item: str, *, read: int, graded: int, ungraded: Mapping[str, int], refused: int = 0) -> None:
        """Owe and end a batch of *read* things, each graded, ungraded with a reason, or
        *refused* before there was anything to grade. A batch with none graded is unmeasured."""
        self.owe(item)
        if not read:
            self.unmeasured(item, "none to grade")
        elif graded + refused + sum(ungraded.values()) != read:
            self.unmeasured(item, f"{read} read, {graded} graded, {refused} refused and "
                                  f"{sum(ungraded.values())} ungraded do not add up")
        elif ungraded:
            self.unmeasured(item, f"{read} read, ungraded: " + ", ".join(f"{n} {why}" for why, n in sorted(ungraded.items())))
        elif not graded:
            self.unmeasured(item, f"{read} read, all refused, none graded")
        else:
            self.ok(item)

    def deliver(self, item: str, write: Callable[[], object]) -> None:
        """Make one of the run's own writes; one that fails makes the run unmeasured."""
        try:
            _ = write()
        except Exception as exc:  # noqa: BLE001 - surfaced on the check, so an outage costs one record, not the run
            self._undelivered[f"delivery of {item}"] = cause(exc)

    @property
    def delivered(self) -> bool:
        """The check and every other write reached its store."""
        return self.published and not self._undelivered

    def _all_ends(self) -> dict[str, _End]:
        ends = {item: end or _End("unmeasured", "no outcome") for item, end in self._ends.items()}
        if not ends:
            ends = {"measurements": _End("unmeasured", "none was owed")}
        ends.update({item: _End("unmeasured", why) for item, why in self._undelivered.items()})
        return ends

    def _ended(self, *outcomes: str) -> dict[str, str]:
        return {item: end.detail for item, end in self._all_ends().items() if end.outcome in outcomes}

    def failing(self) -> set[str]:
        return set(self._ended("error"))

    def measured(self, item: str) -> bool:
        return item not in self._ended("unmeasured")

    @property
    def status(self) -> str:
        if self._ended("unmeasured", "error"):
            return "error"
        return "attention" if self._ended("attention") else "ok"

    @property
    def complete(self) -> bool:
        """Everything owed was measured, and every write arrived."""
        return not self._ended("unmeasured")

    @property
    def code(self) -> int:
        if self._undelivered or len(self._ended("unmeasured")) == len(self._all_ends()):
            return 2
        return 0 if self.status == "ok" else 3

    @property
    def coverage(self) -> dict[str, object]:
        return {"owed": len(self._ends), "ok": len(self._ended("ok")), "unmeasured": self._ended("unmeasured")}

    @property
    def summary(self) -> str:
        parts = [f"{len(self._ended('ok'))} of {len(self._ends)} ok"]
        for title, ends in (("NOT MEASURED", self._ended("unmeasured")), ("failing", self._ended("error")),
                            ("attention", self._ended("attention"))):
            named = [f"{item} ({detail})" for item, detail in ends.items()]
            more = [f"{len(named) - SUMMARY_ITEMS} more"] if len(named) > SUMMARY_ITEMS else []
            if named:
                parts.append(f"{title}: " + ", ".join(named[:SUMMARY_ITEMS] + more))
        if self.switched_off:
            parts.append("off on purpose: " + ", ".join(self.switched_off))
        return "; ".join(parts)

    def findings(self) -> list[dict[str, object]]:
        ends = self._all_ends()
        out: list[dict[str, object]] = []
        for outcome in ("unmeasured", "error", "attention"):
            for item, end in ends.items():
                if end.outcome == outcome:
                    finding: dict[str, object] = {"key": item, "detail": end.detail[:500]}
                    if end.cause:
                        finding["condition"] = end.cause
                    out.append(finding)
        return out

    def _alert(self, io: HostIO, notice: Notice, *, source: str, label: str, details_url: str | None) -> None:
        told = {item: end for item, end in self._ends.items()
                if end and end.condition and not (end.outcome == "unmeasured" and self.code == 2)}  # then the failed job tells it
        if not told:
            return
        named = [f"{item} ({' '.join(end.detail.split())[:200]})" for item, end in told.items()]
        more = [f"{len(named) - SUMMARY_ITEMS} more"] if len(named) > SUMMARY_ITEMS else []
        issue = notice.issue or f"{label}: {', '.join(named[:SUMMARY_ITEMS] + more)}"
        conditions = sorted({end.condition for end in told.values()})
        self.deliver("alert", lambda: io.alert(
            f"{issue}.", impact=notice.impact, auto_fix=notice.auto_fix, action=notice.action,
            severity=notice.severity, source=source, condition=f"{source}:{notice.severity}:{','.join(conditions)}",
            details_url=details_url))

    def finish(self, io: HostIO | None = None, *, check_id: str = "", source: str = "", label: str = "",
               deep_link: str | None = None, extra: Mapping[str, object] | None = None,
               cadence_minutes: int = CADENCE_MINUTES, notice: Notice = DEFAULT_NOTICE, record: Callable[[], None] | None = None) -> int:
        """Send the alert, if one is due, and publish the check (*io* is None for a step or a dry run that has
        neither), log the end, return the exit code. *source* is the alert's, if not *check_id*. *record* makes
        the writes that say whether the alert went out."""
        if io is not None:
            self._alert(io, notice, source=source or check_id, label=label, details_url=deep_link)
        if record is not None:
            record()
        if io is not None:
            def publish() -> None:
                io.publish_check(check_id=check_id, label=label, status=self.status, summary=self.summary,
                                 cadence_minutes=cadence_minutes, findings=self.findings(), deep_link=deep_link,
                                 extra={"run_id": self.run_id, "coverage": self.coverage, **(extra or {})})
                self.published = True
            self.deliver("check", publish)
        log_step(self.logger, "finish", run_id=self.run_id, outcome=self.status, exit_code=self.code,
                 check_published=self.published, summary=self.summary)
        return self.code


class Cursor(Protocol):
    @property
    def rowcount(self) -> int: ...

    def execute(self, sql: str, params: Sequence[object] | None = ...) -> object: ...


class Connection(Protocol):
    def cursor(self) -> Cursor: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...

    def close(self) -> None: ...


def write_rows(connect: Callable[[], Connection], *, ddl: Sequence[str], table: str, columns: Sequence[str],
               rows: Sequence[Sequence[object]]) -> None:
    """Apply the table's re-runnable DDL and write the run's rows in one
    transaction, as an upsert on ``(run_id, model)``: a run done again ends
    with one row per model, the ones its check reports. Raises when not every
    row was written."""
    conn = connect()
    try:
        cur = conn.cursor()
        for statement in ddl:
            _ = cur.execute(statement)
        one = "(" + ", ".join(["%s"] * len(columns)) + ")"
        _ = cur.execute(f"INSERT INTO {table} ({', '.join(columns)}) VALUES " + ", ".join([one] * len(rows))
                        + " ON CONFLICT (run_id, model) DO UPDATE SET "
                        + ", ".join(f"{c} = EXCLUDED.{c}" for c in columns if c not in ("run_id", "model")), [v for row in rows for v in row])
        written = cur.rowcount
        conn.commit()
    except Exception:
        with suppress(Exception):
            conn.rollback()
        raise
    finally:
        with suppress(Exception):
            conn.close()
    if written != len(rows):
        raise Unmeasured(f"{table}: {written} of {len(rows)} rows written")


class PublishCheck(Protocol):
    def __call__(self, *, check_id: str, label: str, status: str, summary: str, cadence_minutes: int,
                 findings: list[dict[str, object]], deep_link: str | None,
                 extra: Mapping[str, object]) -> None: ...


class Alert(Protocol):
    def __call__(self, message: str, *, impact: str, auto_fix: str, action: str, severity: str, source: str,
                 condition: str, details_url: str | None) -> None: ...


class _ObjectStore(Protocol):
    def put_object(self, **kwargs: object) -> None: ...


@dataclass(frozen=True)
class HostIO:
    """Everything a run reaches outside the process."""

    connect: Callable[[], Connection]
    put_object: Callable[[str, str, bytes, str | None], None]
    publish_check: PublishCheck
    alert: Alert
    get_secret: Callable[[str], str]


def live_io(settings: RouterProbeSettings, application_name: str) -> HostIO:
    from functools import partial

    import boto3  # pyright: ignore[reportMissingTypeStubs]

    from krepis import alert_tiers
    from krepis.agent_slot.metrics import connect_store
    from krepis.alerts import publish
    from krepis.secrets import get_secret

    s3 = cast(_ObjectStore, boto3.client("s3", region_name=settings.region))  # pyright: ignore[reportUnknownMemberType]

    def put_object(bucket: str, key: str, body: bytes, encoding: str | None) -> None:
        extra = {"ContentEncoding": encoding} if encoding else {}
        s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json", **extra)

    def publish_check(*, check_id: str, label: str, status: str, summary: str, cadence_minutes: int,
                      findings: list[dict[str, object]], deep_link: str | None,
                      extra: Mapping[str, object]) -> None:
        fcr = import_module("nousergon_lib.fleet_check_result")
        envelope = cast("dict[str, object]", fcr.build(
            check_id=check_id, label=label, status=status, summary=summary,
            cadence_minutes=cadence_minutes, findings=findings, deep_link=deep_link))
        envelope.update(extra)
        if fcr.emit(envelope) is None:
            raise Unmeasured("the check store did not confirm the write")

    def alert(message: str, *, impact: str, auto_fix: str, action: str, severity: str, source: str,
              condition: str, details_url: str | None) -> None:
        # The console page is the same for every probe; without one the alert links to the run's record.
        # A lasting condition is told once each UTC day, and again when its declared tier changes.
        # A source declared tracked-only asked for the record and no message. It has no key: the library
        # would call a repeat a duplicate though the record of the first was lost.
        tier = alert_tiers.resolve_tier(source, severity).tier
        record_only = tier == alert_tiers.TIER_TRACKED_ONLY
        # The library cuts a long message in the chat, but never these three lines.
        sent = publish(message, impact=impact, auto_fix=auto_fix, action=action,
                       severity=severity, source=source, identity_key=condition,
                       chat_cooldown="message" if record_only else "key",
                       dedup_key=None if record_only else f"{condition}:{tier}:{datetime.now(timezone.utc):%Y-%m-%d}",
                       dedup_window_min=CADENCE_MINUTES, details_url=settings.details_url or details_url)
        # With this key the library calls a repeat a duplicate only once the chat has the message, or
        # when it was held at tracked-only, which reports telegram.ok but sends none. A held chat claim proves
        # nothing: a run killed while sending leaves one behind for a few minutes. Taken down: a person
        # closed this kind while its incident is open.
        # Below the page tier the topic has no reader.
        chat = sent.tier != alert_tiers.TIER_TRACKED_ONLY and (sent.telegram.ok or sent.dedup_skipped)
        if not (chat or sent.taken_down or (record_only and sent.event_emitted)
                or (sent.digest is not None and sent.digest.ok)
                or (sent.sns.ok and sent.tier == alert_tiers.TIER_PAGE)):
            raise Unmeasured("the alert log did not take the alert" if record_only else
                             "no channel a person reads accepted the alert")

    def secret(name: str) -> str:
        return str(get_secret(name, required=True))

    connect = partial(connect_store, settings.metrics_dsn_parameter, region=settings.region,
                      application_name=application_name)
    return HostIO(connect=cast("Callable[[], Connection]", connect),
                  put_object=put_object, publish_check=publish_check, alert=alert, get_secret=secret)
