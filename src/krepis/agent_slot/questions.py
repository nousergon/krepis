"""Ask the live agent its pinned questions once per version, outside the swap gate."""
from __future__ import annotations

import fcntl
import hashlib
import json
from collections.abc import Generator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, BinaryIO, Literal, cast

from pydantic import AwareDatetime, Field, StringConstraints

from krepis.safe_arguments import ArgumentParser
from krepis.strict_config import json_document, yaml_document

from . import context, job, swap
from .settings import LiveSettings, Settings, StrictModel

if TYPE_CHECKING:
    from . import slot
    from .image import Runner
    from .publish_agens_health import BuildEnvelope

CADENCE_MINUTES = 60
ATTEMPTS = 3
KEEP = 10
Hash = Annotated[str, StringConstraints(pattern=f"^{swap.INPUTS.pattern}$")]
Text = Annotated[str, StringConstraints(pattern=r"\S")]


class Progress:
    """Names the step of a run that failed, in words of our own: the error's text may hold questions or answers."""
    Stage = Literal["release", "prompts", "history", "attempts", "attempts_invalid", "attempts_exhausted", "container",
                    "answers", "publish"]
    failed: Stage | Literal["unknown"] = "unknown"

    @contextmanager
    def step(self, stage: Stage) -> Generator[None]:
        try:
            yield
        except Exception:
            self.failed = stage
            raise


def check_id(agent: str) -> str:
    return f"agent-questions-{agent}"


def timer(agent: str) -> str:
    return f"{check_id(agent)}.timer"


def label(agent: str) -> str:
    return f"Agent {agent}: live questions"


class Version(StrictModel):
    image_digest: Annotated[str, StringConstraints(pattern=f"^{swap.DIGEST.pattern}$")]
    context_sha256: Hash
    policy_context_sha256: Hash | None
    questions_sha256: Hash
    model: Text


class Answer(StrictModel):
    id: Text
    question: Text
    reply: str | None
    seconds: Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
    steps: Annotated[int, Field(strict=True, ge=0)]
    error: str | None


class Record(StrictModel):
    version: Version
    ran_at: AwareDatetime
    questions: list[Answer] = Field(min_length=1)


class History(StrictModel):
    rows: list[Record] = Field(min_length=1, max_length=KEEP)


def history(s3: slot.ObjectStore, settings: Settings, key: str) -> list[Record]:
    from .backup_state import error_code

    try:
        response = s3.get_object(Bucket=settings.bucket, Key=key)
    except Exception as error:
        if error_code(error) == "NoSuchKey":
            return []
        raise
    with closing(cast(BinaryIO, response["Body"])) as body:
        return History.model_validate(json_document(body.read().decode())).rows


def version(root: Path, pointer: dict[str, object]) -> tuple[Version, bytes] | None:
    release = swap.release_dir(root, context.text(pointer, "current", "pointer"))
    role = release / "role"
    try:
        questions = (role / context.QUESTIONS).read_bytes()
    except FileNotFoundError:
        # The timer can be enabled before the first release with questions is promoted.
        return None
    config = context.config_document((release / "config.json").read_bytes())
    model = context.router_model(config)
    brief = hashlib.sha256((role / "CONTEXT.md").read_bytes()).hexdigest()
    policy = role / "pinned-policies.md"
    policies = hashlib.sha256(policy.read_bytes()).hexdigest() if policy.is_file() else None
    if brief != config.get("context_sha256") or policies != config.get("policy_context_sha256"):
        raise ValueError("role differs from pinned config")
    current = Version.model_validate({
        "image_digest": swap.digest_of(pointer, "current"), "context_sha256": brief,
        "policy_context_sha256": policies, "questions_sha256": hashlib.sha256(questions).hexdigest(),
        "model": model,
    })
    return current, questions


def entries(data: str, key: str) -> list[dict[str, object]]:
    """Read a document or one JSON object per line."""
    try:
        value = json_document(data)
    except ValueError:
        if data.lstrip().startswith("{") and "\n" in data.strip():
            value = [json_document(line) for line in data.splitlines() if line.strip()]
        elif key == "questions" and not data.lstrip().startswith(("{", "[")):
            value = yaml_document(data)
        else:
            raise
    if isinstance(value, dict):
        document = context.mapping(cast(object, value), key)
        value = document.get(key, [document])
    if not isinstance(value, list) or not value:
        raise ValueError("empty evaluation")
    return [context.mapping(row, key) for row in cast(list[object], value)]


def prompts(data: bytes) -> dict[str, str]:
    expected: dict[str, str] = {}
    for item in entries(data.decode(), "questions"):
        name = context.text(item, "id", "question")
        if name in expected:
            raise ValueError("duplicate question")
        expected[name] = context.text(item, "question", "question")
    return expected


def agens_log(line: str) -> bool:
    """Agens writes one structured log per line alongside the possibly multiline results."""
    row = job.agens_line(line)
    if row is None or "id" in row or "results" in row:
        return False
    return type(row.get("level")) is int or isinstance(row.get("event"), str)


def answers(expected: dict[str, str], stdout: str, model: str) -> list[Answer]:
    from .slot import ROUTER_UNAVAILABLE

    result: list[Answer] = []
    data = "\n".join(line for line in stdout.split("\n") if not agens_log(line))
    for row in entries(data, "results"):
        name = context.text(row, "id", "result")
        question = expected.pop(name)
        if row.get("question", question) != question or row.get("model", model) != model:
            raise ValueError("unexpected evaluation")
        error = row.get("error")
        if (error is None and "reply" not in row) or (error is not None and not isinstance(error, str)):
            raise ValueError("invalid evaluation outcome")
        if error is not None and error != "timeout" and error not in ROUTER_UNAVAILABLE:
            error = "eval_error"
        result.append(Answer.model_validate(dict(id=name, question=question, reply=row.get("reply"),
                                                 seconds=row["seconds"], steps=row["steps"], error=error)))
    if expected:
        raise ValueError("partial evaluation")
    return result


def container_command(settings: Settings, deployment: LiveSettings, current: Version, command: Runner) -> list[str]:
    """Pin exec to this container even if a swap reuses the name between inspect and exec."""
    from . import slot

    inspected = command([settings.podman, "container", "inspect", "--format",
                         "{{.ID}}\t{{.ImageDigest}}\t{{json .Config.Entrypoint}}",
                         deployment.container_name], timeout=60)
    if inspected.returncode:
        raise ValueError("inspect failed")
    container, digest, entrypoint = inspected.stdout.strip().split("\t")
    argv = json_document(entrypoint)
    if not swap.INPUTS.fullmatch(container) or digest != current.image_digest or not isinstance(argv, list) \
            or not argv or not all(isinstance(arg, str) for arg in cast(list[object], argv)):
        raise ValueError("unexpected container")
    return [settings.podman, "exec", container, *cast(list[str], argv), "eval",
            "--config", deployment.config_target, "--questions", f"{slot.ROLE_DIR}/{context.QUESTIONS}",
            "--results", "/dev/stdout", "--replies", "--models", current.model]


def evaluate(*, settings: Settings, deployment: LiveSettings, agent: str, command: Runner,
             s3: slot.ObjectStore, build: BuildEnvelope, now: datetime, progress: Progress) -> str:
    from . import live
    from .publish_agens_health import publish_envelope

    root, step = Path(deployment.root), progress.step
    # Probe for either a dispatch (shared) or a swap (exclusive). Never hold their lock during eval.
    with (root / swap.LEADS_LOCK).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "busy"
    with step("release"):
        pointer = swap.read_pointer(root)
        if pointer["pending"] or pointer.get("current") is None:
            return "busy"
        staged = version(root, pointer)
    if staged is None:
        return "busy"
    current, data = staged
    with step("prompts"):
        expected = prompts(data)
    identity = check_id(agent)
    key = settings.check_path(f"{identity}/rows.json")
    with step("history"):
        rows = history(s3, settings, key)
    unchanged = bool(rows and rows[0].version == current)
    with step("release"):
        if swap.read_pointer(root) != pointer:
            return "busy"
    if unchanged:
        saved = rows[0].questions
        with step("history"):
            if len(saved) != len(expected) or {a.id: a.question for a in saved} != expected:
                raise ValueError("incomplete history")
    else:
        attempts = root / "questions-attempts.json"
        token = hashlib.sha256(current.model_dump_json().encode()).hexdigest()
        with step("attempts"):
            try:
                ledger = attempts.read_bytes()
            except FileNotFoundError:
                ledger = b"{}"
        with step("attempts_invalid"):
            counts = context.mapping(json_document(ledger.decode()), "attempts")
            count = counts.get(token, 0)
            if type(count) is not int or count < 0:
                raise ValueError("invalid count of evaluation attempts")
        with step("attempts_exhausted"):
            if count >= ATTEMPTS:
                raise ValueError("evaluation attempts exhausted")
        if deployment.leads and live.BoxRuntime(root, Path(settings.repo), agent=agent, settings=settings,
                                                deployment=deployment, run=command).leads_running():
            return "busy"
        # Charge before starting Podman so a kill, even during inspect, cannot reset the limit.
        with step("attempts"):
            swap.atomic_json(attempts, {**counts, token: count + 1})
        result = None
        try:
            with step("container"):
                argv = container_command(settings, deployment, current, command)
            with step("release"):  # The container may be the next version's, and then no question is asked.
                unswapped = swap.read_pointer(root) == pointer
            if unswapped:
                with step("container"):
                    result = command(argv, timeout=job.EXEC_TIMEOUT_S)
                    if result.returncode:
                        raise ValueError("eval failed")
        except Exception:  # noqa: BLE001 - whatever a swap broke is no failure of the agent
            with step("release"):
                unswapped = swap.read_pointer(root) == pointer
            if unswapped:
                raise
            result = None
        # A swap writes its pointer before it stops the container. It took this version's turn, not one of its attempts.
        with step("release"):
            if swap.read_pointer(root) != pointer:
                result = None
        if result is None:
            with step("attempts"):
                swap.atomic_json(attempts, counts)
            return "busy"
        with step("answers"):
            record = Record(version=current, ran_at=now, questions=answers(expected, result.stdout, current.model))
        rows = [record, *rows[:KEEP - 1]]
        with step("publish"):
            s3.put_object(Bucket=settings.bucket, Key=key, Body=History(rows=rows).model_dump_json().encode(),
                          ContentType="application/json")
        _ = counts.pop(token, None)
        with step("attempts"):
            swap.atomic_json(attempts, counts)
    missing = [a.id for a in rows[0].questions if a.error or not (a.reply or "").strip()]
    with step("publish"):
        envelope = build(check_id=identity, label=label(agent), status="attention" if missing else "ok",
                         summary=f"{len(missing)} of {len(rows[0].questions)} unanswered", cadence_minutes=CADENCE_MINUTES,
                         findings=[{"key": "unanswered", "detail": name} for name in missing], now=now)
        publish_envelope(s3, settings, identity, envelope)
    return "unchanged" if unchanged else "evaluated"


def run(*, settings: Settings, deployment: LiveSettings, agent: str, command: Runner,
        s3: slot.ObjectStore, build: BuildEnvelope, now: datetime) -> tuple[int, dict[str, object]]:
    event, progress = {"event": "agent_questions", "agent": agent}, Progress()
    try:
        root = Path(deployment.root)
        if not root.exists():
            return 0, {**event, "outcome": "busy"}
        with (root / "questions.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0, {**event, "outcome": "busy"}
            outcome = evaluate(settings=settings, deployment=deployment, agent=agent, command=command,
                               s3=s3, build=build, now=now, progress=progress)
            return 0, {**event, "outcome": outcome}
    except Exception as error:  # noqa: BLE001 - never log questions, replies or command output
        return 1, {**event, "outcome": "error", "reason": "questions_failed", "failure_stage": progress.failed,
                   "error_type": type(error).__name__}


def main(argv: list[str] | None = None) -> int:
    from . import failure_page, slot
    from .publish_agens_health import load_builder

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    if args.agent not in agents:
        parser.refuse("a live agent is required")
    store, build = slot.s3_client(settings.region), load_builder()
    status, line = run(settings=settings, agent=args.agent, deployment=agents[args.agent], command=slot.run_command,
                       s3=store, build=build, now=datetime.now(timezone.utc))
    failure_page.publish_run_failure(status, line, settings=settings, agents=agents, agent=args.agent,
                                     unit="questions", s3=store, build=build)
    print(json.dumps(line, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
