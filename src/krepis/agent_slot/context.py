"""Stage an agent's bench and live inputs from a candidate commit and hash them."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import NamedTuple, cast

import yaml
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass as validated_dataclass

from krepis.strict_config import json_document, yaml_document

from .agent_folder import is_rows

AGENT = re.compile(r"[a-z][a-z0-9-]{0,30}")
COMMIT = re.compile(r"[a-f0-9]{40}")
MAX_SOURCE = 4 * 1024 * 1024
#: A scheduled job's name: also its systemd instance name and its agens job name.
JOB = AGENT
#: systemd `OnCalendar=` text: letters, digits and the calendar syntax's punctuation, so it cannot
#: end the unit line or add a directive (systemd.time(7)).
CALENDAR = re.compile(r"[A-Za-z0-9 *:,./~+_-]{1,80}")


@validated_dataclass(frozen=True, config=ConfigDict(extra="forbid", hide_input_in_errors=True))
class Layout:
    #: The folder holding `<agent>/agent.yaml` in the product's own checkout; "." for its top level.
    agents_dir: str
    #: What every agent.yaml shares (`with_defaults`), such as its test questions; an agent's own file adds the rest.
    manifest_defaults: dict[str, object] = Field(default_factory=dict)

    def manifest(self, agent: str) -> str:
        return "/".join(part for part in (self.agents_dir, agent, "agent.yaml") if part != ".")


def mapping(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be a string-keyed mapping")
    items = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in items):
        raise ValueError(f"{what} must be a string-keyed mapping")
    return cast(dict[str, object], items)


def text(row: dict[str, object], key: str, what: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what}.{key} must be a non-empty string")
    return value


def named(value: object, agent: str) -> object:
    """`value` with the agent's name filled in, in keys too: `{agent}` as it is, `{Agent}` capitalised, and
    `{AGENT}` as an environment variable's name spells it. Other braces stay."""
    if isinstance(value, str):
        return (value.replace("{agent}", agent).replace("{Agent}", agent.replace("-", " ").title())
                .replace("{AGENT}", agent.replace("-", "_").upper()))
    if isinstance(value, dict):
        filled: dict[object, object] = {}
        for key, item in cast(dict[object, object], value).items():
            name = named(key, agent)
            if name in filled:
                raise ValueError("a mapping repeats a key after filling in the agent name")
            filled[name] = named(item, agent)
        return filled
    if isinstance(value, list):
        return [named(item, agent) for item in cast(list[object], value)]
    return value


def _merged(shared: object, own: object) -> object:
    if isinstance(shared, dict) and isinstance(own, dict):
        base, over = cast(dict[object, object], shared), cast(dict[object, object], own)
        return {**base, **{key: _merged(base[key], item) if key in base else item for key, item in over.items()}}
    if isinstance(shared, list) and isinstance(own, list):
        return [*cast(list[object], shared), *cast(list[object], own)]
    return own


def with_defaults(shared: dict[str, object], own: dict[str, object], agent: str, *,
                  manifest: bool = False) -> dict[str, object]:
    """One agent's settings: `shared` with its name filled in, then its `own`. Mappings merge, a list follows
    the shared list, and any other own value replaces the shared one."""
    try:
        filled = mapping(named(shared, agent), "defaults")
        if manifest:
            for section in ("slot", "live"):
                block = filled.get(section)
                if isinstance(block, dict) and "secrets" in block:
                    raise ValueError("shared manifest defaults cannot supply slot.secrets or live.secrets")
        return cast(dict[str, object], _merged(filled, own))
    except RecursionError:
        raise ValueError("defaults could not be expanded or merged (RecursionError)") from None


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          timeout=120, env={**os.environ, "LC_ALL": "C"}).stdout


def resolve(repo: Path, commit: str) -> str:
    if not COMMIT.fullmatch(commit):
        raise ValueError("a full 40-hex commit is required")
    resolved = git(repo, "rev-parse", "--verify", "--quiet", commit + "^{commit}").decode().strip()
    if resolved != commit:
        raise ValueError("commit is not present in the repository")
    return commit


def require_release(repo: Path, commit: str, folder: str, release: str) -> None:
    """Refuse inputs read at `commit` unless its product folder is `release`, the configuration
    release in use: nousergon_lib.host_release names each release by that folder's tree id. The
    checkout moves when a deploy fetches, before it builds and activates, and stays ahead after a
    failed activation; reading there alone would pair that config with the old release's pin."""
    tree = git(repo, "rev-parse", "--verify", "--quiet", f"{commit}:{relative(folder)}").decode().strip()
    if tree != release:
        raise ValueError("source_not_released: the checkout's product folder is not the release in use")


def relative(path: str) -> str:
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError("expected a repository-relative file path")
    return path


def show(repo: Path, commit: str, path: str) -> bytes:
    if not COMMIT.fullmatch(commit):
        raise ValueError("a full 40-hex commit is required")
    body = git(repo, "show", f"{commit}:{relative(path)}")
    if len(body) > MAX_SOURCE:
        raise ValueError(f"{path} exceeds the source bound")
    return body


@dataclass(frozen=True)
class Defaults:
    manifest: dict[str, object] = field(default_factory=dict)
    config: dict[str, object] = field(default_factory=dict)


def config_document(body: bytes) -> dict[str, object]:
    return _document(body, "agent config", json_format=True)


def router_model(config: dict[str, object]) -> str:
    """Releases before Agens v0.12.63 kept the agent's model first in router.models."""
    router = mapping(config.get("router", {}), "router")
    model = router.get("model")
    if "model" not in router:
        models = router.get("models")
        if isinstance(models, list) and models:
            model = cast(list[object], models)[0]
    if not isinstance(model, str) or not model.strip():
        raise ValueError("missing router model")
    return model


def _document(body: bytes, where: str, *, json_format: bool = False) -> dict[str, object]:
    try:
        return mapping((json_document if json_format else yaml_document)(body.decode()), where)
    except (ValueError, yaml.YAMLError, TypeError, AttributeError, RecursionError) as error:
        raise ValueError(f"{where} could not be parsed ({type(error).__name__})") from None


def _committed_default(repo: Path, tree: str, path: str) -> bytes | None:
    try:
        entry = git(repo, "--literal-pathspecs", "ls-tree", "--full-tree", "-z", tree, "--", path)
        if not entry:
            return None
        mode, kind, oid = entry.split(b"\t", 1)[0].split()
        if mode not in (b"100644", b"100755") or kind != b"blob":
            raise ValueError("expected a regular Git blob")
        if int(git(repo, "cat-file", "-s", oid.decode())) > MAX_SOURCE:
            raise ValueError("shared defaults exceed the source bound")
        return git(repo, "cat-file", "blob", oid.decode())
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise ValueError(f"committed shared defaults could not be read ({type(error).__name__})") from None


def shared_defaults(layout: Layout, product: str, *, directory: Path | None = None,
                    source: tuple[Path, str] | None = None) -> Defaults | None:
    """Beside the agents folder, or at the product root if that is the agents folder. Never search
    outside the product or beside an individual agent's config. `source` names the product tree,
    not HEAD; when checking a release copy, require the same files at the same paths."""
    root = PurePosixPath(product)
    agents = PurePosixPath(layout.agents_dir)
    if not agents.is_relative_to(root):
        return None
    beside = agents.relative_to(root).parent

    def read(name: str, *, json_format: bool = False) -> dict[str, object]:
        path = relative((beside / name).as_posix())
        committed = _committed_default(*source, path) if source is not None else None
        body = committed
        if directory is not None:
            local = directory / path
            try:
                if local.resolve() != directory.resolve() / path or not stat.S_ISREG(local.lstat().st_mode):
                    raise ValueError("expected a regular file inside the product")
                with local.open("rb") as stream:
                    body = stream.read(MAX_SOURCE + 1)
            except FileNotFoundError:
                body = None
            except (OSError, ValueError, RuntimeError) as error:
                raise ValueError(f"{name} could not be read ({type(error).__name__})") from None
            if source is not None and body != committed:
                raise ValueError(f"{name} is missing from or differs in the release")
        if body is None:
            return {}
        if len(body) > MAX_SOURCE:
            raise ValueError(f"{name} exceeds the source bound")
        return _document(body, name, json_format=json_format)

    return Defaults(manifest=read("agent_defaults.yaml"), config=read("agens-defaults.json", json_format=True))


#: The live unit's template (`live.quadlet`). It is part of every release id, so a krepis release that
#: changes the unit's text is benched and promoted again on its own, with no input changed. Bump it
#: with any change to that text: `test_live_unit_text_is_pinned_to_its_template_identity` fails until then.
LIVE_UNIT_TEMPLATE = "stop-grace-1"


def inputs_sha256(files: dict[str, bytes], extra: dict[str, str] | None = None) -> str:
    listing = {name: hashlib.sha256(body).hexdigest() for name, body in files.items()}
    listing.update(extra or {})
    return hashlib.sha256(json.dumps(listing, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_manifest(body: bytes, agent: str, layout: Layout, defaults: Defaults | None) -> dict[str, object]:
    doc = _document(body, "agent.yaml")
    if doc.get("name") != agent:
        raise ValueError("agent.yaml must name its agent")
    # Both sets of defaults expand once, before merging, so an own key is never templated.
    own = with_defaults(layout.manifest_defaults, doc, agent)
    return with_defaults(defaults.manifest, own, agent, manifest=True) if defaults is not None else own


def manifest_document(repo: Path, commit: str, agent: str, layout: Layout,
                      defaults: Defaults | None = None) -> tuple[bytes, dict[str, object]]:
    if not AGENT.fullmatch(agent):
        raise ValueError("agent name refused")
    raw = show(repo, commit, layout.manifest(agent))
    return raw, read_manifest(raw, agent, layout, defaults)


def policies_paths(doc: dict[str, object]) -> list[str]:
    """agent.yaml `image.policies`: one policies file, or a list of them, in the same commit. They are staged as one
    file, in order, mounted beside the role, so each shared rule keeps one committed home."""
    image = mapping(doc.get("image") or {}, "image")
    if "policies" not in image:
        return []
    raw = image["policies"]
    if isinstance(raw, str):
        return [text(image, "policies", "image")]
    paths = cast(list[object], raw) if isinstance(raw, list) else []
    if not paths or not all(isinstance(path, str) and path.strip() for path in paths) or len(set(map(str, paths))) != len(paths):
        raise ValueError("image.policies must be a path or a list of distinct paths")
    return [str(path) for path in paths]


DEFAULT_AGAIN = "daily"


class LiveJob(NamedTuple):
    #: A path in the same commit.
    prompt: str
    #: The systemd calendar of its starts.
    calendar: str
    #: The file in the agent's inputs folder whose new rows are what the job runs for, or None: it runs at every start.
    rows: str | None
    again: str = DEFAULT_AGAIN


def job_again(rows: str | None, again: str | None) -> str:
    if again is None:
        return DEFAULT_AGAIN
    if rows is None or again not in ("daily", "never"):
        raise ValueError("live.jobs again needs rows and must be daily or never")
    return again


def live_jobs(doc: dict[str, object]) -> dict[str, LiveJob]:
    """agent.yaml `live.jobs`: prompt and calendar, optionally rows and again (`krepis.agent_slot.job`)."""
    live = mapping(doc.get("live") or {}, "live")
    jobs: dict[str, LiveJob] = {}
    for name, raw in mapping(live.get("jobs") or {}, "live.jobs").items():
        row = mapping(raw, "live.jobs entry")
        if not JOB.fullmatch(name) or set(row) - {"rows", "again"} != {"prompt", "calendar"}:
            raise ValueError("live.jobs entries need a job name, prompt and calendar, and may have rows")
        calendar = text(row, "calendar", "live.jobs entry")
        if not CALENDAR.fullmatch(calendar):
            raise ValueError("live.jobs calendar refused")
        rows = text(row, "rows", "live.jobs entry") if "rows" in row else None
        if rows is not None and not is_rows(rows):
            raise ValueError("live.jobs rows must be the name of a .json file")
        again = text(row, "again", "live.jobs entry") if "again" in row else None
        jobs[name] = LiveJob(text(row, "prompt", "live.jobs entry"), calendar, rows, job_again(rows, again))
    return jobs


#: The committed live.questions file in the read-only role mount, hashed with the other release inputs.
QUESTIONS = "questions.json"


def live_questions(doc: dict[str, object]) -> str | None:
    live = mapping(doc.get("live") or {}, "live")
    return relative(text(live, "questions", "live")) if "questions" in live else None


#: The staged name of the API track leads' brief (agent.yaml `live.lead_brief`).
LEAD_BRIEF = "lead-brief.md"


def lead_brief(doc: dict[str, object]) -> str | None:
    """agent.yaml `live.lead_brief`: the API track leads' brief, a path in the same commit, pinned like a job prompt."""
    live = mapping(doc.get("live") or {}, "live")
    return text(live, "lead_brief", "live") if "lead_brief" in live else None


#: The staged names of the wiki consolidation prompt and the secret-scan rules every note and page is checked with
#: (agent.yaml `live.wiki`).
WIKI_PROMPT = "wiki-prompt.md"
WIKI_SCAN_RULES = "wiki-scan-rules.toml"


def wiki_files(doc: dict[str, object]) -> dict[str, str]:
    """agent.yaml `live.wiki`: the consolidation prompt and the gitleaks rules, paths in the same commit, pinned like a
    job prompt, as staged name -> committed path."""
    live = mapping(doc.get("live") or {}, "live")
    if "wiki" not in live:
        return {}
    row = mapping(live["wiki"], "live.wiki")
    if set(row) != {"prompt", "scan_rules"}:
        raise ValueError("live.wiki needs exactly prompt and scan_rules")
    return {WIKI_PROMPT: text(row, "prompt", "live.wiki"), WIKI_SCAN_RULES: text(row, "scan_rules", "live.wiki")}


#: The staged name of the report rules the model reads when it starts a report (agent.yaml `live.reports`).
REPORT_RULES = "report-rules.md"


def report_rules(doc: dict[str, object]) -> str | None:
    """agent.yaml `live.reports`: the report rules, a path in the same commit, pinned like a job prompt."""
    live = mapping(doc.get("live") or {}, "live")
    if "reports" not in live:
        return None
    row = mapping(live["reports"], "live.reports")
    if set(row) != {"rules"}:
        raise ValueError("live.reports needs exactly rules")
    return text(row, "rules", "live.reports")


class _ManifestDumper(yaml.SafeDumper):
    def ignore_aliases(self, data: object) -> bool:
        # Anchor sharing is a source formatting choice, not an input to the agent.
        return True


def contexts(repo: Path, commit: str, agent: str, layout: Layout, *, role: bytes,
             defaults: Defaults | None = None) -> dict[str, bytes]:
    """The bench and live inputs besides the image: the manifest, the committed runtime config and
    the role files, each scheduled job's prompt among them. `role` is the brief from the deployed
    configuration release; the policies and prompts come from `commit`, like every other input."""
    resolve(repo, commit)
    raw, doc = manifest_document(repo, commit, agent, layout, defaults)
    slot = mapping(doc.get("slot"), "slot")
    config = show(repo, commit, text(slot, "config", "slot"))
    # Product-contained inputs have one representation, whether fully spelled out or factored.
    # Older layouts whose agents live outside the product cannot use shared files; keep their byte identity.
    if defaults is not None:
        try:
            raw = yaml.dump(doc, Dumper=_ManifestDumper, sort_keys=True).encode()  # noqa: S506 - a SafeDumper
            config = json.dumps(with_defaults(defaults.config, config_document(config), agent), sort_keys=True).encode()
        except (TypeError, ValueError, yaml.YAMLError, RecursionError) as error:
            raise ValueError(f"agent inputs could not be staged ({type(error).__name__})") from None
    own = {"agent.yaml": raw, "config.json": config}
    if layout.manifest_defaults and defaults is None:
        own["manifest-defaults.json"] = json.dumps(layout.manifest_defaults, sort_keys=True).encode()
    if not role.strip():
        raise ValueError("the role brief is empty")
    own["role/CONTEXT.md"] = role
    policies = policies_paths(doc)
    if policies:
        own["role/pinned-policies.md"] = b"\n".join(show(repo, commit, path) for path in policies)
    for name, job in live_jobs(doc).items():
        own[f"role/jobs/{name}.md"] = show(repo, commit, job.prompt)
    if questions := live_questions(doc):
        own[f"role/{QUESTIONS}"] = show(repo, commit, questions)
    brief = lead_brief(doc)
    if brief:
        own[f"role/{LEAD_BRIEF}"] = show(repo, commit, brief)
    for staged, path in wiki_files(doc).items():
        own[f"role/{staged}"] = show(repo, commit, path)
    rules = report_rules(doc)
    if rules:
        own[f"role/{REPORT_RULES}"] = show(repo, commit, rules)
    return own


def pin_units(config: dict[str, object], units: tuple[str, ...]) -> dict[str, object]:
    """Pin the host's list before hashing so changing only the list also changes the release."""
    value = config.get("approvals")
    if value is None and not units:
        return config
    approvals = {} if value is None else mapping(value, "approvals")
    if "units" in approvals:
        raise ValueError("approvals.units comes only from live leads.units")
    return {**config, "approvals": {**approvals, "units": list(units)}}


def stage(repo: Path, commit: str, agent: str, out: Path, layout: Layout, *, role: bytes,
          digest: str, defaults: Defaults | None = None, units: tuple[str, ...] = ()) -> dict[str, str]:
    """Write the inputs under `out` (files 0644, directories 0755, readable by the container's
    mapped user) and return their hash with the image digest: the release id."""
    own = contexts(repo, commit, agent, layout, role=role, defaults=defaults)
    config = config_document(own["config.json"])
    pinned = pin_units(config, units)
    if pinned is not config:
        own["config.json"] = json.dumps(pinned, sort_keys=True).encode()
    out.mkdir(parents=True, exist_ok=True)
    for relative_name, body in own.items():
        target = out / relative_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.parent.chmod(0o755)
        with target.open("xb") as stream:
            os.fchmod(stream.fileno(), 0o644)
            stream.write(body)
    return {"agent": agent, "commit": commit, "agent_inputs_sha256": inputs_sha256(own, {"@image": digest, "@unit": LIVE_UNIT_TEMPLATE})}
