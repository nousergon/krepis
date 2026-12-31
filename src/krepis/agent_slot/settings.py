"""Typed inputs for rendering and running an agent-slot deployment."""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, cast

from pydantic import (AfterValidator, BaseModel, ConfigDict, Field, PositiveInt, StringConstraints, field_validator,
                      model_validator)

from krepis.strict_config import yaml_document

from .agent_folder import INPUT_NAME, JOB_ENDINGS
from .context import (AGENT, DEFAULT_AGAIN, Layout, lead_brief, live_jobs, live_questions, mapping, policies_paths,
                      report_rules, wiki_files, with_defaults)

TimerMinutes = Annotated[int, Field(strict=True, ge=1, le=59)]
SERVICE_NAME = r"^[A-Za-z0-9@._-]+\.service$"
ServiceName = Annotated[str, StringConstraints(pattern=SERVICE_NAME)]
UnitPath = Annotated[str, StringConstraints(pattern=r"^/[a-zA-Z0-9_./-]+$")]
#: A PostgreSQL server on this host that knows the system user (peer authentication), reached through its socket: Prisma
#: and libpq both take this form. A password can't be written in it, so it is a setting and not a secret.
LocalDsn = Annotated[str, StringConstraints(
    pattern=r"^postgresql://[a-z_][a-z0-9_]*@localhost/[a-z_][a-z0-9_]*\?host=/[a-zA-Z0-9_./-]+$")]
#: Written into Description=, where % is a specifier and a quote or backslash is an escape.
UnitLabel = Annotated[str, StringConstraints(pattern=r"^[^\x00-\x1f\x7f%\"'\\]+$")]
Digest = Annotated[str, StringConstraints(pattern=r"^sha256:[a-f0-9]{64}$")]
#: The digest a deployment file carries until its operator pins a signed image.
PLACEHOLDER_DIGEST = "sha256:" + "0" * 64

#: Prefixes and suffixes S3 reserves for its own buckets and access points.
BUCKET_RESERVED_PREFIXES = ("xn--", "sthree-", "amzn-s3-demo-")
BUCKET_RESERVED_SUFFIXES = ("-s3alias", "--ol-s3", ".mrap", "--x-s3", "--table-s3")


def check_bucket_name(value: str) -> str:
    """The rest of S3's general-purpose bucket rules, which the pattern cannot see; each refusal names
    the rule, never the value (the models hide their input in errors)."""
    if ".." in value:
        raise ValueError("a bucket name has no two dots in a row")
    if ".-" in value or "-." in value:
        raise ValueError("a bucket name has no dot next to a hyphen")
    labels = value.split(".")
    if len(labels) == 4 and all(label.isdigit() for label in labels):
        raise ValueError("a bucket name is not an IP address")
    if value.startswith(BUCKET_RESERVED_PREFIXES):
        raise ValueError("a bucket name starts with no reserved prefix (xn--, sthree-, amzn-s3-demo-)")
    if value.endswith(BUCKET_RESERVED_SUFFIXES):
        raise ValueError("a bucket name ends with no reserved suffix "
                         "(-s3alias, --ol-s3, .mrap, --x-s3, --table-s3)")
    return value


#: An S3 general-purpose bucket name: 3-63 lowercase letters, digits, dots and hyphens, without the
#: forms S3 reserves ("Amazon S3 general purpose bucket naming rules").
S3BucketName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$"),
                         AfterValidator(check_bucket_name)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ImageVerify(StrictModel):
    """The consumer's trust policy for the pinned image, passed to cosign unchanged."""

    certificate_identity_regexp: Annotated[str, StringConstraints(min_length=1)]
    certificate_oidc_issuer: Annotated[str, StringConstraints(min_length=1)]
    source_repository: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")]


#: An OCI repository with no tag or digest (distribution reference grammar): an optional registry
#: host with port, then lowercase path components. A tag is refused, so only the digest selects.
Repository = Annotated[str, StringConstraints(
    pattern=r"^(?:[A-Za-z0-9.-]+(?::[0-9]+)?/)?[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*(?:/[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*)*$")]


class ImagePin(StrictModel):
    ref: Repository
    digest: Digest
    verify: ImageVerify

    @property
    def reference(self) -> str:
        return f"{self.ref}@{self.digest}"


class LeadBot(StrictModel):
    """An AWS Lambda that applies a lead's issue changes as the operator's GitHub App
    (`nousergon_lib.agent_pr_lambda`), called through an alias that answers only those actions."""

    #: The function and alias the host invokes, `NAME:ALIAS`.
    function: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}:[A-Za-z0-9_-]{1,128}$")]
    #: The role in this account the host takes to invoke it, and nothing else.
    role: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9+=,.@_-]{1,64}$")]
    #: The GitHub owner of every track repository: the bot takes a repository name without its owner.
    owner: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9-]{1,39}$")]


class S3Prefix(StrictModel):
    bucket: S3BucketName
    #: Relative S3 key prefix: no leading or trailing slash, no empty or dot segment.
    key_prefix: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*$")]


class LeadSettings(StrictModel):
    """`agens lead` for this agent (track leads fired as Claude Code routines), run in its own short-lived container
    from the live image: the lead's credentials are mounted there and never into the live container, so the process
    that calls the model cannot read them (Agens refuses to start when it can)."""

    #: Credential file name in the container -> SSM parameter, as `live.secrets`. Each run writes them to its own
    #: ramfs under `secret_files.LEAD_ROOT` and removes them after. Leads that run only on API models need none.
    secrets: dict[str, str] = Field(default_factory=dict[str, str])
    #: Host services the operator permits Agens to start after approval.
    units: list[ServiceName] = Field(default_factory=list[str])
    #: How often `lead check` runs, in whole minutes.
    check_minutes: TimerMinutes = 5
    #: The operator's issue bot, which applies an API lead's plan of issue changes (`krepis.agent_slot.lead_run`).
    #: Without it, API lead runs are refused.
    bot: LeadBot | None = None
    #: What an API lead run does with its plan: `record` records each action as planned and sends nothing; `apply`
    #: sends each action to the bot as one request.
    apply: Literal["record", "apply"] = "record"
    #: Host destination for API run traces, partitioned by the run's UTC date.
    traces: S3Prefix | None = None


class OwnPageSettings(StrictModel):
    """The agent keeps a page of its own in the shared wiki: a scheduled job of its (`live.jobs`) writes it, and the
    hourly wiki job publishes it (`krepis.agent_slot.wiki`)."""

    #: A page whose "Last checked" date is more days ago than this turns the record to attention.
    stale_after_days: Annotated[int, Field(strict=True, ge=1)]


class WikiSettings(StrictModel):
    """The agent's side of the shared wiki (`krepis.agent_slot.wiki`), in containers of its own: the deploy
    key goes only to the git steps, never to the step that calls the model."""

    #: The wiki's SSH remote, whose main branch takes this deploy key's direct pushes.
    remote: Annotated[str, StringConstraints(pattern=r"^git@github\.com:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.git$")]
    #: Host folder for the key-side bare repository: outside every folder the live container mounts (checked at
    #: run time), so the model's side can never write its hooks or config.
    key_repo: UnitPath
    #: SSM parameter holding the deploy key (write access on that repository only).
    key: Annotated[str, StringConstraints(pattern=r"^/[A-Za-z0-9_./-]+$")]
    #: The remote host's published SSH host keys, one `host type key` line each; no other key is trusted.
    known_hosts: Annotated[list[Annotated[str, StringConstraints(
        pattern=r"^[a-z0-9.-]+ (?:ssh-ed25519|ecdsa-sha2-nistp256|ssh-rsa) [A-Za-z0-9+/=]+$")]], Field(min_length=1)]
    #: Credential file name -> SSM parameter for the consolidation step only, as `live.secrets` (the router key).
    secrets: dict[str, str] = Field(default_factory=dict[str, str])
    #: The UTC hour whose run also consolidates the notes.
    hour_utc: Annotated[int, Field(strict=True, ge=0, le=23)] = 9
    #: The minute past each hour the run starts. Agents that push to the same wiki take different minutes, so their
    #: pushes never race.
    minute: Annotated[int, Field(strict=True, ge=0, le=59)] = 23
    #: Notes waiting longer than this turn the record to attention.
    stale_after_s: Annotated[int, Field(strict=True, ge=3600)] = 36 * 3600
    own_page: OwnPageSettings | None = None


class StateBackupSettings(S3Prefix):
    """A daily, application-consistent copy of the live state database (SQLite online backup API),
    stored append-only at `{key_prefix}/{agent}/{YYYY-MM-DD}.sqlite` in its own `bucket`: the state holds the agent's
    private text, so it goes where only the backup writer may put and only its restorers may read, never the bucket
    the slot shares with other readers."""

    check_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]
    label: UnitLabel
    #: Whole minutes, at least one minute past the one-day cadence, so the envelope's grace is never zero.
    stale_after_s: Annotated[int, Field(strict=True, ge=86460, multiple_of=60)]


class PageSource(StrictModel):
    """A loopback page list copied in as text: `index` answers one page name per line, and `<index>/<name>` that
    page's text. Loopback only, so the copy never needs a sign-in, a credential or another host."""

    index: Annotated[str, StringConstraints(pattern=r"^http://(?:127\.0\.0\.1|localhost):[0-9]{1,5}(?:/[A-Za-z0-9_.-]+)+$")]
    #: The folder under `inputs/` the pages go to; pages the index no longer lists are removed from it.
    folder: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,31}$")]


#: A single {newest} names a dated folder or the stem of a dated JSON file.
NEWEST = "{newest}"
KEY_PART = r"[A-Za-z0-9_.-]+"
InputKey = Annotated[str, StringConstraints(
    pattern=rf"^(?:{KEY_PART}/)*(?:{KEY_PART}|{re.escape(NEWEST)}(?:\.json|(?:/{KEY_PART})+))$")]


class InputSource(StrictModel):
    bucket: S3BucketName
    key: InputKey


class InputSettings(StrictModel):
    """Records the agent judges from, copied by the host into `<state folder>/inputs/` every `every_minutes`
    (`fetch_inputs`): the agent's sandbox has no cloud credentials, and the host's own role reads them."""

    bucket: S3BucketName | None = None
    #: File name in the inputs folder -> key in the shared bucket or a source with its own bucket.
    files: dict[Annotated[str, StringConstraints(pattern=INPUT_NAME)], InputKey | InputSource] = Field(
        default_factory=dict)
    pages: PageSource | None = None
    check_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]
    label: UnitLabel
    every_minutes: TimerMinutes = 15

    @model_validator(mode="after")
    def _copies_something(self) -> InputSettings:
        if not self.files and self.pages is None:
            raise ValueError("inputs needs files, pages or both")
        if self.bucket is None and any(isinstance(source, str) for source in self.files.values()):
            raise ValueError("plain input keys need a bucket")
        if any(name.endswith(JOB_ENDINGS) for name in self.files):
            raise ValueError("inputs files may not end in .new.json or .given.json: the jobs write those")
        if self.pages is not None and self.pages.folder in self.files:
            raise ValueError("inputs pages folder must not be a file name")
        return self


class SlotSettings(StrictModel):
    bucket: str
    check_prefix: str
    region: str
    podman: str
    #: cosign >= 3.0.1 (checked at run time); it verifies the pinned image's signature and provenance.
    cosign: UnitPath
    state_root: UnitPath
    slot_secrets: str
    slot_cadence: TimerMinutes
    mount: str
    umount: str
    notices: tuple[str, ...] = ()
    command_prefixes: tuple[str, ...] = ()
    command_replies: tuple[str, ...] = ()
    metrics_dsn_parameter: Annotated[str, StringConstraints(pattern=r"^/?[A-Za-z0-9_./-]+$")]
    #: A daily state backup: the validator below keeps it out of the shared `bucket`. An agent's own
    #: `live` section gives its backup; the slot's (`Settings.load`) is every agent's, checked there too.
    state_backup: StateBackupSettings | None = None

    @model_validator(mode="after")
    def _backup_has_its_own_bucket(self) -> SlotSettings:
        backup = self.state_backup
        if backup is not None and backup.bucket == self.bucket:
            raise ValueError("state_backup.bucket must differ from bucket: the backup holds private text, so it "
                             "needs a bucket of its own, not the bucket the slot shares with other readers")
        return self


class Settings(SlotSettings):
    layout: Layout
    #: `deploy.root`: its `.deploy.lock` is the host deploy's lock (nousergon_lib.host_release).
    deploy_root: UnitPath
    #: The product's folder in that checkout (`deploy.source.config`'s folder): host_release names
    #: each configuration release by its tree id, so inputs are used only where it is the active one.
    config_folder: str

    @property
    def repo(self) -> str:
        """The product's own configuration checkout, which nousergon_lib.host_release keeps at
        `<deploy.root>/source`. The slot and swap read every input at a full commit there, so no
        other repository's checkout can feed a release."""
        return f"{self.deploy_root.rstrip('/')}/source"

    @property
    def ref(self) -> str:
        """That checkout's last fetched commit: the newest input the slot benches. A deploy moves it
        before it builds and activates the release, so it can run ahead of `current` briefly."""
        return "HEAD"

    @classmethod
    def load(cls, path: Path) -> tuple[Settings, dict[str, LiveSettings]]:
        """The sections the slot, swap and health commands run on. The whole file, `deploy` and
        `systemd` included, is validated by `config check` before a release is activated."""
        runtime = Runtime.read(path)
        fields = {**runtime.slot.model_dump(), "layout": runtime.layout, "deploy_root": runtime.deploy.root,
                  "config_folder": PurePosixPath(runtime.deploy.source.config).parent.as_posix()}
        settings = cls.model_validate(fields)
        # Each agent's backup gets the slot's check too (it is not in the shared bucket), before it runs.
        for agent in runtime.live.values():
            backup = agent.state_backup
            if backup is not None:
                _ = settings.model_copy(update={"state_backup": backup}).state_backup
        return settings, runtime.live

    def check_path(self, check_id: str) -> str:
        return f"{self.check_prefix.rstrip('/')}/{check_id}"


class HealthPublishSettings(StrictModel):
    check_id: str
    label: UnitLabel
    cadence_minutes: PositiveInt
    stale_after_s: PositiveInt
    record_key: str
    details_key: str
    metrics_outbox: str
    run_id_prefix: str = Field(min_length=1, description="Prefix immediately before the UTC date in the daily run ID.")
    run_key: str = Field(min_length=1, description="Value for both the run key and kind.")
    run_name: str = Field(min_length=1)
    run_source: str = Field(min_length=1)
    #: Tool calls the agent could not run (its sandbox failed, or it could not get a GitHub token) in the hour its
    #: heartbeat reports. At this many the health turns red and pages. Normal runs report none.
    tool_failure_limit: PositiveInt = 3


class UnitLimits(StrictModel):
    """The live unit's `MemoryMax=` (bytes) and `TasksMax=`. Without them the swap carries over the limits of the
    unit that runs now, so an agent with no unit yet (a first install) needs them."""

    memory_max: PositiveInt
    tasks_max: PositiveInt


class LiveSettings(StrictModel):
    unit: str
    bundle_unit: str
    quadlet_path: str
    generator: str
    state: UnitPath
    root: UnitPath
    credential_dir: str
    python: UnitPath
    image_uid: int
    account: Annotated[str, StringConstraints(pattern=r"^[a-z_][a-z0-9_-]{0,30}$")]
    uid: Annotated[int, Field(strict=True, gt=0, lt=4294967295)] | None = None
    container_name: str
    config_target: str
    description: str
    committed_hold: str
    installed_hold: str
    cadence: PositiveInt
    health_fresh_seconds: PositiveInt
    state_tables: tuple[str, ...] = ()
    health_path: str | None = None
    #: Where activation installs the release's job timers (agent.yaml `live.jobs`).
    job_timer_dir: str = "/etc/systemd/system"

    limits: UnitLimits | None = None

    health_publish: HealthPublishSettings | None = None
    state_backup: StateBackupSettings | None = None
    leads: LeadSettings | None = None
    inputs: InputSettings | None = None
    wiki: WikiSettings | None = None

    @property
    def approved_units(self) -> tuple[str, ...]:
        """The operator's service list for checking and staging this agent's release."""
        return tuple(self.leads.units) if self.leads else ()


def deployment_document(path: Path) -> dict[str, object]:
    """The deployment file, with `live_defaults` (what every agent's `live` block shares) merged into each block."""
    document = mapping(yaml_document(path.read_text(encoding="utf-8")), "the deployment file")
    shared = mapping(document.pop("live_defaults", {}), "live_defaults")
    if shared:
        document["live"] = {agent: with_defaults(shared, mapping(own, "a live block"), agent)
                            for agent, own in mapping(document.get("live"), "live").items()}
    return document


class DeploySource(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    config: str


class DeployRoot(BaseModel):
    """`deploy.root` and `deploy.source.config` alone; `deployment.Deployment` validates the whole
    section with the lib's schema."""

    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    root: UnitPath
    source: DeploySource


class Runtime(BaseModel):
    """The runtime sections of a deployment file; the others belong to `deployment.Deployment`."""

    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    layout: Layout
    slot: SlotSettings
    live: dict[str, LiveSettings]
    deploy: DeployRoot
    image: ImagePin

    @classmethod
    def read(cls, path: Path) -> Runtime:
        return cls.model_validate(deployment_document(path))


#: A non-negative count in an Agens config; JSON numbers, not numeric strings.
AgensCount = Annotated[int, Field(strict=True, ge=0)]


class AgentPrompt(StrictModel):
    case: str
    kind: str
    text: str


class AgentSlot(StrictModel):
    """The manifest's `slot` section, checked by the same helpers the slot runs before a bench."""

    config: Annotated[str, StringConstraints(min_length=1)]
    prompts: list[AgentPrompt] | None = None
    proc_unmask: list[str] = Field(default_factory=list)
    secrets: dict[str, str] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("prompts", mode="before")
    @classmethod
    def _prompts(cls, value: object) -> object:
        from .slot import manifest_prompts

        manifest_prompts(value)
        return value

    @field_validator("proc_unmask", mode="before")
    @classmethod
    def _proc_unmask(cls, value: object) -> object:
        from .slot import manifest_proc_unmask

        manifest_proc_unmask(value, "agent.yaml")
        return value

    @field_validator("secrets", mode="before")
    @classmethod
    def _slot_secrets(cls, value: object) -> object:
        from .slot import manifest_secrets

        manifest_secrets(value, "slot.secrets", {})
        return value

    @field_validator("env", mode="before")
    @classmethod
    def _env(cls, value: object) -> object:
        if value is None:
            return {}
        if not isinstance(value, dict) or not all(isinstance(key, str) and isinstance(item, str)
                                                   for key, item in cast(dict[object, object], value).items()):
            raise ValueError("slot.env must map names to strings")
        return cast(dict[str, str], value)


class AgentImage(StrictModel):
    policies: str | list[str] | None = None

    @field_validator("policies")
    @classmethod
    def _policies(cls, value: object) -> object:
        policies_paths({"image": {"policies": value}})
        return value


class AgentLiveJob(StrictModel):
    prompt: str
    calendar: str
    rows: str | None = None
    again: str = DEFAULT_AGAIN


class AgentLiveWiki(StrictModel):
    prompt: str
    scan_rules: str


class AgentLiveReports(StrictModel):
    rules: str


class AgentLive(StrictModel):
    questions: str | None = None
    lead_brief: str | None = None
    jobs: dict[str, AgentLiveJob] = Field(default_factory=dict)
    reports: AgentLiveReports | None = None
    wiki: AgentLiveWiki | None = None
    secrets: dict[str, str] = Field(default_factory=dict)

    @field_validator("questions", mode="before")
    @classmethod
    def _questions(cls, value: object) -> object:
        return live_questions({"live": {"questions": value}})

    @field_validator("lead_brief", mode="before")
    @classmethod
    def _lead_brief(cls, value: object) -> object:
        lead_brief({"live": {"lead_brief": value}})
        return value

    @field_validator("jobs", mode="before")
    @classmethod
    def _jobs(cls, value: object) -> object:
        live_jobs({"live": {"jobs": value}})
        return {} if value is None else value

    @field_validator("reports", mode="before")
    @classmethod
    def _reports(cls, value: object) -> object:
        report_rules({"live": {"reports": value}})
        return value

    @field_validator("wiki", mode="before")
    @classmethod
    def _wiki(cls, value: object) -> object:
        wiki_files({"live": {"wiki": value}})
        return value

    @field_validator("secrets", mode="before")
    @classmethod
    def _live_secrets(cls, value: object) -> object:
        from .slot import manifest_secrets

        manifest_secrets(value, "live.secrets", {})
        return value


class AgentManifest(StrictModel):
    """One agent's merged `agent.yaml`, after shared defaults are applied."""

    name: str
    image: AgentImage = Field(default_factory=AgentImage)
    slot: AgentSlot
    live: AgentLive = Field(default_factory=AgentLive)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not AGENT.fullmatch(value):
            raise ValueError("agent name refused")
        return value

    @field_validator("image", mode="before")
    @classmethod
    def _image(cls, value: object) -> object:
        return {} if value is None else value

    @field_validator("live", mode="before")
    @classmethod
    def _live(cls, value: object) -> object:
        return {} if value is None else value


class AgensRouter(StrictModel):
    base_url: str | None = None
    key_env: str | None = None
    models: list[str] | None = None


class AgensModelPicker(StrictModel):
    choosers: list[str] | None = None
    models: list[str] | None = None
    hide: list[str] | None = None


class AgensThreadHistory(StrictModel):
    max_messages: AgensCount | None = None
    max_chars: AgensCount | None = None


class AgensSlack(StrictModel):
    bot_token_env: str | None = None
    app_token_env: str | None = None


class AgensGithubApp(StrictModel):
    app_id_env: str | None = None
    private_key_env: str | None = None
    owner: str | None = None
    permissions: dict[str, str] | None = None


class AgensBash(StrictModel):
    workdir: str | None = None
    allow_hosts: list[str] | None = None
    read_paths: list[str] | None = None
    github_app: AgensGithubApp | None = None
    timeout_s: AgensCount | None = None
    max_steps: AgensCount | None = None


class AgensApprovals(StrictModel):
    approvers: list[str] | None = None
    repos: list[str] | None = None
    outbox_path: str | None = None
    expire_minutes: AgensCount | None = None


class AgensJobBash(StrictModel):
    max_steps: AgensCount | None = None
    timeout_s: AgensCount | None = None


class AgensJob(StrictModel):
    channel: str | None = None
    teammates: list[str] | None = None
    timeout_s: AgensCount | None = None
    bash: AgensJobBash | None = None
    prompt_path: str | None = None
    prompt_sha256: str | None = None


class AgensLeadTrack(StrictModel):
    runner: str | None = None
    repo: str | None = None
    repos: list[str] | None = None
    number: AgensCount | None = None


class AgensLeadRun(StrictModel):
    model: str | None = None
    timeout_s: AgensCount | None = None
    max_steps: AgensCount | None = None
    brief_path: str | None = None
    brief_sha256: str | None = None
    out_path: str | None = None
    workdir: str | None = None


class AgensLeads(StrictModel):
    tracks: list[AgensLeadTrack] | None = None
    authors: list[str] | None = None
    silent_minutes: AgensCount | None = None
    max_live: AgensCount | None = None
    run: AgensLeadRun | None = None


class AgensWiki(StrictModel):
    author: str | None = None
    notes_bytes: AgensCount | None = None
    page_limit_bytes: AgensCount | None = None
    repo_path: str | None = None
    inbox_path: str | None = None
    prompt_path: str | None = None
    prompt_sha256: str | None = None
    secret_scan_config: str | None = None


class AgensReports(StrictModel):
    link_base: str | None = None
    max_words: AgensCount | None = None
    rules_path: str | None = None
    rules_sha256: str | None = None
    outbox_path: str | None = None


class AgensConfig(StrictModel):
    """An agent's merged `agens-config.json`: Agens's keys and value shapes, with unknown keys refused."""

    workspace: str | None = None
    app: str | None = None
    bot_user: str | None = None
    users: list[str] | None = None
    channels: list[str] | None = None
    state_path: str | None = None
    router: AgensRouter | None = None
    model_picker: AgensModelPicker | None = None
    thread_history: AgensThreadHistory | None = None
    slack: AgensSlack | None = None
    health_path: str | None = None
    bash: AgensBash | None = None
    approvals: AgensApprovals | None = None
    jobs: dict[str, AgensJob] | None = None
    leads: AgensLeads | None = None
    reminders: dict[str, object] | None = None
    reply_deadline_s: AgensCount | None = None
    reply_max_words: AgensCount | None = None
    wiki: AgensWiki | None = None
    reports: AgensReports | None = None
    context_path: str | None = None
    context_sha256: str | None = None
    policy_context_path: str | None = None
    policy_context_sha256: str | None = None
