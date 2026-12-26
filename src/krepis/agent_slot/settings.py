"""Typed inputs for rendering and running an agent-slot deployment."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PositiveInt, StringConstraints, model_validator

from krepis.strict_config import yaml_document

from .context import Layout, mapping, with_defaults

TimerMinutes = Annotated[int, Field(strict=True, ge=1, le=59)]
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
    """An AWS Lambda that pushes a branch bundle and opens a pull request as the operator's GitHub App
    (`nousergon_lib.agent_pr_lambda`), called through an alias that answers only push and open for lead branches."""

    #: The function and alias the host invokes, `NAME:ALIAS`.
    function: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}:[A-Za-z0-9_-]{1,128}$")]
    #: The role in this account the host takes to invoke it, and nothing else.
    role: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9+=,.@_-]{1,64}$")]
    #: The GitHub owner of every track repository: the bot takes a repository name without its owner.
    owner: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9-]{1,39}$")]


class LeadSettings(StrictModel):
    """`agens lead` for this agent (track leads fired as Claude Code routines), run in its own short-lived container
    from the live image: the lead's credentials are mounted there and never into the live container, so the process
    that calls the model cannot read them (Agens refuses to start when it can)."""

    #: Credential file name in the container -> SSM parameter, as `live.secrets`. Each run writes them to its own
    #: ramfs under `secret_files.LEAD_ROOT` and removes them after. Leads that run only on API models need none.
    secrets: dict[str, str] = Field(default_factory=dict[str, str])
    #: How often `lead check` runs, in whole minutes.
    check_minutes: TimerMinutes = 5
    #: The operator's pull request bot, which pushes an API lead's branch and opens its pull request
    #: (`krepis.agent_slot.lead_run`). Without it, API lead runs are refused.
    bot: LeadBot | None = None


class WikiSettings(StrictModel):
    """Hourly report publishing and nightly consolidation of the agent's wiki notes (`krepis.agent_slot.wiki`), in containers of its own: the deploy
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


class StateBackupSettings(StrictModel):
    """A daily, application-consistent copy of the live state database (SQLite online backup API),
    stored append-only at `{key_prefix}/{agent}/{YYYY-MM-DD}.sqlite` in its own `bucket`: the state holds the agent's
    private text, so it goes where only the backup writer may put and only its restorers may read, never the bucket
    the slot shares with other readers."""

    #: S3 bucket name ("Amazon S3 general purpose bucket naming rules").
    bucket: S3BucketName
    #: Relative S3 key prefix: no leading or trailing slash, no empty or dot segment.
    key_prefix: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*$")]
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


class InputSettings(StrictModel):
    """Records the agent judges from, copied by the host into `<state folder>/inputs/` every `every_minutes`
    (`fetch_inputs`): the agent's sandbox has no cloud credentials, and the host's own role reads them."""

    bucket: S3BucketName | None = None
    #: File name in the inputs folder -> S3 key. A plain file name, so a copy never leaves the folder.
    files: dict[Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")],
                Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*$")]] = Field(
        default_factory=dict)
    pages: PageSource | None = None
    check_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]
    label: UnitLabel
    every_minutes: TimerMinutes = 15

    @model_validator(mode="after")
    def _copies_something(self) -> InputSettings:
        if not self.files and self.pages is None:
            raise ValueError("inputs needs files, pages or both")
        if self.files and self.bucket is None:
            raise ValueError("inputs files need a bucket")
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
    state: str
    root: UnitPath
    credential_dir: str
    python: UnitPath
    image_uid: int
    account: str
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
