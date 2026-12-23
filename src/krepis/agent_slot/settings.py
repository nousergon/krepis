"""Typed inputs for rendering and running an agent-slot deployment."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints

from krepis.strict_config import yaml_document

from .context import Layout

TimerMinutes = Annotated[int, Field(strict=True, ge=1, le=59)]
UnitPath = Annotated[str, StringConstraints(pattern=r"^/[a-zA-Z0-9_./-]+$")]
#: Written into Description=, where % is a specifier and a quote or backslash is an escape.
UnitLabel = Annotated[str, StringConstraints(pattern=r"^[^\x00-\x1f\x7f%\"'\\]+$")]
Digest = Annotated[str, StringConstraints(pattern=r"^sha256:[a-f0-9]{64}$")]
#: The digest a deployment file carries until its operator pins a signed image.
PLACEHOLDER_DIGEST = "sha256:" + "0" * 64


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
        return cls.model_validate(fields), runtime.live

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


class StateBackupSettings(StrictModel):
    """A daily, application-consistent copy of the live state database (SQLite online backup API),
    stored append-only at `{key_prefix}/{agent}/{YYYY-MM-DD}.sqlite` in its own `bucket`: the state holds the agent's
    private text, so it goes where only the backup writer may put and only its restorers may read, never the bucket
    the slot shares with other readers."""

    #: S3 bucket name (AWS naming rules: 3-63 lowercase letters, digits, dots and hyphens).
    bucket: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")]
    #: Relative S3 key prefix: no leading or trailing slash, no empty or dot segment.
    key_prefix: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*$")]
    check_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]
    label: UnitLabel
    #: Whole minutes, at least one minute past the one-day cadence, so the envelope's grace is never zero.
    stale_after_s: Annotated[int, Field(strict=True, ge=86460, multiple_of=60)]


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

    health_publish: HealthPublishSettings | None = None
    state_backup: StateBackupSettings | None = None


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
        return cls.model_validate(yaml_document(path.read_text(encoding="utf-8")))
