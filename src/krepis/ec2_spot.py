"""Launch EC2 spot instances with rotation on capacity errors.

- :func:`launch` tries ``(instance_type, subnet)`` combinations in the order
  given and returns the first instance id.
- :func:`launch_self_starting` launches a box that runs its own job from
  user-data, falls back to on-demand, and is safe to retry.
- :func:`classify_termination` says whether AWS reclaimed an instance.
- :func:`relaunch_decision` says whether a launcher should try again.

The CLI (``python -m krepis.ec2_spot``) offers ``launch``,
``classify-termination`` and ``relaunch-decision``. ``launch`` prints the
instance id on stdout and exits :data:`CAPACITY_EXIT_CODE` when every
combination was out of capacity and :data:`QUOTA_EXIT_CODE` on an account-wide
spot quota.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Final,
    Protocol,
    Sequence,
    TypedDict,
    Unpack,
    runtime_checkable,
)

from botocore.exceptions import ClientError

if TYPE_CHECKING:
    import boto3

logger = logging.getLogger(__name__)

# ── The EC2 surface this module uses ─────────────────────────────────────────
# boto3 ships no type information, so the client is declared structurally here:
# exactly the three calls below and the parts of their replies that are read.
# Passing a real ``ec2`` client (or a moto/boto3 mock of one) still type checks.


class _TagDict(TypedDict, total=False):
    Key: str
    Value: str


class _InstanceStateDict(TypedDict, total=False):
    Name: str


class _StateReasonDict(TypedDict, total=False):
    Code: str


class _InstanceDict(TypedDict, total=False):
    InstanceId: str
    ClientToken: str
    Tags: list[_TagDict]
    State: _InstanceStateDict
    StateReason: _StateReasonDict
    StateTransitionReason: str


class _ReservationDict(TypedDict, total=False):
    Instances: list[_InstanceDict]


class _DescribeInstancesResponse(TypedDict, total=False):
    Reservations: list[_ReservationDict]
    NextToken: str


class _SpotRequestStatusDict(TypedDict, total=False):
    Code: str


class _SpotInstanceRequestDict(TypedDict, total=False):
    Status: _SpotRequestStatusDict


class _DescribeSpotInstanceRequestsResponse(TypedDict, total=False):
    SpotInstanceRequests: list[_SpotInstanceRequestDict]


class _RunInstancesResponse(TypedDict, total=False):
    Instances: list[_InstanceDict]


class _ClientTokenFilter(TypedDict):
    Name: str
    Values: list[str]


class _DescribeInstancesKwargs(TypedDict, total=False):
    Filters: list[_ClientTokenFilter]
    NextToken: str
    InstanceIds: list[str]


class _EbsDict(TypedDict):
    VolumeSize: int
    VolumeType: str


class _BlockDeviceMappingDict(TypedDict):
    DeviceName: str
    Ebs: _EbsDict


class _IamInstanceProfileDict(TypedDict):
    Name: str


class _SpotOptionsDict(TypedDict):
    SpotInstanceType: str
    InstanceInterruptionBehavior: str


class _InstanceMarketOptionsDict(TypedDict):
    MarketType: str
    SpotOptions: _SpotOptionsDict


class _TagSpecificationDict(TypedDict):
    ResourceType: str
    Tags: list[_TagDict]


class _RunInstancesKwargs(TypedDict, total=False):
    ImageId: str
    InstanceType: str
    KeyName: str
    SecurityGroupIds: list[str]
    SubnetId: str
    IamInstanceProfile: _IamInstanceProfileDict
    MinCount: int
    MaxCount: int
    InstanceInitiatedShutdownBehavior: str
    BlockDeviceMappings: list[_BlockDeviceMappingDict]
    InstanceMarketOptions: _InstanceMarketOptionsDict
    TagSpecifications: list[_TagSpecificationDict]
    UserData: str
    ClientToken: str


class _SpotInstanceRequestFilter(TypedDict):
    Name: str
    Values: list[str]


class _DescribeSpotInstanceRequestsKwargs(TypedDict):
    Filters: list[_SpotInstanceRequestFilter]


class _ClientErrorResponse(TypedDict, total=False):
    Error: dict[str, object]


@runtime_checkable
class _EC2Client(Protocol):
    """The EC2 calls this module makes; parameter dicts are unchanged.

    The argument types are exactly the ones boto3 declares for these calls
    (``RunInstancesInput`` and friends, ``**kwargs: Unpack[...]``); the reply
    is read through :class:`_RunInstancesResponse` and its siblings.
    """

    def run_instances(self, **kwargs: Unpack[_RunInstancesKwargs]) -> _RunInstancesResponse: ...

    def describe_instances(
        self, **kwargs: Unpack[_DescribeInstancesKwargs]
    ) -> _DescribeInstancesResponse: ...

    def describe_spot_instance_requests(
        self, **kwargs: Unpack[_DescribeSpotInstanceRequestsKwargs]
    ) -> _DescribeSpotInstanceRequestsResponse: ...


def _ec2_client(session: boto3.Session | None, region: str) -> _EC2Client:
    """The EC2 client for ``session`` (or the default session).

    boto3 has no type information, so its ``client()`` returns ``Any``; the
    result is checked against :class:`_EC2Client` instead of being cast.
    """
    import boto3

    client: object = _client_of(session or boto3, region)
    if not isinstance(client, _EC2Client):
        raise TypeError(f"boto3 ec2 client is not an EC2 client: {type(client)!r}")
    return client


@runtime_checkable
class _ClientFactory(Protocol):
    """What ``boto3.client(...)`` needs: the boto3 module or a session."""

    def client(self, service_name: str, region_name: str) -> object: ...


def _client_of(factory: object, region: str) -> object:
    """``factory.client("ec2", region_name=region)``, typed as ``object``.

    boto3 declares neither the session's factory nor the client's type, so the
    call is made through the checked shape above and the result stays ``object``
    until :func:`_ec2_client` checks it.
    """
    if not isinstance(factory, _ClientFactory):
        raise TypeError(f"not a boto3 session or module: {type(factory)!r}")
    client: object = factory.client("ec2", region_name=region)
    return client


def _as_dict(value: object) -> dict[str, object]:
    """``value`` when it is a dictionary with string keys, else an empty one."""
    if not isinstance(value, dict):
        return {}
    described: dict[str, object] = {}
    # boto3 hands back an untyped dict; its keys are the string keys of the reply.
    for key, item in value.items():  # pyright: ignore[reportUnknownVariableType]
        described[str(key)] = item  # pyright: ignore[reportUnknownArgumentType] - the value of a reply key is untyped (a code, a message)
    return described


_EMPTY_TEXT = ""


def _text(value: object) -> str:
    """``value`` when it is a string, else ``""``."""
    return value if isinstance(value, str) else _EMPTY_TEXT


# RunInstances error codes that mean "this combination is out of capacity, try
# another". Anything else is a hard error.
CAPACITY_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        "InsufficientInstanceCapacity",
        "InsufficientHostCapacity",
        "SpotMaxPriceTooLow",  # spot-specific; AWS returns this when
                                # the AZ's spot price exceeds bid
        "Unsupported",          # instance type not offered in AZ
        "InvalidAvailabilityZone",
    }
)

# Error codes for an account-wide spot quota. Kept out of CAPACITY_ERROR_CODES
# because rotation cannot clear them: every other combination would fail too.
QUOTA_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        "MaxSpotInstanceCountExceeded",
        "SpotInstanceRequestLimitExceeded",
        "MaxSpotFleetRequestCountExceeded",
    }
)

CAPACITY_EXIT_CODE: Final[int] = 64

# CLI ``launch`` exit code for a quota error.
QUOTA_EXIT_CODE: Final[int] = 65

# Exit code of the ``relaunch-decision`` CLI for "hold" without ``--json``
# (0 = relaunch).
#
# Prefer ``--json``. "Hold" is the ordinary answer, and as a non-zero exit it
# is fatal under ``set -e`` in ``VAR="$(cmd)"``, for example inside an EXIT trap
# that has yet to terminate the instance. Existing callers test for this code,
# so it must not change.
NO_RELAUNCH_EXIT_CODE: Final[int] = 75

# ── Spot-reclaim classification ──────────────────────────────────────────────
# AWS sets the instance's ``StateReason.Code`` to one of these when it reclaims
# a spot. ``StateTransitionReason`` never contains these codes.
SPOT_RECLAIM_REASON_CODES: Final[frozenset[str]] = frozenset(
    {"Server.SpotInstanceTermination", "Server.InsufficientInstanceCapacity"}
)
# ``Status.Code`` values of the Spot Instance Request that mean AWS reclaimed
# the instance for capacity or price. The most authoritative signal.
SPOT_RECLAIM_SIR_STATUS_CODES: Final[frozenset[str]] = frozenset(
    {
        "instance-terminated-no-capacity",
        "instance-terminated-by-price",
        "instance-terminated-capacity-oversubscribed",
        "instance-stopped-no-capacity",
        "instance-stopped-by-price",
        "instance-stopped-capacity-oversubscribed",
        "marked-for-termination",
    }
)
# An instance in one of these states with "Service initiated" in its
# StateTransitionReason was torn down by AWS. After a crash inside the instance
# it stays ``running`` until the dispatcher terminates it.
_RECLAIM_TRANSITION_STATES: Final[frozenset[str]] = frozenset({"shutting-down", "terminated"})
_RECLAIM_TRANSITION_MARKER: Final[str] = "Service initiated"


class SpotLaunchError(Exception):
    """RunInstances failed for a reason other than capacity."""


class SpotCapacityExhausted(SpotLaunchError):
    """Every (instance_type, subnet) combination returned a capacity error."""


class SpotQuotaExceededError(SpotLaunchError):
    """RunInstances returned an account-wide spot quota error.

    Raised on the first such error, without rotation, because every other
    combination draws on the same quota (:data:`QUOTA_ERROR_CODES`). Not a
    subclass of :class:`SpotCapacityExhausted`: only a quota needs an operator.
    """


class IdempotencyConflict(SpotLaunchError):
    """RunInstances refused a ``ClientToken`` already used with other parameters.

    The token already launched an instance, so this is never a reason to launch
    another one. :func:`launch_self_starting` looks that instance up.
    """


# ── Idempotent, self-starting launch ─────────────────────────────────────────
#
# Launching and then sending a command over SSM are two steps, and a caller
# killed between them leaves a box without a job. A self-starting box gets its
# job in user-data (``krepis.spot_bootstrap.render_self_starting_user_data``),
# and EC2's ``ClientToken`` makes the one remaining step safe to replay.

#: RunInstances error code for a reused ClientToken with different parameters.
IDEMPOTENT_MISMATCH_CODE: Final[str] = "IdempotentParameterMismatch"

#: EC2 caps a ClientToken at 64 ASCII characters.
CLIENT_TOKEN_MAX_LEN: Final[int] = 64

#: EC2's user-data limit, in raw bytes before the base64 encoding boto3 adds.
USER_DATA_MAX_BYTES: Final[int] = 16 * 1024

#: Launch provenance tags. The values are a contract: consumers count launches
#: by these strings (pinned in ``tests/test_ec2_spot_self_starting.py``).
LAUNCH_MARKET_TAG: Final[str] = "LaunchMarket"
LAUNCH_REASON_TAG: Final[str] = "LaunchReason"
REASON_SPOT_OK: Final[str] = "spot_ok"
REASON_CAPACITY: Final[str] = "capacity_exhausted"
REASON_QUOTA: Final[str] = "quota_exceeded"
REASON_FORCED: Final[str] = "force_on_demand"

#: Filter values per DescribeInstances call when probing by client token. One
#: launch can have more than a hundred tokens.
_PROBE_CHUNK = 50


def _check_user_data(user_data: str | None) -> None:
    if user_data is None:
        return
    if not user_data.strip():
        raise ValueError("user_data must be non-empty when given")
    size = len(user_data.encode("utf-8"))
    if size > USER_DATA_MAX_BYTES:
        raise ValueError(
            f"user_data is {size} bytes; EC2 accepts at most "
            f"{USER_DATA_MAX_BYTES}. Have the user-data fetch the job script "
            "(from the box's git checkout or S3) instead of inlining it."
        )


def client_token(
    idempotency_key: str, *, spot: bool, instance_type: str, subnet_id: str
) -> str:
    """The RunInstances ``ClientToken`` for one launch attempt.

    Deterministic in all four inputs. The attempt's parameters are part of it
    because EC2 rejects a token reused with different parameters. Raises
    ``ValueError`` on an empty key.
    """
    if not idempotency_key:
        raise ValueError("idempotency_key must be non-empty")
    market = "spot" if spot else "on-demand"
    digest = hashlib.sha256(
        f"{idempotency_key}|{market}|{instance_type}|{subnet_id}".encode("utf-8")
    ).hexdigest()
    # 7 + 48 = 55 characters: inside CLIENT_TOKEN_MAX_LEN, pure ASCII.
    return f"krepis-{digest[:48]}"


def _all_tokens(
    idempotency_key: str, instance_types: Sequence[str], subnets: Sequence[str]
) -> dict[str, str]:
    """``{token: market}`` for every attempt a self-starting launch can make."""
    return {
        client_token(
            idempotency_key, spot=spot, instance_type=itype, subnet_id=subnet
        ): ("spot" if spot else "on-demand")
        for spot in (True, False)
        for itype in instance_types
        for subnet in subnets
    }


def find_by_idempotency_key(
    idempotency_key: str,
    instance_types: Sequence[str],
    subnets: Sequence[str],
    *,
    region: str = "us-east-1",
    session: boto3.Session | None = None,
) -> tuple[str, str] | None:
    """``(instance_id, market)`` of the instance launched with this key, or ``None``.

    Needed on top of the per-attempt ``ClientToken``: capacity may have come
    back in a pool that refused the first call, so a replay can succeed on an
    attempt with a different token. A terminated instance counts, because the
    key already had its launch.

    Raises whatever DescribeInstances raises: a failed probe is not "no
    instance".
    """
    tokens = _all_tokens(idempotency_key, instance_types, subnets)
    ec2 = _ec2_client(session, region)
    ordered = sorted(tokens)
    for start in range(0, len(ordered), _PROBE_CHUNK):
        chunk = ordered[start : start + _PROBE_CHUNK]
        next_token: str | None = None
        while True:
            call: _DescribeInstancesKwargs = {
                "Filters": [{"Name": "client-token", "Values": chunk}]
            }
            if next_token:
                call["NextToken"] = next_token
            resp = ec2.describe_instances(**call)
            for reservation in resp.get("Reservations", []):
                for inst in reservation.get("Instances", []):
                    iid = inst.get("InstanceId")
                    if not iid:
                        continue
                    market = tokens.get(inst.get("ClientToken", ""))
                    if market is None:
                        tags = _instance_tags(inst)
                        market = tags.get(LAUNCH_MARKET_TAG, "unknown")
                    return iid, market
            next_token = resp.get("NextToken")
            if not next_token:
                break
    return None


def _instance_tags(inst: _InstanceDict) -> dict[str, str]:
    """``{Key: Value}`` of an instance's tags, skipping entries without either."""
    tags: dict[str, str] = {}
    for tag in inst.get("Tags") or []:
        key = tag.get("Key")
        if key is None:
            continue
        tags[key] = tag.get("Value", "")
    return tags


@dataclass(frozen=True)
class SelfStartingLaunch:
    """What :func:`launch_self_starting` did.

    ``replayed`` is True when the key had already launched this instance.
    ``probe_degraded`` is True when the lookup by key failed and only the
    per-attempt ClientTokens protect against a second launch.
    """

    instance_id: str
    market: str
    replayed: bool
    probe_degraded: bool


def launch_self_starting(
    instance_types: Sequence[str],
    subnets: Sequence[str],
    *,
    idempotency_key: str,
    user_data: str,
    image_id: str,
    key_name: str,
    security_group_ids: Sequence[str],
    iam_instance_profile: str,
    tag_name: str,
    volume_size_gb: int = 30,
    extra_tags: dict[str, str] | None = None,
    force_on_demand: bool = False,
    region: str = "us-east-1",
    session: boto3.Session | None = None,
) -> SelfStartingLaunch:
    """Launch a box that runs its own job from user-data, safe to replay.

    ``idempotency_key`` identifies the job, for example the request id of a
    Lambda invocation, which its async retries share. In order:

    1. If the key already launched a box, return it (``replayed=True``).
    2. Spot, rotating types x subnets, each attempt with its own ClientToken.
    3. On capacity exhaustion or a spot quota, on-demand over the same
       rotation. A quota also sends an operator alert. ``force_on_demand``
       starts here.
    4. On :class:`IdempotencyConflict`, return the box the token launched; raise
       when it cannot be found.

    ``user_data`` is readable through ``DescribeInstanceAttribute``, so it must
    carry references, never secrets.

    ``session`` is the boto3 session for every EC2 call here; ``None`` uses the
    default session. To launch as another identity, pass a session: the default
    one keeps the first credentials it resolved and ignores a later change of
    ``os.environ``.

    Raises :class:`SpotLaunchError` (or a subclass) when spot and on-demand are
    both exhausted or on any other RunInstances error, and ``ValueError`` on
    empty or oversized input.
    """
    if not idempotency_key:
        raise ValueError("idempotency_key must be non-empty")
    if not tag_name:
        raise ValueError("tag_name must be non-empty")
    if not user_data:
        raise ValueError("user_data must be non-empty")
    _check_user_data(user_data)

    probe_degraded = False
    try:
        found = find_by_idempotency_key(
            idempotency_key, instance_types, subnets, region=region, session=session
        )
    except Exception as exc:  # noqa: BLE001 - recorded on the result + logged; tokens still hold
        # A replay that reaches the same attempt still gets the same box from
        # its ClientToken; only the cross-attempt case is unprotected.
        logger.error(
            "ec2_spot: idempotency probe for %s failed (%s: %s) — launching "
            "with per-attempt ClientTokens only",
            tag_name,
            type(exc).__name__,
            exc,
        )
        probe_degraded = True
        found = None
    if found is not None:
        iid, market = found
        logger.warning(
            "ec2_spot: idempotency key already launched %s (%s) for %s — "
            "returning it, launching nothing",
            iid,
            market,
            tag_name,
        )
        return SelfStartingLaunch(iid, market, True, probe_degraded)

    def attempt(spot: bool, reason: str) -> str:
        tags = dict(extra_tags or {})
        # Library keys win on collision: they are facts about the launch.
        tags[LAUNCH_MARKET_TAG] = "spot" if spot else "on-demand"
        tags[LAUNCH_REASON_TAG] = reason
        return launch(
            list(instance_types),
            list(subnets),
            image_id=image_id,
            key_name=key_name,
            security_group_ids=list(security_group_ids),
            iam_instance_profile=iam_instance_profile,
            spot=spot,
            volume_size_gb=volume_size_gb,
            shutdown_behavior="terminate",
            tag_name=tag_name,
            extra_tags=tags,
            region=region,
            user_data=user_data,
            idempotency_key=idempotency_key,
            session=session,
        )

    try:
        if force_on_demand:
            logger.warning("ec2_spot: force_on_demand set — launching ON-DEMAND directly")
            return SelfStartingLaunch(
                attempt(False, REASON_FORCED), "on-demand", False, probe_degraded
            )
        try:
            return SelfStartingLaunch(
                attempt(True, REASON_SPOT_OK), "spot", False, probe_degraded
            )
        except SpotCapacityExhausted:
            logger.warning(
                "ec2_spot: spot capacity exhausted for %s — relaunching ON-DEMAND",
                tag_name,
            )
            return SelfStartingLaunch(
                attempt(False, REASON_CAPACITY), "on-demand", False, probe_degraded
            )
        except SpotQuotaExceededError as exc:
            logger.warning(
                "ec2_spot: spot quota exceeded (%s) — relaunching ON-DEMAND", exc
            )
            _page_quota(tag_name, region, exc)
            return SelfStartingLaunch(
                attempt(False, REASON_QUOTA), "on-demand", False, probe_degraded
            )
    except IdempotencyConflict:
        found = find_by_idempotency_key(
            idempotency_key, instance_types, subnets, region=region, session=session
        )
        if found is None:
            raise
        iid, market = found
        logger.warning(
            "ec2_spot: ClientToken conflict resolved to the key's existing "
            "instance %s (%s) — launching nothing",
            iid,
            market,
        )
        return SelfStartingLaunch(iid, market, True, probe_degraded)


def _page_quota(tag_name: str, region: str, exc: Exception) -> None:
    """Alert an operator: a quota clears only when someone requests an increase."""
    from krepis import alerts

    alerts.publish(
        f"EC2 spot quota exceeded for {tag_name!r} in {region} — "
        f"falling back to on-demand: {exc}",
        severity="warning",
        source="krepis.ec2_spot.launch_self_starting",
        dedup_key=f"spot-quota-exceeded-{region}",
    )


def _build_run_instances_kwargs(
    *,
    image_id: str,
    instance_type: str,
    key_name: str,
    security_group_ids: list[str],
    subnet_id: str,
    iam_instance_profile: str,
    spot: bool,
    volume_size_gb: int,
    volume_type: str,
    shutdown_behavior: str,
    tag_name: str | None,
    extra_tags: dict[str, str] | None = None,
    user_data: str | None = None,
    client_token: str | None = None,
) -> _RunInstancesKwargs:
    kwargs: _RunInstancesKwargs = {
        "ImageId": image_id,
        "InstanceType": instance_type,
        "KeyName": key_name,
        "SecurityGroupIds": security_group_ids,
        "SubnetId": subnet_id,
        "IamInstanceProfile": {"Name": iam_instance_profile},
        "MinCount": 1,
        "MaxCount": 1,
        "InstanceInitiatedShutdownBehavior": shutdown_behavior,
        "BlockDeviceMappings": [
            {
                "DeviceName": "/dev/xvda",
                "Ebs": {"VolumeSize": volume_size_gb, "VolumeType": volume_type},
            }
        ],
    }
    if spot:
        kwargs["InstanceMarketOptions"] = {
            "MarketType": "spot",
            "SpotOptions": {
                "SpotInstanceType": "one-time",
                "InstanceInterruptionBehavior": "terminate",
            },
        }
    # Tags go in the RunInstances call, not in a later create_tags, so the box
    # is never visible untagged to deduplication or cleanup. AWS applies the
    # last of two equal keys, so extra_tags wins over Name.
    tags: list[_TagDict] = []
    if tag_name:
        tags.append({"Key": "Name", "Value": tag_name})
    if extra_tags:
        tags.extend({"Key": k, "Value": v} for k, v in extra_tags.items())
    if tags:
        # The volume needs its own entry, otherwise it stays out of cost
        # allocation by tag.
        kwargs["TagSpecifications"] = [
            {
                "ResourceType": "instance",
                "Tags": tags,
            },
            {
                "ResourceType": "volume",
                "Tags": tags,
            },
        ]
    if user_data is not None:
        # boto3 base64-encodes UserData itself; pass it raw.
        kwargs["UserData"] = user_data
    if client_token is not None:
        kwargs["ClientToken"] = client_token
    return kwargs


def launch(
    instance_types: Sequence[str],
    subnets: Sequence[str],
    *,
    image_id: str,
    key_name: str,
    security_group_ids: Sequence[str],
    iam_instance_profile: str,
    spot: bool = True,
    volume_size_gb: int = 30,
    volume_type: str = "gp3",
    shutdown_behavior: str = "terminate",
    tag_name: str | None = None,
    extra_tags: dict[str, str] | None = None,
    region: str = "us-east-1",
    user_data: str | None = None,
    idempotency_key: str | None = None,
    session: boto3.Session | None = None,
) -> str:
    """Launch a spot, rotating across instance_types × subnets on capacity error.

    Args:
        extra_tags: additional ``{key: value}`` tags for the instance and its
            volume, set in the RunInstances call itself.
        user_data: script the instance runs at first boot (cloud-init). At
            most :data:`USER_DATA_MAX_BYTES` raw bytes. Readable by anyone
            holding ``ec2:DescribeInstanceAttribute`` — never put a secret in
            it; pass references (SSM parameter names, S3 keys) instead.
        idempotency_key: makes a retry with the same key safe. Each attempt
            carries a ``ClientToken`` from :func:`client_token`, so it returns
            the instance an earlier attempt created. A caller that also
            rotates markets should use :func:`launch_self_starting`.
        session: boto3 session the RunInstances calls are made with; ``None``
            uses boto3's default session (see :func:`launch_self_starting`).

    Returns:
        Instance ID of the first successful launch.

    Raises:
        SpotCapacityExhausted: every (type, subnet) combination returned
            a capacity error.
        SpotQuotaExceededError: the account-wide spot quota is reached.
        IdempotencyConflict: this attempt's token was already used with
            different parameters.
        SpotLaunchError: any other RunInstances error; not retried.
        ValueError: empty instance_types or subnets, or oversized user_data.
    """
    if not instance_types:
        raise ValueError("instance_types must be non-empty")
    if not subnets:
        raise ValueError("subnets must be non-empty")
    _check_user_data(user_data)

    ec2 = _ec2_client(session, region)
    sg_ids = list(security_group_ids)

    capacity_attempts: list[str] = []
    for instance_type in instance_types:
        for subnet_id in subnets:
            kwargs = _build_run_instances_kwargs(
                image_id=image_id,
                instance_type=instance_type,
                key_name=key_name,
                security_group_ids=sg_ids,
                subnet_id=subnet_id,
                iam_instance_profile=iam_instance_profile,
                spot=spot,
                volume_size_gb=volume_size_gb,
                volume_type=volume_type,
                shutdown_behavior=shutdown_behavior,
                tag_name=tag_name,
                extra_tags=extra_tags,
                user_data=user_data,
                client_token=(
                    client_token(
                        idempotency_key,
                        spot=spot,
                        instance_type=instance_type,
                        subnet_id=subnet_id,
                    )
                    if idempotency_key is not None
                    else None
                ),
            )
            try:
                resp = ec2.run_instances(**kwargs)
            except ClientError as exc:
                # ``response`` is boto3's untyped dict; what is read here is
                # ``{"Error": {"Code": ..., "Message": ...}}``.
                response: _ClientErrorResponse = exc.response
                err = _as_dict(response.get("Error", {}))
                code = _text(err.get("Code", "UnknownError"))
                msg = _text(err.get("Message", str(exc)))
                if code in QUOTA_ERROR_CODES:
                    logger.warning(
                        "ec2_spot: %s (account-wide spot quota) for %s@%s — "
                        "not rotating, caller should fall back to on-demand",
                        code,
                        instance_type,
                        subnet_id,
                    )
                    print(
                        f"ec2_spot: {code} (spot quota exceeded) for "
                        f"{instance_type}@{subnet_id} — not rotating",
                        file=sys.stderr,
                    )
                    raise SpotQuotaExceededError(
                        f"RunInstances failed with account-wide spot quota "
                        f"error {code} ({instance_type}@{subnet_id}): {msg}"
                    ) from exc
                if code in CAPACITY_ERROR_CODES:
                    capacity_attempts.append(f"{instance_type}@{subnet_id}: {code}")
                    logger.warning(
                        "ec2_spot: %s in %s for %s — rotating",
                        code,
                        subnet_id,
                        instance_type,
                    )
                    print(
                        f"ec2_spot: {code} for {instance_type}@{subnet_id} — rotating",
                        file=sys.stderr,
                    )
                    continue
                if code == IDEMPOTENT_MISMATCH_CODE:
                    raise IdempotencyConflict(
                        f"RunInstances refused a reused ClientToken with "
                        f"different parameters ({instance_type}@{subnet_id}): "
                        f"{msg}"
                    ) from exc
                raise SpotLaunchError(
                    f"RunInstances failed with non-capacity error "
                    f"{code} ({instance_type}@{subnet_id}): {msg}"
                ) from exc

            instances = resp.get("Instances") or []
            if not instances:
                raise SpotLaunchError(
                    f"RunInstances returned no instance for "
                    f"{instance_type}@{subnet_id}"
                )
            instance_id = instances[0].get("InstanceId")
            if not instance_id:
                raise SpotLaunchError(
                    f"RunInstances returned no instance id for "
                    f"{instance_type}@{subnet_id}"
                )
            logger.info(
                "ec2_spot: launched %s as %s in %s",
                instance_type,
                instance_id,
                subnet_id,
            )
            print(
                f"ec2_spot: launched {instance_type} as {instance_id} in {subnet_id}",
                file=sys.stderr,
            )
            return instance_id

    raise SpotCapacityExhausted(
        f"every (instance_type, subnet) combination returned a capacity error "
        f"({len(capacity_attempts)} attempts): "
        + "; ".join(capacity_attempts)
    )


def classify_termination(
    instance_id: str,
    *,
    region: str = "us-east-1",
    session: boto3.Session | None = None,
) -> dict[str, str]:
    """Classify why a (spot) instance is terminating/terminated.

    Returns a dict with keys ``classification`` (``"reclaim"`` | ``"other"`` |
    ``"unknown"``), ``state``, ``reason_code``, ``transition_reason``.

    ``"reclaim"`` means AWS took the spot back: relaunch. ``"other"`` is any
    other cause (crash, OOM, timeout, shutdown): do not retry blindly.
    ``"unknown"`` means neither the instance nor its spot request could be
    read.

    It is a reclaim if any of these holds, most authoritative first:

    1. the Spot Instance Request's ``Status.Code`` (``sir_code`` in the
       result) is one of :data:`SPOT_RECLAIM_SIR_STATUS_CODES`;
    2. the instance's ``StateReason.Code`` (``reason_code``) is one of
       :data:`SPOT_RECLAIM_REASON_CODES`;
    3. the instance is shutting-down/terminated with a "Service initiated"
       ``StateTransitionReason``.
    """
    ec2 = _ec2_client(session, region)
    result = {
        "classification": "unknown",
        "state": "",
        "reason_code": "",
        "transition_reason": "",
        "sir_code": "",
    }

    # 1. The Spot Instance Request, which stays queryable after the instance is
    #    gone. On-demand instances have none; on an error, use the checks below.
    try:
        sir = ec2.describe_spot_instance_requests(
            Filters=[{"Name": "instance-id", "Values": [instance_id]}]
        )
        reqs = sir.get("SpotInstanceRequests") or []
        if reqs:
            result["sir_code"] = (reqs[0].get("Status") or {}).get("Code", "") or ""
    except ClientError as exc:
        logger.warning(
            "ec2_spot: describe-spot-instance-requests failed for %s: %s",
            instance_id,
            exc,
        )

    # 2/3. Instance State + StateReason.Code + StateTransitionReason.
    described = False
    try:
        resp = ec2.describe_instances(InstanceIds=[instance_id])
        reservations = resp.get("Reservations") or []
        instances = reservations[0].get("Instances") if reservations else None
        if instances:
            described = True
            inst = instances[0]
            result["state"] = (inst.get("State") or {}).get("Name", "") or ""
            result["reason_code"] = (inst.get("StateReason") or {}).get("Code", "") or ""
            result["transition_reason"] = inst.get("StateTransitionReason", "") or ""
    except ClientError as exc:
        logger.warning(
            "ec2_spot: describe-instances failed for %s: %s", instance_id, exc
        )

    if not result["sir_code"] and not described:
        return result  # classification stays "unknown"

    is_reclaim = (
        result["sir_code"] in SPOT_RECLAIM_SIR_STATUS_CODES
        or any(c in result["reason_code"] for c in SPOT_RECLAIM_REASON_CODES)
        or (
            result["state"] in _RECLAIM_TRANSITION_STATES
            and _RECLAIM_TRANSITION_MARKER in result["transition_reason"]
        )
    )
    result["classification"] = "reclaim" if is_reclaim else "other"
    return result


# ── Bounded relaunch decision ────────────────────────────────────────────────
DEFAULT_MAX_SPOT_ATTEMPTS: Final[int] = 2  # one relaunch

# Step Functions executionTimeout (seconds) per state, for the
# ``sf_execution_timeout`` guard of :func:`relaunch_decision`.
SF_EXECUTION_TIMEOUTS: Final[dict[str, int]] = {
    "DataPhase1": 5400,
    "MorningEnrich": 5400,
    "RAGIngestion": 3600,
}


def relaunch_decision(
    *,
    classification: str,
    attempt: int,
    max_attempts: int = DEFAULT_MAX_SPOT_ATTEMPTS,
    sf_execution_timeout: int | None = None,
    per_attempt_seconds: int | None = None,
) -> dict[str, object]:
    """Decide whether a launcher should relaunch on a fresh spot.

    Makes no AWS calls. Arguments:

    * ``classification``: the verdict from :func:`classify_termination`. Only
      ``"reclaim"`` is retryable.
    * ``attempt``: 1-based number of the attempt that just finished.
    * ``max_attempts``: total attempts allowed, including the first.
    * ``sf_execution_timeout`` / ``per_attempt_seconds``: when both are given,
      refuse a relaunch unless ``(attempt + 1) * per_attempt_seconds`` fits the
      timeout of the surrounding Step Functions state.

    Returns a dict with:

    * ``relaunch`` (bool) — True iff the launcher should exec a fresh spot.
    * ``reason`` (str) — short machine-readable cause for logging/metrics.
    * ``attempts_remaining`` (int) — attempts left AFTER this one.
    * ``next_attempt`` (int) — the attempt number the relaunch would be.
    """
    attempts_remaining = max(0, max_attempts - attempt)
    next_attempt = attempt + 1

    if classification != "reclaim":
        return {
            "relaunch": False,
            "reason": f"not-reclaim:{classification or 'empty'}",
            "attempts_remaining": attempts_remaining,
            "next_attempt": next_attempt,
        }
    if attempts_remaining <= 0:
        return {
            "relaunch": False,
            "reason": f"budget-exhausted:{attempt}/{max_attempts}",
            "attempts_remaining": 0,
            "next_attempt": next_attempt,
        }
    if sf_execution_timeout is not None and per_attempt_seconds is not None:
        projected = next_attempt * per_attempt_seconds
        if projected > sf_execution_timeout:
            return {
                "relaunch": False,
                "reason": (
                    f"sf-budget-exceeded:{projected}s>{sf_execution_timeout}s "
                    f"(per_attempt={per_attempt_seconds}s next_attempt={next_attempt})"
                ),
                "attempts_remaining": attempts_remaining,
                "next_attempt": next_attempt,
            }
    return {
        "relaunch": True,
        "reason": "reclaim",
        "attempts_remaining": attempts_remaining,
        "next_attempt": next_attempt,
    }


def _split_csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_extra_tags(pairs: list[str] | None) -> dict[str, str] | None:
    """Parse repeated ``--extra-tag KEY=VALUE`` CLI args into a dict."""
    if not pairs:
        return None
    tags: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"--extra-tag must be KEY=VALUE, got: {pair!r}")
        tags[key] = value
    return tags


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m krepis.ec2_spot",
        description=(
            "Launch an EC2 spot with capacity-resilient rotation across "
            "instance types and subnets. The institutional replacement for "
            "the hardcoded single-subnet + single-instance-type pattern "
            "mirrored across the alpha-engine fleet's spot launchers."
        ),
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    launch_p = subparsers.add_parser(
        "launch",
        help="Launch a spot with rotating (type, subnet) combinations.",
    )
    launch_p.add_argument(
        "--types",
        required=True,
        help=(
            "Comma-separated instance types to try in order "
            "(e.g., 'c5.large,m5.large,c6i.large'). First success wins."
        ),
    )
    launch_p.add_argument(
        "--subnets",
        required=True,
        help=(
            "Comma-separated subnet IDs to try in order. Each is an AZ "
            "(default-VPC subnets in us-east-1 span 1a-1f)."
        ),
    )
    launch_p.add_argument("--image-id", required=True, help="AMI ID.")
    launch_p.add_argument("--key-name", required=True, help="EC2 key pair name.")
    launch_p.add_argument(
        "--security-group",
        required=True,
        action="append",
        help=(
            "Security group ID. Pass multiple times for >1 SG: "
            "--security-group sg-A --security-group sg-B"
        ),
    )
    launch_p.add_argument(
        "--iam-profile",
        required=True,
        help="IAM instance profile NAME (not ARN).",
    )
    launch_p.add_argument(
        "--no-spot",
        action="store_true",
        help="Launch on-demand instead of spot.",
    )
    launch_p.add_argument(
        "--volume-size",
        type=int,
        default=30,
        help="Root EBS volume size in GB (default: 30).",
    )
    launch_p.add_argument(
        "--volume-type",
        default="gp3",
        help="Root EBS volume type (default: gp3).",
    )
    launch_p.add_argument(
        "--shutdown-behavior",
        default="terminate",
        choices=("terminate", "stop"),
        help="Instance-initiated shutdown behavior (default: terminate).",
    )
    launch_p.add_argument(
        "--name",
        default=None,
        help="Name tag applied to the launched instance.",
    )
    launch_p.add_argument(
        "--extra-tag",
        dest="extra_tags",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Additional instance tag, KEY=VALUE. Pass multiple times for "
            ">1 tag: --extra-tag repo=foo --extra-tag sha=abc123. Rides the "
            "same RunInstances TagSpecifications entry as --name, so it is "
            "atomic with launch (no post-launch create_tags race)."
        ),
    )
    launch_p.add_argument(
        "--region",
        default=os.environ.get("AWS_REGION", "us-east-1"),
        help="AWS region (default: $AWS_REGION or us-east-1).",
    )

    classify_p = subparsers.add_parser(
        "classify-termination",
        help=(
            "Classify why a (spot) instance terminated: reclaim | other | "
            "unknown. Prints TAB-separated 'classification<TAB>state<TAB>"
            "reason_code<TAB>transition_reason' on stdout for bash callers."
        ),
    )
    classify_p.add_argument("--instance-id", required=True, help="EC2 instance ID.")
    classify_p.add_argument(
        "--region",
        default=os.environ.get("AWS_REGION", "us-east-1"),
        help="AWS region (default: $AWS_REGION or us-east-1).",
    )

    decide_p = subparsers.add_parser(
        "relaunch-decision",
        help=(
            "Classify a terminated spot AND decide whether the launcher should "
            "relaunch a fresh spot (bounded by --max-attempts, optionally gated "
            "on the outer SF executionTimeout). PREFER --json: the verdict is a "
            "field and the exit status means only whether the CLI could answer. "
            "Without --json the legacy contract applies — exits 0 = RELAUNCH, "
            f"{NO_RELAUNCH_EXIT_CODE} = DO NOT relaunch, printing "
            "'relaunch|hold<TAB>reason<TAB>classification<TAB>attempts_remaining' "
            "— which makes the ordinary 'hold' answer fatal under `set -e`."
        ),
    )
    decide_p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help=(
            "Emit the decision as a JSON object and exit 0 whenever a decision "
            "was reached, INCLUDING 'hold'. Fields: relaunch (bool), verdict "
            "('relaunch'|'hold'), reason, classification, attempts_remaining. "
            "A non-zero exit then means the CLI could not answer at all (bad "
            "input, AWS error) — never a verdict. Recommended for all callers."
        ),
    )
    decide_p.add_argument("--instance-id", required=True, help="EC2 instance ID.")
    decide_p.add_argument(
        "--region",
        default=os.environ.get("AWS_REGION", "us-east-1"),
        help="AWS region (default: $AWS_REGION or us-east-1).",
    )
    decide_p.add_argument(
        "--attempt",
        type=int,
        required=True,
        help="1-based number of the attempt that just finished (first run = 1).",
    )
    decide_p.add_argument(
        "--max-attempts",
        type=int,
        default=int(os.environ.get("MAX_SPOT_ATTEMPTS", DEFAULT_MAX_SPOT_ATTEMPTS)),
        help=(
            "Total attempts allowed incl. the first "
            f"(default $MAX_SPOT_ATTEMPTS or {DEFAULT_MAX_SPOT_ATTEMPTS})."
        ),
    )
    decide_p.add_argument(
        "--sf-execution-timeout",
        type=int,
        default=None,
        help=(
            "Outer Step-Functions executionTimeout (s) this launcher runs under. "
            "When given with --per-attempt-seconds, refuses a relaunch the SF "
            "budget cannot absorb (MAX_SPOT_ATTEMPTS ↔ SF-timeout coupling guard)."
        ),
    )
    decide_p.add_argument(
        "--per-attempt-seconds",
        type=int,
        default=None,
        help="Worst-case wall time (s) of one attempt incl. boot; pairs with --sf-execution-timeout.",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)

    if args.cmd == "relaunch-decision":
        classified = classify_termination(args.instance_id, region=args.region)
        decision = relaunch_decision(
            classification=classified["classification"],
            attempt=args.attempt,
            max_attempts=args.max_attempts,
            sf_execution_timeout=args.sf_execution_timeout,
            per_attempt_seconds=args.per_attempt_seconds,
        )
        verdict = "relaunch" if decision["relaunch"] else "hold"

        if args.as_json:
            # Reaching a decision is a success whatever the decision is; see
            # NO_RELAUNCH_EXIT_CODE.
            print(
                json.dumps(
                    {
                        "relaunch": bool(decision["relaunch"]),
                        "verdict": verdict,
                        "reason": str(decision["reason"]),
                        "classification": classified["classification"],
                        "attempts_remaining": decision["attempts_remaining"],
                    },
                    sort_keys=True,
                )
            )
            return 0

        # Callers test for exit code 75; keep output and codes as they are.
        print(
            "\t".join(
                (
                    verdict,
                    str(decision["reason"]),
                    classified["classification"],
                    str(decision["attempts_remaining"]),
                )
            )
        )
        return 0 if decision["relaunch"] else NO_RELAUNCH_EXIT_CODE

    if args.cmd == "classify-termination":
        result = classify_termination(args.instance_id, region=args.region)
        # TAB-separated, fixed field order — bash:
        #   IFS=$'\t' read -r verdict state rcode treason sir < <(python -m ... )
        print(
            "\t".join(
                (
                    result["classification"],
                    result["state"],
                    result["reason_code"],
                    result["transition_reason"],
                    result["sir_code"],
                )
            )
        )
        return 0

    try:
        extra_tags = _parse_extra_tags(getattr(args, "extra_tags", None))
    except ValueError as exc:
        print(f"ec2_spot: bad input: {exc}", file=sys.stderr)
        return 2

    try:
        instance_id = launch(
            instance_types=_split_csv(args.types),
            subnets=_split_csv(args.subnets),
            image_id=args.image_id,
            key_name=args.key_name,
            security_group_ids=args.security_group,
            iam_instance_profile=args.iam_profile,
            spot=not args.no_spot,
            volume_size_gb=args.volume_size,
            volume_type=args.volume_type,
            shutdown_behavior=args.shutdown_behavior,
            tag_name=args.name,
            extra_tags=extra_tags,
            region=args.region,
        )
    except SpotCapacityExhausted as exc:
        print(f"ec2_spot: capacity exhausted: {exc}", file=sys.stderr)
        return CAPACITY_EXIT_CODE
    except SpotQuotaExceededError as exc:
        print(f"ec2_spot: spot quota exceeded: {exc}", file=sys.stderr)
        return QUOTA_EXIT_CODE
    except SpotLaunchError as exc:
        print(f"ec2_spot: launch failed: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"ec2_spot: bad input: {exc}", file=sys.stderr)
        return 2

    # InstanceId on stdout — bash callers capture this via $(...)
    print(instance_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
