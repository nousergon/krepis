"""One litellm key for each consumer of an nginx edge, kept as the edge's config says.

litellm takes a key that its caller chose, if it starts with ``sk-``. A consumer's key is
``sk-`` and its edge token, so there is no second secret to store or to rotate. litellm keeps
the key's hash and enforces what the key may do: its limit, its models, and LLM routes only.

``krepis.edge_secrets`` decides when each step runs, and names a failure: any answer that is
not the expected one raises here. Never print such an exception.
"""

from __future__ import annotations

import hashlib
import http.client
import json
from typing import Annotated, Literal, Protocol, cast
from urllib.parse import urlencode, urlsplit

from pydantic import AfterValidator, Field, StringConstraints, model_validator

from krepis.agent_slot.settings import StrictModel
from krepis.strict_config import Filled

#: The metadata entry, naming the consumer, of every key made here. No other key is renamed or blocked.
MARKER = "krepis_edge_consumer"
#: litellm refuses a shorter one.
SHORTEST_KEY = 16

Json = dict[str, object]
Dollars = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
Period = Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]*(s|m|h|d|w|mo)$")]
#: litellm reads an empty list as every model, so it is not a value here.
Models = Annotated[tuple[Annotated[str, StringConstraints(min_length=1)], ...], Field(min_length=1)]


def port_named(url: str) -> str:
    if not urlsplit(url).port:  # raises above 65535
        raise ValueError("the address needs a port")
    return url


class Limits(StrictModel):
    """What a consumer's key may do. What is left out is not limited."""

    max_budget: Annotated[Dollars | None, Filled] = Field(
        default=None, description="US dollars in each budget_duration; without one, for as long as the key exists.")
    budget_duration: Annotated[Period | None, Filled] = None
    models: Annotated[Models | None, Filled] = Field(
        default=None, description="Models, groups or aliases. litellm skips a fallback that is not named here too.")

    @model_validator(mode="after")
    def _a_period_has_a_limit(self) -> Limits:
        if self.budget_duration and self.max_budget is None:
            raise ValueError("budget_duration needs max_budget")
        return self


class RouterKeys(StrictModel):
    """The litellm that the edge proxies to. Only one edge may keep keys in one litellm: it blocks the keys it does not know."""

    url: Annotated[str, StringConstraints(pattern=r"^http://127\.0\.0\.1:[0-9]{1,5}$"), AfterValidator(port_named)]
    upstream: Literal["master", "consumer"] = Field(
        description="What the edge sends: the upstream key for everyone, or each consumer's own key.")


def key_of(token: str) -> str:
    return f"sk-{token}"


class _SSM(Protocol):
    def put_parameter(self, *, Name: str, Value: str, Type: str, Overwrite: bool) -> object: ...


def create_parameter(parameter: str, value: str, *, region: str) -> bool:
    """Create a SecureString parameter if it is absent. True if it was created, False if it already existed."""
    import boto3  # pyright: ignore[reportMissingTypeStubs]

    client = cast(_SSM, boto3.client("ssm", region_name=region))  # pyright: ignore[reportUnknownMemberType]
    try:
        client.put_parameter(Name=parameter, Value=value, Type="SecureString", Overwrite=False)
    except Exception as error:  # noqa: BLE001 - the SDK's error text may carry the value
        response: object = getattr(error, "response", None)
        code: object = None
        if isinstance(response, dict):
            detail = cast(dict[str, object], response).get("Error")
            if isinstance(detail, dict):
                code = cast(dict[str, object], detail).get("Code")
        if (code == "ParameterAlreadyExists" or type(error).__name__ == "ParameterAlreadyExists"
                or "ParameterAlreadyExists" in str(error)):
            return False
        raise
    return True


def key_id(token: str) -> str:
    """What litellm stores and lists for the key."""
    return hashlib.sha256(key_of(token).encode()).hexdigest()


def ask(url: str, method: str = "GET", *, key: str | None = None, body: Json | None = None,
        timeout: float = 10, limit: int | None = None) -> tuple[int, bytes]:
    """One request to this host. http.client because it ignores proxy variables and netrc, and logs nothing."""
    address = urlsplit(url)
    headers = {**({"Content-Type": "application/json"} if body else {}), **({"Authorization": f"Bearer {key}"} if key else {})}
    connection = http.client.HTTPConnection("127.0.0.1", address.port, timeout=timeout)
    try:
        connection.request(method, url.partition(address.netloc)[2], json.dumps(body) if body else None, headers)
        response = connection.getresponse()
        return response.status, response.read(limit)
    finally:
        connection.close()


class Keys:
    """litellm's record of each key, by its hash, and the changes to it."""

    def __init__(self, url: str, master: str) -> None:
        self._url: str = url
        self._master: str = master
        self.records: dict[str, Json] = {}

    def _ask(self, method: str, path: str, *, key: str | None = None, body: Json | None = None) -> Json:
        status, answer = ask(self._url + path, method, key=key or self._master, body=body)
        if status != http.client.OK:
            raise OSError(f"HTTP {status}")
        return cast(Json, json.loads(answer))

    def read(self) -> None:
        """Every key, or an exception: a page that is missing would hide a key that is still valid."""
        records: dict[str, Json] = {}
        page = pages = 1
        total: object = 0
        while page <= pages:
            answer = self._ask("GET", "/key/list?" + urlencode({"return_full_object": "true", "size": 100, "page": page}))
            records.update((cast(str, record["token"]), record) for record in cast("list[Json]", answer["keys"]))
            total, pages, page = answer["total_count"], cast(int, answer["total_pages"]), page + 1
        if len(records) != total:
            raise ValueError("the list of keys is not whole")
        self.records = records

    def owner(self, identity: str) -> str | None:
        """The consumer that a key was made for here; None for any other key."""
        owner = cast(Json, self.records[identity]["metadata"] or {}).get(MARKER)
        return owner if isinstance(owner, str) else None

    def differs(self, token: str, name: str, limits: Limits) -> Json:
        """The settings to change; all of them for a key that litellm does not have."""
        wanted: Json = {"key_alias": name, "max_budget": limits.max_budget, "budget_duration": limits.budget_duration,
                        "models": list(limits.models or ()), "allowed_routes": ["llm_api_routes"]}
        record = self.records.get(key_id(token))
        if record is None:
            return {**wanted, "metadata": {MARKER: name}}
        changes = {setting: value for setting, value in wanted.items() if record[setting] != value}
        if record["blocked"]:
            changes["blocked"] = False
        if self.owner(key_id(token)) != name:
            changes["metadata"] = {MARKER: name}
        return changes

    def free_alias(self, identity: str) -> None:
        """An alias belongs to one key at a time, and a key that was replaced is still in use until the edge has switched."""
        self.update(identity, {"key_alias": f"{self.records[identity]['key_alias']}.{identity[:12]}"})

    def update(self, identity: str, changes: Json) -> None:
        _ = self._ask("POST", "/key/update", body={"key": identity, **changes})

    def make(self, token: str, name: str, limits: Limits) -> None:
        if changes := self.differs(token, name, limits):
            if key_id(token) in self.records:
                self.update(key_id(token), changes)
            else:
                _ = self._ask("POST", "/key/generate", body={"key": key_of(token), **changes})

    def admits(self, token: str) -> None:
        _ = self._ask("GET", "/v1/models", key=key_of(token))
