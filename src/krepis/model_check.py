"""Hourly synthetic request per model, as in Prometheus' blackbox exporter.

The gateway supplies the targets at run time, and a refusal can mean an empty account.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import sleep
from typing import Final, Literal, cast

import requests
from pydantic import BaseModel, Field

from krepis import check_record, host_cli
from krepis.agent_slot.secret_files import ssm_secret
from krepis.agent_slot.settings import StrictModel
from krepis.llm_usage.__main__ import publisher
from krepis.llm_usage.settings import Name, S3Object
from krepis.provider_answer import out_of_credit
from krepis.router_host.settings import PLANS
from krepis.router_probes.settings import Origin, Parameter
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import failure, start_logging
from krepis.strict_config import json_document

JOB_NAME: Final = "model-check"
logger = logging.getLogger("krepis.model_check")


class Settings(StrictModel):
    region: Name
    address: Origin
    key_parameter: Parameter
    list_to: str | None = Field(default=None, pattern=r"^s3://[a-z0-9.-]+/(?:[^/?#\s]+/)*models\.json$")


class ModelInfo(BaseModel):
    id: str = Field(pattern=r"^\S+$")
    display_name: str | None = None
    description: str | None = None


class Model(ModelInfo):
    mode: str = Field(pattern=r"^\S+$")


class NamedOffer(BaseModel):
    error: None = None
    has_more: Literal[False] = False
    data: list[ModelInfo]


class Offer(BaseModel):
    error: None = None
    data: list[Model]


def model_list(session: requests.Session, address: str, *, named: bool = False) -> object:
    headers = {"anthropic-version": "2023-06-01"} if named else {}
    answer = session.get(f"{address}/v1/models", headers=headers, timeout=30, allow_redirects=False)
    if answer.status_code != 200:
        answer.raise_for_status()
        raise ValueError("unexpected model list status")
    return json_document(answer.content.decode())


def models(session: requests.Session, address: str, key: str) -> tuple[list[Model], list[Model]]:
    rows = Offer.model_validate(model_list(session, address)).data
    targets = [row for row in rows if row.mode not in PLANS]
    if not targets or len({row.id for row in rows}) != len(rows) or any(key in row.id for row in rows):
        raise ValueError("no callable models or invalid model ids")
    return rows, targets


def named_models(session: requests.Session, address: str, rows: list[Model]) -> list[Model]:
    # LiteLLM gives modes in the plain list and names in the Anthropic view.
    details = NamedOffer.model_validate(model_list(session, address, named=True)).data
    by_id = {item.id: item for item in details}
    if len(by_id) != len(details) or by_id.keys() != {row.id for row in rows}:
        raise ValueError("model lists disagree")
    return [Model(mode=row.mode, **by_id[row.id].model_dump()) for row in rows]


def write_list(address: str, region: str, rows: list[Model], key: str) -> None:
    read_at = datetime.now(timezone.utc).isoformat()
    entries = [row.model_dump(exclude_none=True) for row in rows]
    if any(key in value for entry in entries for value in entry.values()):
        raise ValueError("caller key in model list")
    bucket, _, path = address.removeprefix("s3://").partition("/")
    publish = publisher(S3Object(bucket=bucket, key=path), region)
    publish(json.dumps({"read_at": read_at, "models": entries}).encode())


@dataclass(frozen=True)
class Result:
    error: str | None = None
    empty: bool = False


class Message(BaseModel):
    content: Name


class Choice(BaseModel):
    message: Message
    finish_reason: Literal["stop"]


class Chat(BaseModel):
    error: None = None
    choices: list[Choice] = Field(min_length=1)


class Output(BaseModel):
    type: str
    content: list[dict[str, object]] = Field(default_factory=list)


class Response(BaseModel):
    error: None = None
    status: Literal["completed"]
    output: list[Output]


def answered(content: bytes, responses: bool) -> bool:
    try:
        document = json_document(content.decode())
        if responses:
            return any(isinstance(text := part.get("text"), str) and text.strip()
                       for item in Response.model_validate(document).output if item.type == "message"
                       for part in item.content if part.get("type") == "output_text")
        return any(choice.message.content.strip() for choice in Chat.model_validate(document).choices)
    except ValueError:
        return False


def ask(session: requests.Session, address: str, model: Model) -> Result:
    responses = model.mode == "responses"
    path = "responses" if responses else "chat/completions"
    prompt = "Reply OK"
    body = {"input": prompt} if responses else {"messages": [{"role": "user", "content": prompt}]}
    try:
        answer = session.post(f"{address}/v1/{path}", json={"model": model.id, **body}, timeout=30, allow_redirects=False)
    except requests.RequestException as exc:
        return Result(failure(exc))
    status = answer.status_code
    if status == 200:
        return Result() if answered(answer.content, responses) else Result("HTTP 200 without an answer")
    if out_of_credit(status, answer.text):
        return Result(empty=True)
    return Result(f"HTTP {status}" + (" provider refuses our key" if status in (401, 403) else ""))


def run(settings: Settings) -> tuple[str | None, str]:
    key = ssm_secret(settings.key_parameter, region=settings.region).strip()
    if not key:
        raise ValueError("empty caller key")
    with requests.Session() as session:
        session.trust_env = False
        session.headers.update({"Authorization": f"Bearer {key}", "krepis-call-site": JOB_NAME})
        rows, targets = models(session, settings.address, key)
        errors: list[str] = []
        if settings.list_to:
            try:
                named = named_models(session, settings.address, rows)
                write_list(settings.list_to, settings.region, named, key)
            except Exception as exc:  # noqa: BLE001 - report the failed write alongside any failed probes
                errors.append(f"model list write failed: {failure(exc)}")
        results = {model.id: ask(session, settings.address, model) for model in targets}
        again = [model for model in targets if results[model.id].error]
        if again:
            sleep(60)
            for model in again:
                results[model.id] = ask(session, settings.address, model)
    errors.extend(f"{name} {result.error}" for name, result in results.items() if result.error)
    empty = [name for name, result in results.items() if result.empty]
    summary = f"checked {len(results)} models"
    if empty:
        summary += f"; without credit: {', '.join(empty)}"
    return "; ".join(errors) or None, "; ".join([*errors, summary])


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    _ = parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        settings = Settings.model_validate(host_cli.section(cast(Path, args.config), "model_check"))
        error, summary = run(settings)
    except Exception as exc:  # noqa: BLE001 - report a failed check without the input or provider's text
        error = summary = f"model check failed: {failure(exc)}"
    published = check_record.report("model_check", "Hourly model check", error, summary, 60)
    logger.info("%s (published: %s)", summary, published)
    return 0 if error is None and published else 2


if __name__ == "__main__":
    start_logging("krepis.model_check")
    raise SystemExit(main())
