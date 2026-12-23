"""The command line that ``nousergon_lib.host_release`` calls on every host package.

A host package is one typed deployment model plus a function that renders its
systemd units. Both arrive here, so ``config check``, ``config schema`` and
``deploy --render`` behave the same for each of them.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, TypeVar, cast

import yaml
from pydantic import BaseModel, ValidationError

from krepis.agent_slot.render import RenderRefused
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import failure, invalid_fields
from krepis.strict_config import yaml_document


class _Deployment(Protocol):
    @classmethod
    def load(cls, path: Path) -> _Deployment: ...

    @classmethod
    def model_json_schema(cls) -> dict[str, object]: ...


D = TypeVar("D", bound=_Deployment)


def section(path: Path, name: str) -> object:
    """One package's section of a host configuration file, whose others it does not read."""
    document = yaml_document(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or name not in document:
        raise ValueError(f"the config has no {name} section")
    return cast("dict[str, object]", document)[name]


def arguments(prog: str, description: str | None, *, commands: Sequence[str] = (),
              bare: Sequence[str] = (), check_files: Mapping[str, str] | None = None) -> ArgumentParser:
    """The parser. *commands* are extra ones that take only ``--config``; *bare* ones take nothing.
    *check_files* are optional files of ``config check``: option name to help."""
    parser = ArgumentParser(prog=f"python -m {prog}", description=description)
    top = parser.add_subparsers(dest="command", required=True)
    config = top.add_parser("config").add_subparsers(dest="config_command", required=True)
    _ = config.add_parser("schema")
    deploy = top.add_parser("deploy")
    check = config.add_parser("check")
    for option, text in (check_files or {}).items():
        _ = check.add_argument(f"--{option}", type=Path, help=text)
    for command in (check, deploy, *(top.add_parser(name) for name in commands)):
        _ = command.add_argument("--config", type=Path, required=True)
    _ = deploy.add_argument("--render", type=Path, required=True, metavar="DIR",
                            help="write the systemd units and exit")
    for name in bare:
        _ = top.add_parser(name)
    return parser


def deployment(parser: ArgumentParser, args: argparse.Namespace, model: type[D],
               render: Callable[[D, Path], object]) -> D | None:
    """Load the deployment, rendering it if asked; ``None`` after printing the schema. Exits 2 if invalid."""
    if args.command == "config" and args.config_command == "schema":
        print(json.dumps(model.model_json_schema(), indent=2))
        return None
    try:
        loaded = cast(D, model.load(cast(Path, args.config)))
    except yaml.YAMLError as error:
        mark = cast("yaml.Mark | None", getattr(error, "problem_mark", None))
        # The error's own text quotes the line, which can hold a value that belongs in a secret store.
        parser.refuse("invalid YAML, or a repeated key," + (f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""))
    except ValidationError as error:
        parser.refuse(f"invalid config: {invalid_fields(error, cast(type[BaseModel], model))}")
    except OSError as error:
        parser.refuse(f"the config could not be read: {failure(error)}")
    except (ValueError, TypeError, AttributeError):  # how PyYAML reports a value its explicit tag can't hold
        parser.refuse("invalid YAML: a value does not fit its type tag")
    if args.command == "deploy":
        try:
            _ = render(loaded, cast(Path, args.render))
        except RenderRefused as error:
            # The renderer's own message is fixed text with no input values, so the operator can read it.
            parser.refuse(f"the units could not be rendered: {error}")
        except (ValueError, OSError) as error:
            parser.refuse(f"the units could not be rendered: {failure(error)}")
    return loaded
