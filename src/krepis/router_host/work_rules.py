"""Send work only to the hosts that the registry's ``host_rules`` allow for it.

The registry holds the rules; the generator puts each one on the deployments of its host. `serve` names `rules` in
litellm's `callbacks` when there is one, so this module runs inside litellm.

A caller states its kind of work in ``metadata.spend_logs_metadata.work``, which litellm also writes to the call's
record. Only the statement of an app that the rule names counts, and litellm takes the app from the key, not from the
request. Any other call is private work.

- Before litellm chooses: a call that a rule covers goes to the rule's own row in place of the row it asked for.
- After it has chosen, whatever the way (a name, a deployment's id, a fallback of the caller's): a call for a row that
  its work is not allowed on is refused, never sent on. litellm has no such check of its own: its tag routing is a hint
  that a caller can turn round with ``!tag``, and it sends a call without tags to any row when none is the default.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

from litellm.integrations.custom_logger import CustomLogger

from .request_scan import Refusal
from .serve import log

if TYPE_CHECKING:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import UserAPIKeyAuth

#: litellm keeps its own facts of a call in one of these and leaves the caller's in the other, by route.
BLOCKS = ("litellm_metadata", "metadata")


def _mapping(value: object) -> Mapping[str, object]:
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else {}


def _work(request: Mapping[str, object]) -> object:
    """The kind of work that the caller states."""
    said = [_mapping(_mapping(request.get(block)).get("spend_logs_metadata")).get("work") for block in BLOCKS]
    return next((work for work in said if work is not None), None)


def _allows(rule: Mapping[str, object], app: object, work: object) -> bool:
    return isinstance(work, str) and work == rule["work"] and app in cast("Sequence[object]", rule["apps"])


class WorkRules(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache,
                                  data: dict[str, object], call_type: str) -> dict[str, object]:
        from litellm.proxy import proxy_server

        app, work = user_api_key_dict.key_alias, _work(data)
        deployments = cast("Sequence[Mapping[str, object]]", getattr(proxy_server, "llm_router").model_list)
        for deployment in deployments if work is not None else ():
            rule = _mapping(_mapping(deployment.get("model_info")).get("work_rule"))
            if rule and _allows(rule, app, work) and data.get("model") in cast("Sequence[object]", rule["instead_of"]):
                data["model"] = deployment["model_name"]
                break
        return data

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: object) -> None:
        chosen = _mapping(kwargs.get("model_info"))
        if not chosen:
            raise Refusal(503, "the router does not know which provider this call goes to")
        rule = _mapping(chosen.get("work_rule"))
        if not rule:
            return
        # Only litellm's own block names the deployment, so only its app is the one of the key.
        own = next((block for name in BLOCKS if (block := _mapping(kwargs.get(name))).get("model_info")), {})
        app = own.get("user_api_key_alias")
        if not _allows(rule, app, _work(kwargs)):
            log("work_rule", str(chosen.get("id")), "refused", caller=app)
            raise Refusal(403, f"this model only takes {rule['work']} work, stated by an app that may say so")


rules = WorkRules()
