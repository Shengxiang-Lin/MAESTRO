"""Minimal OpenAI-compatible JSON client for Stage-2 author and reviewer."""
from __future__ import annotations
import json,urllib.error,urllib.request
import time
from dataclasses import dataclass
from typing import Any,Mapping
class BackendError(RuntimeError):
    diagnostic = None

def _extract_content(payload:Mapping[str,Any])->str:
    choices=payload.get("choices")
    if isinstance(choices,list) and choices:
        message=choices[0].get("message",{}) if isinstance(choices[0],Mapping) else {}
        content=message.get("content") if isinstance(message,Mapping) else None
        if isinstance(content,str):return content
    output=payload.get("output")
    if isinstance(output,list):
        texts=[]
        for item in output:
            if not isinstance(item,Mapping):continue
            for content in item.get("content",()) if isinstance(item.get("content"),list) else ():
                if isinstance(content,Mapping) and isinstance(content.get("text"),str):texts.append(content["text"])
        if texts:return "\n".join(texts)
    raise BackendError("OpenAI-compatible response did not contain assistant text")
def _json_object(text:str)->dict[str,Any]:
    stripped=text.strip()
    if stripped.startswith("```"):
        stripped=stripped.strip("`").strip()
        if stripped.lower().startswith("json"):stripped=stripped[4:].strip()
    try:payload=json.loads(stripped)
    except json.JSONDecodeError:
        start=stripped.find("{");end=stripped.rfind("}")
        if start<0 or end<=start:raise BackendError("model did not return a JSON object")
        try:payload=json.loads(stripped[start:end+1])
        except json.JSONDecodeError as exc:raise BackendError("model returned invalid JSON") from exc
    if not isinstance(payload,dict):raise BackendError("model returned non-object JSON")
    return payload
@dataclass
class OpenAICompatibleBackend:
    base_url:str;model:str;api_key:str|None=None;temperature:float=.4;max_tokens:int=2048;timeout:float=180.;json_mode:bool=True
    enable_thinking:bool|None=None
    top_p:float|None=None
    transport_retries:int=0

    def __post_init__(self):
        if self.enable_thinking is not None and type(self.enable_thinking) is not bool:
            raise ValueError("enable_thinking_must_be_boolean_or_none")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens_must_be_positive")
        if type(self.transport_retries) is not int or not 0 <= self.transport_retries <= 3:
            raise ValueError("transport_retries must be 0..3")
    def complete_json(
        self,system_prompt:str,user_prompt:str,*,
        response_schema:Mapping[str,Any]|None=None,
    )->dict[str,Any]:
        """JSON mode by default; optional schema-constrained JSON for vLLM.

        An explicit unsupported-schema HTTP 400/422 may downgrade this *one*
        request to JSON object mode. Configured transport retries apply only
        to transient timeouts or temporary HTTP failures, not model JSON errors.
        The caller retains its own deterministic and semantic validators.
        """
        url=self.base_url.rstrip("/")
        if not url.endswith("/chat/completions"):url += "/chat/completions"
        body={"model":self.model,
              "messages":[{"role":"system","content":system_prompt},
                          {"role":"user","content":user_prompt}],
              "temperature":self.temperature,"max_tokens":self.max_tokens}
        if self.top_p is not None:
            body["top_p"] = self.top_p
        if self.enable_thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        if response_schema is not None and self.json_mode:
            body["response_format"]={
                "type":"json_schema",
                "json_schema":{"name":"question_review","strict":True,
                               "schema":response_schema},
            }
        elif self.json_mode:
            body["response_format"]={"type":"json_object"}
        headers={"Content-Type":"application/json"}
        if self.api_key:headers["Authorization"]="Bearer "+self.api_key

        def invoke(request_body):
            request=urllib.request.Request(
                url,data=json.dumps(request_body,ensure_ascii=False).encode("utf-8"),
                headers=headers,method="POST",
            )
            for attempt in range(self.transport_retries + 1):
                try:
                    with urllib.request.urlopen(request,timeout=self.timeout) as response:
                        return json.loads(response.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    if exc.code not in (429, 502, 503, 504) or attempt >= self.transport_retries:
                        raise
                    exc.close()
                except (urllib.error.URLError, TimeoutError) as exc:
                    cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                    if not isinstance(cause, TimeoutError) or attempt >= self.transport_retries:
                        raise
                time.sleep(min(2 ** attempt, 4))

        try:
            payload=invoke(body)
        except urllib.error.HTTPError as exc:
            # Some older OpenAI-compatible servers implement json_object but
            # not json_schema. Fall back ONLY when the API explicitly reports
            # that json_schema/response_format is unsupported.
            details=exc.read().decode("utf-8","replace")[:1024]
            schema_unsupported=(
                response_schema is not None and self.json_mode
                and exc.code in (400,422)
                and ("json_schema" in details.lower()
                     or "response_format" in details.lower())
                and any(term in details.lower() for term in (
                    "not support","unsupported","invalid","unknown",
                    "unrecognized","not implemented",
                ))
            )
            if not schema_unsupported:
                raise BackendError(
                    f"OpenAI-compatible call failed: HTTP {exc.code}: {details[:180]}"
                ) from exc
            body["response_format"]={"type":"json_object"}
            try:
                payload=invoke(body)
            except (urllib.error.URLError,TimeoutError,json.JSONDecodeError) as retry_exc:
                raise BackendError(
                    f"OpenAI-compatible schema fallback failed: {retry_exc}"
                ) from retry_exc
        except (urllib.error.URLError,TimeoutError,json.JSONDecodeError) as exc:
            raise BackendError(f"OpenAI-compatible call failed: {exc}") from exc
        try:
            return _json_object(_extract_content(payload))
        except BackendError as exc:
            # Attach per-call diagnostics, never shared mutable client state.
            choices=payload.get("choices") or []
            first=choices[0] if choices and isinstance(choices[0],dict) else {}
            message=first.get("message") or {}
            usage = payload.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            content = message.get("content") if isinstance(message, dict) else None
            reasoning = (message.get("reasoning") or message.get("reasoning_content")
                         or "") if isinstance(message, dict) else ""
            finish = first.get("finish_reason")
            if finish == "length" and not content and (reasoning or details.get("reasoning_tokens")):
                code = "reasoning_budget_exhausted"
            elif finish == "length":
                code = "output_budget_exhausted"
            elif not content:
                code = "assistant_content_missing"
            else:
                code = "invalid_assistant_json"
            error = BackendError(code + ": " + str(exc))
            error.diagnostic = {
                "code": code, "finish_reason": finish,
                "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": details.get("reasoning_tokens"),
                "content_chars": len(content) if isinstance(content, str) else 0,
                "reasoning_chars": len(reasoning) if isinstance(reasoning, str) else 0,
                "max_tokens": self.max_tokens, "enable_thinking": self.enable_thinking,
            }
            raise error from exc

__all__ = ["BackendError", "OpenAICompatibleBackend"]
