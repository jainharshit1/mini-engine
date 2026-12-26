"""The shapes of requests and answers: OpenAI's chat completions format, so existing apps can use this server
by changing only the URL. Anything we do not support is refused with a clear message, never silently ignored."""
import time
from typing import Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_TOP_K = 2**31 - 1
MIN_SEED, MAX_SEED = -2**63, 2**63 - 1              # what a torch.Generator accepts
# OpenAI fields we do not support, with the values that mean "not used": those are accepted
UNUSED_VALUES_OF_UNSUPPORTED_FIELD = {
    "n": (1,), "stop": ([], ""), "tools": ([],), "logprobs": (False,), "frequency_penalty": (0,),
    "presence_penalty": (0,), "response_format": ({"type": "text"},),
}
FIELDS_WITHOUT_EFFECT = ("user", "metadata", "store")   # labels for the caller's own bookkeeping
OPENAI_FINISH_REASON = {"eos": "stop", "stop": "stop", "length": "length"}


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: Union[str, list[TextPart]]

    def as_text(self):
        return self.content if isinstance(self.content, str) else "".join(part.text for part in self.content)


class StreamOptions(BaseModel):
    include_usage: bool = False                     # send the token counts in a last message


class ChatTemplateOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enable_thinking: bool = False                   # Qwen3 writes its reasoning first


class ChatCompletionRequest(BaseModel):
    """None = not given: to_sampling_params() then uses the model's own default."""
    model_config = ConfigDict(extra="forbid")
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    max_tokens: Optional[int] = Field(None, ge=1)               # None = until the model stops or the engine's limit
    max_completion_tokens: Optional[int] = Field(None, ge=1)    # OpenAI's newer name for max_tokens
    temperature: Optional[float] = Field(None, ge=0, le=2, allow_inf_nan=False)
    top_p: Optional[float] = Field(None, gt=0, le=1, allow_inf_nan=False)
    seed: Optional[int] = Field(None, ge=MIN_SEED, le=MAX_SEED)
    # not in OpenAI's API; same names as vLLM's extra fields
    top_k: Optional[int] = Field(None, ge=0, le=MAX_TOP_K)
    ignore_eos: bool = False                                    # for benchmarks
    chat_template_kwargs: ChatTemplateOptions = ChatTemplateOptions()

    @model_validator(mode="before")
    @classmethod
    def drop_unused_fields(cls, data):
        """Apps often send every field they know, switched off (n=1, stop=null). Accept those; a field that
        would change the answer is kept, and then refused below as unknown."""
        if not isinstance(data, dict):
            return data
        return {name: value for name, value in data.items()
                if value is not None and name not in FIELDS_WITHOUT_EFFECT
                and value not in UNUSED_VALUES_OF_UNSUPPORTED_FIELD.get(name, ())}


# ---------------------------------------------------------------- answers (plain dicts: they become JSON as they are)

def usage(num_prompt_tokens, num_output_tokens):
    return {"prompt_tokens": num_prompt_tokens, "completion_tokens": num_output_tokens,
            "total_tokens": num_prompt_tokens + num_output_tokens}


def full_answer(request_id, model, text, finish_reason, num_prompt_tokens, num_output_tokens):
    """stream=false: the whole answer at once."""
    return {"id": request_id, "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": OPENAI_FINISH_REASON[finish_reason]}],
            "usage": usage(num_prompt_tokens, num_output_tokens)}


class ChunkMaker:
    """stream=true: the small messages of one answer. All carry the same id and time."""

    def __init__(self, request_id, model):
        self.common = {"id": request_id, "object": "chat.completion.chunk", "created": int(time.time()), "model": model}

    def chunk(self, delta, finish_reason=None):
        """delta: what is new: {"role": "assistant"}, {"content": " GPU"} or {} in the last one."""
        return {**self.common, "choices": [{"index": 0, "delta": delta,
                                            "finish_reason": OPENAI_FINISH_REASON.get(finish_reason)}]}

    def usage_chunk(self, num_prompt_tokens, num_output_tokens):
        return {**self.common, "choices": [], "usage": usage(num_prompt_tokens, num_output_tokens)}


def error_body(message, error_type):
    return {"error": {"message": message, "type": error_type, "param": None, "code": None}}
