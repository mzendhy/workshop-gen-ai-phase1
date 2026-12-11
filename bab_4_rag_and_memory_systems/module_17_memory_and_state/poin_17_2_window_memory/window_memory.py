from dataclasses import dataclass, field
from typing import Optional
import time
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)


class WindowMemory:
    """
    Keeps the last `max_turns` user-assistant turn pairs.
    Oldest messages are silently dropped when the limit is exceeded.
    """

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self._messages: list[Message] = []

    def add(self, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(f"role must be 'user' or 'assistant', got {role!r}")
        self._messages.append(Message(role=role, content=content))
        max_messages = self.max_turns * 2
        if len(self._messages) > max_messages:
            self._messages = self._messages[-max_messages:]

    def get_messages(self, system_prompt: Optional[str] = None) -> list[dict]:
        """Return messages ready for an LLM API call."""
        result = []
        if system_prompt:
            result.append({"role": "system", "content": system_prompt})
        result.extend({"role": m.role, "content": m.content} for m in self._messages)
        return result

    def clear(self) -> None:
        self._messages.clear()

    def token_estimate(self, chars_per_token: float = 4.0) -> int:
        total_chars = sum(len(m.content) for m in self._messages)
        return int(total_chars / chars_per_token)

    def __len__(self) -> int:
        return len(self._messages)

    def __repr__(self) -> str:
        return f"WindowMemory(turns={len(self._messages)//2}, max={self.max_turns})"


# Usage (sesuai PDF)[cite: 3699, 3700]
mem = WindowMemory(max_turns=3)
pairs = [
    ("user", "What is RAG?"),
    ("assistant", "RAG stands for Retrieval-Augmented Generation."),
    ("user", "How does it differ from fine-tuning?"),
    ("assistant", "Fine-tuning updates model weights; RAG retrieves at inference time."),
    ("user", "Which should I use for customer support?"),
    ("assistant", "RAG is better for dynamic or frequently-updated knowledge bases."),
    ("user", "What about costs?"),
    ("assistant", "RAG has per-query retrieval costs; fine-tuning has upfront training costs."),
]

for role, content in pairs:
    mem.add(role, content)

print(repr(mem))
messages = mem.get_messages(system_prompt="You are a helpful AI assistant.")
print(f"API messages: {len(messages)}")
for m in messages:
    print(f"  [{m['role']}] {m['content'][:60]}")

# Penyesuaian OpenRouter: Mengirim hasil window memory ke LLM via OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

# Tambahkan pertanyaan lanjutan untuk menguji apakah memori 3 turn terakhir terbaca
mem.add("user", "Summarize the last 3 topics we just discussed in 2 short sentences.")
response = client.chat.completions.create(
    model="openai/gpt-4o-mini",  # bisa diganti ke "meta-llama/llama-3.1-70b-instruct"
    messages=mem.get_messages(system_prompt="You are a helpful AI assistant."),
)

print("\n=== OpenRouter LLM Response ===")
print(response.choices[0].message.content)
