import os
import time
from dataclasses import dataclass, field
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Menggunakan OpenRouter melalui OpenAI SDK
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)


class SummaryMemory:
    """
    Maintains a sliding window of recent messages plus a compressed
    summary of older context. When the window overflows, the oldest
    turns are summarised and appended to the running summary.
    """

    def __init__(
        self,
        max_recent_turns: int = 6,
        summary_model: str = "openai/gpt-4o-mini",
    ):
        self.max_recent = max_recent_turns
        self.summary_model = summary_model
        self._recent: list[Message] = []
        self._summary: str = ""

    def add(self, role: str, content: str) -> None:
        self._recent.append(Message(role=role, content=content))

        if len(self._recent) > self.max_recent * 2:
            # Compress the oldest half
            to_compress = self._recent[: self.max_recent]
            self._recent = self._recent[self.max_recent :]
            self._summary = self._compress(to_compress)

    def _compress(self, messages: list[Message]) -> str:
        """Summarise a list of messages into a single paragraph."""
        formatted = "\n".join(
            f"{m.role.upper()}: {m.content}" for m in messages
        )
        prev_summary = (
            f"Previous summary: {self._summary}\n\n" if self._summary else ""
        )
        new_summary_prompt = f"""Summarise this conversation segment concisely (2-3 sentences).
Preserve key facts, decisions, and user preferences. Omit pleasantries.

{prev_summary}Conversation segment:
{formatted}"""

        response = client.chat.completions.create(
            model=self.summary_model,
            max_tokens=256,
            messages=[{"role": "user", "content": new_summary_prompt}],
        )
        return response.choices[0].message.content.strip()

    def get_messages(self, system_prompt: str = "") -> list[dict]:
        """Build API message list with summary prepended to system."""
        result = []
        effective_system = system_prompt
        if self._summary:
            effective_system += (
                f"\n\nConversation summary so far:\n{self._summary}"
            )
        if effective_system:
            result.append(
                {"role": "system", "content": effective_system.strip()}
            )

        result.extend(
            {"role": m.role, "content": m.content} for m in self._recent
        )
        return result

    def stats(self) -> dict:
        return {
            "recent_messages": len(self._recent),
            "summary_chars": len(self._summary),
            "has_summary": bool(self._summary),
        }


# ── Usage (Simulasi percakapan melebihi batas window) ──────────────────────
if __name__ == "__main__":
    # Set max_recent_turns=2 (artinya maksimal 4 pesan sebelum diringkas)
    mem = SummaryMemory(
        max_recent_turns=2, summary_model="openai/gpt-4o-mini"
    )

    conversation = [
        ("user", "Hi, I'm building an AI interview simulator using Laravel."),
        ("assistant", "That sounds great! What features will it have?"),
        ("user", "It will evaluate pronunciation, fluency, and vocabulary using an LLM."),
        ("assistant", "Nice. Are you using Whisper for Speech-to-Text?"),
        ("user", "Yes, and I'm storing the session data in MySQL."),
    ]

    for role, content in conversation:
        mem.add(role, content)

    print("Memory Stats:", mem.stats())
    print("\nFormatted Messages for API:")
    for m in mem.get_messages(system_prompt="You are a helpful AI assistant."):
        print(f" [{m['role']}] {m['content']}")
