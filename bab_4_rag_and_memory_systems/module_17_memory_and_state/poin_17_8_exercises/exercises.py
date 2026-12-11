import os
import json
import time
import uuid
import shutil
import sqlite3
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Konfigurasi OpenRouter (menggantikan OpenAI & Anthropic dari PDF)
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

CHAT_MODEL = "openai/gpt-4o-mini"  # atau "meta-llama/llama-3.1-70b-instruct"
EMBED_MODEL = "openai/text-embedding-3-small"


def embed(texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


# ==============================================================================
# Komponen Dasar dari Subbab 17.2, 17.4, 17.5, dan 17.6 (disesuaikan ke OpenRouter)
# ==============================================================================

@dataclass
class Message:
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)


class WindowMemory:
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
        result = []
        if system_prompt:
            result.append({"role": "system", "content": system_prompt})
        result.extend({"role": m.role, "content": m.content} for m in self._messages)
        return result


class VectorMemory:
    def __init__(self, session_id: str, persist_dir: str = "./tmp_vector_memory"):
        self.session_id = session_id
        chroma = chromadb.PersistentClient(path=persist_dir)
        self._collection = chroma.get_or_create_collection(
            name=f"memory_{session_id.replace('-', '_')}",
            metadata={"hnsw:space": "cosine"},
        )

    def add_turn(self, role: str, content: str) -> None:
        embedding = embed([content])[0]
        self._collection.add(
            ids=[str(uuid.uuid4())],
            documents=[content],
            embeddings=[embedding],
            metadatas=[{
                "role": role,
                "session": self.session_id,
                "timestamp": time.time(),
            }],
        )

    def recall(self, query: str, k: int = 5) -> list[dict]:
        n = min(k, self._collection.count())
        if n == 0:
            return []
        q_embedding = embed([query])[0]
        results = self._collection.query(
            query_embeddings=[q_embedding],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {
                "content": doc,
                "role": meta["role"],
                "timestamp": meta["timestamp"],
                "relevance": round(1 - dist / 2, 4),
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]


@dataclass
class Entity:
    name: str
    type: str
    attributes: dict = field(default_factory=dict)

    def update(self, new_attributes: dict) -> None:
        self.attributes.update(new_attributes)

    def to_context_string(self) -> str:
        if not self.attributes:
            return f"{self.name} ({self.type})"
        attrs = "; ".join(f"{k}: {v}" for k, v in self.attributes.items())
        return f"{self.name} ({self.type}) - {attrs}"


class EntityMemory:
    def __init__(self):
        self._entities: dict[str, Entity] = {}

    def extract_and_update(self, text: str, role: str) -> list[str]:
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            max_tokens=512,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": """Extract entities and their attributes from this text.
Return JSON:
{
  "entities": [
    {"name": "string", "type": "PERSON|ORG|PRODUCT|CONCEPT|PLACE", "attributes": {"key": "value"}}
  ]
}
Only include entities with at least one concrete attribute.""",
                },
                {"role": "user", "content": text},
            ],
        )
        try:
            data = json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            return []

        updated = []
        for raw in data.get("entities", []):
            name = raw.get("name", "").strip()
            if not name:
                continue
            if name in self._entities:
                self._entities[name].update(raw.get("attributes", {}))
            else:
                self._entities[name] = Entity(
                    name=name,
                    type=raw.get("type", "UNKNOWN"),
                    attributes=raw.get("attributes", {}),
                )
            updated.append(name)
        return updated

    def get_relevant_context(self, text: str) -> str:
        if not self._entities:
            return ""
        mentioned = [
            name for name in self._entities
            if name.lower() in text.lower()
        ]
        if not mentioned:
            return ""
        lines = ["Known context:"]
        for name in mentioned:
            lines.append(f" • {self._entities[name].to_context_string()}")
        return "\n".join(lines)

    def get_all_entities(self) -> list[Entity]:
        return list(self._entities.values())


# ==============================================================================
# EXERCISE 1: HybridMemory (WindowMemory + VectorMemory + Deduplikasi)
# ==============================================================================

class HybridMemory:
    def __init__(self, session_id: str, max_turns: int = 3, persist_dir: str = "./tmp_hybrid_mem"):
        self.window = WindowMemory(max_turns=max_turns)
        self.vector = VectorMemory(session_id=session_id, persist_dir=persist_dir)

    def add(self, role: str, content: str) -> None:
        self.window.add(role, content)
        self.vector.add_turn(role, content)

    def build_context(self, current_query: str, system_prompt: str = "You are a helpful assistant.", top_k: int = 3) -> list[dict]:
        recent_messages = self.window.get_messages()
        recent_contents = {m["content"] for m in recent_messages}

        recalled = self.vector.recall(current_query, k=top_k + len(recent_messages))
        unique_past = []
        for item in recalled:
            if item["content"] not in recent_contents:
                unique_past.append(item)
            if len(unique_past) == top_k:
                break

        effective_system = system_prompt
        if unique_past:
            past_lines = "\n".join(f"- [{m['role'].upper()}]: {m['content']}" for m in unique_past)
            effective_system += f"\n\nRelevant past context:\n{past_lines}"

        return [{"role": "system", "content": effective_system}] + recent_messages


# ==============================================================================
# EXERCISE 2: Automatic Entity Extraction in Conversation Loop
# ==============================================================================

def run_entity_chat_loop(user_turns: list[str]) -> EntityMemory:
    entity_mem = EntityMemory()
    history: list[dict] = []

    for user_msg in user_turns:
        entity_context = entity_mem.get_relevant_context(user_msg)
        system_prompt = "You are a concise AI assistant."
        if entity_context:
            system_prompt += f"\n\n{entity_context}"

        messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": user_msg}]
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            max_tokens=256,
            messages=messages,
        )
        assistant_msg = resp.choices[0].message.content.strip()

        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": assistant_msg})

        # Ekstrak entitas setelah setiap respons assistant
        full_exchange = f"User: {user_msg}\nAssistant: {assistant_msg}"
        extracted = entity_mem.extract_and_update(full_exchange, role="assistant")
        print(f"User     : {user_msg}")
        print(f"Assistant: {assistant_msg}")
        print(f"Extracted: {extracted}\n")

    return entity_mem


# ==============================================================================
# EXERCISE 3 & 4: PersistentSession dengan search_history + MemoryManager
# ==============================================================================

@dataclass
class PersistentSession:
    db_path: str
    session_id: str
    max_window: int = 20

    def __post_init__(self):
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages (session_id, timestamp);
        """)
        self._conn.commit()

    def add_message(self, role: str, content: str) -> None:
        self._conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (self.session_id, role, content, time.time()),
        )
        self._conn.commit()

    def get_recent_messages(self, n: Optional[int] = None) -> list[dict]:
        limit = n or self.max_window
        rows = self._conn.execute(
            "SELECT role, content, timestamp FROM messages WHERE session_id=? ORDER BY timestamp DESC LIMIT ?",
            (self.session_id, limit),
        ).fetchall()
        return [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in reversed(rows)]

    def message_count(self) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id=?",
            (self.session_id,),
        ).fetchone()[0]

    def trim_oldest(self, max_messages: int) -> None:
        """Hapus pesan paling lama jika melebihi batas max_messages."""
        count = self.message_count()
        if count > max_messages:
            excess = count - max_messages
            self._conn.execute(
                """DELETE FROM messages WHERE id IN (
                    SELECT id FROM messages WHERE session_id=? ORDER BY timestamp ASC LIMIT ?
                )""",
                (self.session_id, excess),
            )
            self._conn.commit()

    # Exercise 3: Semantic search langsung pakai cosine similarity di Python/NumPy
    def search_history(self, query: str, top_k: int = 3) -> list[dict]:
        rows = self._conn.execute(
            "SELECT role, content, timestamp FROM messages WHERE session_id=?",
            (self.session_id,),
        ).fetchall()
        if not rows:
            return []

        texts = [r[1] for r in rows]
        all_vectors = embed([query] + texts)
        q_vec = np.array(all_vectors[0], dtype=np.float32)
        doc_vecs = np.array(all_vectors[1:], dtype=np.float32)

        q_norm = np.linalg.norm(q_vec)
        doc_norms = np.linalg.norm(doc_vecs, axis=1)
        sims = (doc_vecs @ q_vec) / np.where(doc_norms * q_norm == 0, 1.0, doc_norms * q_norm)

        top_idx = np.argsort(sims)[::-1][:top_k]
        return [
            {
                "role": rows[int(i)][0],
                "content": rows[int(i)][1],
                "score": round(float(sims[i]), 4),
            }
            for i in top_idx
        ]

    def close(self) -> None:
        self._conn.close()


# Exercise 4: Multi-user MemoryManager
class MemoryManager:
    def __init__(self, db_path: str = "./tmp_multi_user.db", max_history_per_user: int = 6):
        self.db_path = db_path
        self.max_history_per_user = max_history_per_user
        self._sessions: dict[str, PersistentSession] = {}

    def get_session(self, user_id: str) -> PersistentSession:
        if user_id not in self._sessions:
            self._sessions[user_id] = PersistentSession(
                db_path=self.db_path,
                session_id=user_id,
                max_window=self.max_history_per_user,
            )
        return self._sessions[user_id]

    def add_message(self, user_id: str, role: str, content: str) -> None:
        session = self.get_session(user_id)
        session.add_message(role, content)
        session.trim_oldest(self.max_history_per_user)

    def export_session(self, user_id: str) -> str:
        session = self.get_session(user_id)
        payload = {
            "user_id": user_id,
            "total_messages": session.message_count(),
            "messages": session.get_recent_messages(n=self.max_history_per_user),
        }
        return json.dumps(payload, indent=2)

    def close_all(self) -> None:
        for s in self._sessions.values():
            s.close()
        self._sessions.clear()


# ==============================================================================
# DEMO SEMUA EXERCISE (1 - 4)
# ==============================================================================

if __name__ == "__main__":
    print("=== 1. HybridMemory Demo ===")
    hm = HybridMemory(session_id="demo_hybrid", max_turns=2, persist_dir="./tmp_hybrid_mem")
    sample_turns = [
        ("user", "We decided to use PostgreSQL for our main relational database."),
        ("assistant", "PostgreSQL is great for structured relational data."),
        ("user", "What about caching?"),
        ("assistant", "Redis is the standard choice for fast in-memory caching."),
        ("user", "And what frontend framework are we using?"),
        ("assistant", "React with TypeScript is a solid choice."),
    ]
    for r, c in sample_turns:
        hm.add(r, c)

    ctx = hm.build_context("Remind me which relational database we picked?")
    for msg in ctx:
        print(f"[{msg['role']}] {msg['content']}")
    shutil.rmtree("./tmp_hybrid_mem", ignore_errors=True)

    print("\n=== 2. Auto Entity Extraction Loop Demo ===")
    em = run_entity_chat_loop([
        "Hi, I'm Budi and I work at Nusantara Tech as a backend developer.",
        "We are migrating our search engine to Qdrant next month.",
        "What does Budi do at Nusantara Tech?",
    ])
    print("All tracked entities:", [e.to_context_string() for e in em.get_all_entities()])

    print("\n=== 3 & 4. PersistentSession search_history + MemoryManager Demo ===")
    db_file = "./tmp_multi_user.db"
    manager = MemoryManager(db_path=db_file, max_history_per_user=4)

    manager.add_message("user_01", "user", "I love hiking in Mount Bromo.")
    manager.add_message("user_01", "assistant", "Mount Bromo has amazing sunrise views!")
    manager.add_message("user_01", "user", "I am also learning Python for GenAI.")
    manager.add_message("user_01", "assistant", "Python is the best language for GenAI.")
    manager.add_message("user_01", "user", "What should I pack for cold weather?")  # pesan ke-1 akan ter-trim

    manager.add_message("user_02", "user", "Hello, I prefer dark mode UIs.")

    session_u1 = manager.get_session("user_01")
    print("Semantic search on user_01 for 'programming language':")
    print(session_u1.search_history("programming language", top_k=2))

    print("\nExported session user_01 (JSON):")
    print(manager.export_session("user_01"))

    manager.close_all()
    Path(db_file).unlink(missing_ok=True)
