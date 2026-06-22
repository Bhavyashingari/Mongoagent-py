import asyncio
import json
import logging
from datetime import datetime, timezone
from dotenv import load_dotenv
from livekit.agents import (
    Agent, AgentServer, AgentSession, ChatContext, JobContext, JobProcess, RunContext, ToolError,
    TurnHandlingOptions, cli, function_tool, inference, room_io)
from livekit.plugins import ai_coustics, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from pymongo import ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase
from db.client import get_db, aclose
from tools.embeddings import embed_text
from tools.memory import remember, recall, forget, list_memories, search_memory

load_dotenv(".env.local")

logger = logging.getLogger("agent")

DEFAULT_USER_ID = "user1"
DEFAULT_TENANT_ID = "default"


_PROFILE_PATHS = {
    "name": "profile_name",
    "email": "profile_email",
    "preferred_language": "preferences.language",
    "timezone": "preferences.timezone",
}

def _now():
    return datetime.now(timezone.utc)

async def _vector_search(db: AsyncDatabase, query: str, limit: int = 3) -> list[dict]:
    """"
    Run the shared knowledge vector search for the given query and return the top results.
    """

    query_embedding = await embed_text(query, input_type="query")
    pipeline = [
        {
            "$vectorSearch": {
                "index": "knowledge_embedding_index",
                "path": "embedding",
                "queryVector": query_embedding,
                "num_candidates": 100,
                "limit": limit,
            }
        },
        {
            "$project": {
                "title": 1,
                "content": 1,
                "_id": 0,
            }
        }
    ]
    cursor = db.knowledge.aggregate(pipeline)
    return await cursor.to_list(length=limit)

class MongoAgent(Agent):
    """
    An agent that wires mongoclient via MongoDB atlas to the livekit pipeline
    """

    def __init__(self, *,  chat_ctx: ChatContext, user_id: str, tenant_id:str) -> None:
        super().__init__(
            chat_ctx=chat_ctx,
            instructions=(
                "You are a friendly voice assistant with MongoDB-backed tools. "
                "The user is speaking to you, so reply in plain text without "
                "markdown, lists, or emojis. Keep replies short. "
                "Use lookup_order to retrieve order details by id. "
                "Use search_knowledge for any question about voice agents, "
                "MongoDB, LiveKit, STT/LLM/TTS providers, session handling, "
                "or related topics you are not confident answering from "
                "prior context. Call it before answering; the tool itself "
                "keeps the user engaged while it runs. "
                "When the user tells you their name, email, preferred language, "
                "or timezone, call update_profile with the matching field so it "
                "persists in their profile. "
                "Use remember_detail for any other fact the user volunteers, "
                "under a short specific label like 'favorite_color', 'allergy', "
                "or 'preferred_pronouns'. Each label is a slot and writing a "
                "new value replaces the old one. Use recall_detail only when "
                "you know the exact label; otherwise call search_memories with "
                "a natural-language query. Use forget_detail to drop a slot and "
                "list_user_memories when the user asks what you remember."
            ),
        )
        self.user_id = user_id
        self.tenant_id = tenant_id

    async def on_enter(self) -> None:
        await self.session.generate_reply(instructions=(
            "Greet the user by name if the loaded profile or remembered "
            "facts include their name; otherwise greet them generically and offer to help them set up their profile."
            "brifly introduce yourself as a MongoDB-savvy voice assistant and offer help with any questions about MongoDB, LiveKit, or your capabilities."
        ))

    @function_tool
    async def lookup_order(self, context:RunContext, order_id: str) -> str:
        """
        Lookup order details by order_id. This is a function that simulates a database lookup.
        """
        db = await get_db()
        order = await db.orders.find_one({"order_id": order_id})
        if not order:
            raise ToolError(f"No order found with id {order_id}")
        return json.dumps({
            "order_id": order["order_id"],
            "items": order["items"],
            "quantity": order["quantity"],
            "price": order["price"],
            "total": order["total"],
            "status": order["status"],
        })
    
    @function_tool
    async def search_knowledge(self, context:RunContext, query: str) -> str:
        """Search the shared knowledge base for facts the user asks about.

        Use when the user asks a question about voice agents, MongoDB,
        LiveKit, STT/LLM/TTS providers, session handling, or anything
        else you are not confident answering from prior context. Returns
        a JSON object with a `results` array of `{title, content}`.
        """

        async def _speak_status(delay:float = 0.5) -> None:
            await asyncio.sleep(delay)
            await self.session.generate_reply(instructions=(
                f"You are searching for the '{query}',"
                "but it is taking a little longer than expected."
                "Give the user a brief status update in a sentence and let them know"
                "you are still working on it."
            ))

        status_task = asyncio.create_task(_speak_status(0.5))
        try:
            db = await get_db()
            results = await _vector_search(db, query, limit=3)
        except Exception as e:
            status_task.cancel()
            logging.error(f"Error during search_knowledge: {e}")
            raise ToolError(f"An error occurred while searching knowledge: {str(e)}")
        finally:
            status_task.cancel()
        return json.dumps({"results": results})

    @function_tool
    async def update_profile(self, context:RunContext, field:str, value:str) -> str:
        """Update an identity field on the user's profile.

        Use for name, email, preferred_language, or timezone. These are
        first-class profile fields stored on the `users` document and
        loaded at session start. For anything else, use remember_detail.
        """
        if field not in _PROFILE_PATHS:
            raise ToolError(f"Invalid profile field: {field}"
                            "Valid fields are: " + ", ".join(_PROFILE_PATHS.keys()))
        db = await get_db()
        now = _now()
        await db.users.update_one(
            {"user_id": self.user_id},
            {
                "$set" : {
                    _PROFILE_PATHS[field]: value, "updated_at": now,},
                    "$setOnInsert": {
                        "user_id": self.user_id,
                        "created_at": now,
                        },
            },
            upsert=True
        )
        return f"Updated profile {field} to {value}."
    
    @function_tool
    async def recall_detail(self, context: RunContext, memory_type:str) -> str:
        """
        Return the value stored under memory_type by exact label.

        Returns 'No memory found' when the label is not set. Prefer
        search_memories when you are unsure which label stores the fact.
        """
        db = await get_db()
        return await recall(db, self.user_id, memory_type)
    
    @function_tool
    async def remember_detail(self, context: RunContext, memory_type:str, content:str) -> str:
        """Store or replace a fact under memory_type.

        Use for preferences, allergies, pronouns, or anything the user
        volunteers. Pick a short specific label like 'favorite_color'
        rather than a generic one like 'preferences'.
        """
        db = await get_db()
        return await remember(
            db, self.user_id, self.tenant_id, memory_type, content
        )
    
    @function_tool
    async def forget_detail(self, context: RunContext, memory_type:str) -> str:
        """
        Delete the value stored under memory_type. Returns a confirmation message.
        """
        db = await get_db()
        return await forget(db, self.user_id, memory_type)
    
    @function_tool
    async def search_memories(self, context: RunContext, query:str) -> str:
        """
        Search all memories for relevant facts to the natural language query.

        Use when you are unsure which specific memory_type label might store
        a fact the user is asking about. Returns a JSON array of {memory_type, content}.
        """
        db = await get_db()
        results = await search_memory(db, self.user_id, self.tenant_id, query, limit=3)
        return json.dumps({"results": results})
    
    @function_tool
    async def list_user_memories(self, context: RunContext) -> str:
        """
        List all stored memories for the user as a JSON array of {memory_type, content}.

        Use when the user asks what you remember about them.
        """
        db = await get_db()
        results = await list_memories(db, self.user_id, self.tenant_id)
        return json.dumps(
            {
                "results": [
                    {"memory_type": mem["memory_type"], "content": mem["content"]}
                    for mem in results
                ]
            }
        )
    


async def preload_user(user_id: str, tenant_id: str) -> ChatContext:
    """Pattern 3: load user data into the chat context before the session.

    Upserts the `users` row so every connected user (including anonymous
    cookie visitors) has a stable profile document, then appends any
    memory slots the agent has learned for this (user_id, tenant_id) in
    prior sessions. Both writes land as assistant messages so the LLM
    sees them before the first reply.
    """
    db = await get_db()
    now = _now()
    user = await db.users.find_one_and_update(
        {"user_id": user_id},
        {
            "$set" : {"last_seen": now,},
            "$setOnInsert": {
                "user_id": user_id,
                "created_at": now,
            },
        },
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )

    chat_ctx = ChatContext()
    name = user.get("profile_name")
    email = user.get("profile_email")
    prefs = user.get("preferences", {})
    if name or email or prefs:
        chat_ctx.add_message(
            role="assistant",
            content=json.dumps(
                f"User profile: name={name or 'unknown'} ,"
                f"email={email or 'unknown'} ,"
                f"preferences={prefs}"
        ),
     )
    else:
        chat_ctx.add_message(
            role="assistant",
            content=("No profile information found for user."
                     "Greet them as a new user and ask for their name"
                     "call_update_profile with field 'name' to save it")



        )
    if not name:
        chat_ctx.add_message(
            role="assistant",
            content=(
                "No name on file for this user. Ask them for their name "
                "nd call update_profile with field='name' to save it."
            )
        )
    memories = await list_memories(db, user_id, tenant_id)
    if memories:
        lines = "\n".join(
            f"- {m['memory_type']}: {m['content']}" for m in memories
        )
        chat_ctx.add_message(
            role="assistant",
            content=f"Remembered facts from prior sessions:\n{lines}",
        )
    return chat_ctx


async def on_session_end(ctx: JobContext) -> None:
    """
    Pattern 5: Persist a session report to MongoDb at the end of the session.
    """
    try:
        report = ctx.make_session_report()
        db = await get_db()
        user_id = ctx.proc.userdata.get("user_id", DEFAULT_USER_ID)
        tenant_id = ctx.proc.userdata.get("tenant_id", DEFAULT_TENANT_ID)
        await db.sessions.insert_one(
            {
                "session_id": ctx.room.name,
                "user_id": user_id,
                "tenant_id": tenant_id,
                "room_name": ctx.room.name,
                "report": report.to_dict(),
            }
        )
        logger.info("Persisted session report for %s", ctx.room.name)
    except Exception as e:
        logger.error(f"Error persisting session report: {e}")
    
    finally:
        await aclose()

server = AgentServer()

def prewarm(proc:JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()

server.setup_fnc = prewarm


@server.rtc_session
async def agent(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}
    meta: dict[str,str] = {}

    if ctx.job.metadata:
        try:
            meta = json.loads(ctx.job.metadata)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse job metadata: {e}")
    
    user_id = meta.get("user_id", DEFAULT_USER_ID)
    tenant_id = meta.get("tenant_id", DEFAULT_TENANT_ID)
    ctx.proc.userdata["user_id"] = user_id
    ctx.proc.userdata["tenant_id"] = tenant_id

    initial_ctx = await preload_user(user_id, tenant_id)
    session = AgentSession(
        stt=inference.STT(model="deepgram/nova-3", language="multi"),
        llm=inference.LLM(model="openai/gpt-4o-mini"),
        tts=inference.TTS(model="artesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"),
        vad=ctx.proc.userdata["vad"],
        turn_handling=TurnHandlingOptions(
            turn_detection=MultilingualModel(),
            preemptive_generation={"enabled": True},
        )
    )

    await session.start(
        agent=MongoAgent(
                        chat_ctx=initial_ctx,
                        user_id=user_id,
                        tenant_id=tenant_id
                        ),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_L
                )
            )
        )
    )
    await ctx.connect()



if __name__ == "__main__":
    cli.run_app(server)