from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import AIMessageChunk
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
    inference,
    llm,
)
from livekit.plugins import langchain, silero

load_dotenv()

ASSISTANT_INSTRUCTIONS = """You are a helpful AI assistant with access to Zomato Lifeline dashboard.
You can look up the details for any OrderID when asked.
Your responses are concise, to the point, and without any complex formatting or punctuation including emojis, asterisks, or other symbols."""


@tool
def get_order_details(order_id: str) -> str:
    """
    Get the details of an order by its OrderID.
    """
    # Simulate fetching order details from a database or API, will be changed with real implementation after tests
    order_details = {
        "12345": "OrderID: 12345, Status: Delivered, Items: Pizza, Coke",
        "67890": "OrderID: 67890, Status: In Transit, Items: Burger, Fries",
        "54321": "OrderID: 54321, Status: Cancelled, Items: Salad",
    }
    return order_details.get(order_id, "Order not found.")

_agent_graph = create_agent(
    model=AzureChatOpenAI(model="gpt-4-o", temperature=0.3),
    tools=[get_order_details],
)



class LCA(Agent):
    def __init__(self):
        super().__init__(instructions=ASSISTANT_INSTRUCTIONS)

    async def llm_node(self, chat_ctx, tools, model_settings=None):
        state = langchain.LLMAdapter(graph=_agent_graph).chat(
            chat_ctx=chat_ctx, tools=[]
        )
        lc_messages = state._chat_ctx_to_state()
        async for chunk, _metadata in _agent_graph.astream(
            lc_messages, stream_node="messages"
        ):
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                yield llm.ChatChunk(
                    id=chunk.id or "",
                    delta=llm.ChoiceDelta(role="assistant", content=chunk.content),
                )


server = AgentServer()
def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    session = AgentSession(
        stt=inference.STT(model="deepgram/nova-3-general"),
        llm=langchain.LLMAdapter(graph=_agent_graph),
        tts=inference.TTS(model="cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"),
        vad=ctx.proc.userdata["vad"],
    )

    await session.start(agent=LCA(), room=ctx.room)
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(server)