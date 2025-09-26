from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.workflow import Context
from llama_index.llms.ollama import Ollama
from llama_index.core.tools import FunctionTool
from llama_index.core import Settings
from llama_index.core.agent.workflow import AgentStream
import asyncio

from project.rag import Multimodel_RAG

multimodel_rag = Multimodel_RAG()
text_engine, image_engine = multimodel_rag.get_retrieval_engine()

def query_kb(query: str) -> str:
    """Query from knowledge base - clean version"""
    res = str(text_engine.query(query))
    return res

llm = Ollama(
    model="llama3",
    request_timeout=120.0,
    temperature=0.1
)

Settings.llm = llm
search_tool = FunctionTool.from_defaults(fn=query_kb)

async def main():
    print("🦙 LlamaIndex Agent with Ollama")
    print("=" * 40)

    agent = ReActAgent(
        tools=[search_tool],
        llm=llm,
        verbose=False,  # Turn off verbose to reduce debug output
    )
    ctx = Context(agent)

    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("👋 Goodbye!")
                break
            
            if not user_input:
                continue
            
            print("🤖 Agent: ", end="", flush=True)
            
            # Handle streaming more cleanly
            handler = agent.run(user_input, ctx=ctx)
            response_parts = []
            
            async for ev in handler.stream_events():
                if isinstance(ev, AgentStream):
                    print(f"{ev.delta}", end="", flush=True)
                    response_parts.append(ev.delta)

            final_response = await handler
            
            # Only print if nothing was streamed
            if not response_parts:
                print(f"{final_response}")
            
            print("\n" + "-" * 50)
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except RuntimeError as e:
        print(str(e))