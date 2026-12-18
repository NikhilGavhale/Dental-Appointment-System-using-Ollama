"""
Dental Appointment System — powered by LangGraph + Ollama (local LLM)
"""

from dotenv import load_dotenv
load_dotenv()

import httpx
from langchain_core.messages import AIMessage, HumanMessage, AIMessageChunk
from dental_agent.agent import dental_graph
from dental_agent.agents.info_agent import patient_appointment_response
from dental_agent.config.settings import OLLAMA_BASE_URL

BANNER = """
╔══════════════════════════════════════════════════════════╗
║         Dental Appointment Management System             ║
║         Powered by LangGraph + Ollama (local LLM)        ║
╚══════════════════════════════════════════════════════════╝
Examples:
  • Show available slots for an orthodontist
  • Book patient 1000082 with Emily Johnson using a future available slot
  • Cancel a future appointment listed for patient 1000082
  • Reschedule a future appointment to another available slot
  • What appointments does patient 1000048 have?

Type 'quit' to exit.
"""


def run():
    print(BANNER)
    history = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "bye"}:
            print("Goodbye!")
            break

        history.append(HumanMessage(content=user_input))

        patient_response = patient_appointment_response(history)
        if patient_response is not None:
            print(f"\nAgent: {patient_response}")
            history.append(AIMessage(content=patient_response))
            continue

        print("\nAgent: ", end="", flush=True)
        final_messages = None

        try:
            for event_type, data in dental_graph.stream(
                {"messages": history},
                stream_mode=["messages", "values"],
                config={"recursion_limit": 20},
            ):
                if event_type == "messages":
                    chunk, meta = data
                    # Stream tokens only from the agent (not tool results). Also
                    # skip the supervisor node: its output is routing JSON, which
                    # Ollama returns as plain text rather than a tool call.
                    if (
                        meta.get("langgraph_node") != "supervisor"
                        and isinstance(chunk, AIMessageChunk)
                        and chunk.content
                        and not getattr(chunk, "tool_calls", None)
                    ):
                        print(chunk.content, end="", flush=True)
                elif event_type == "values":
                    final_messages = data.get("messages", [])
        except Exception as exc:
            print(f"\nError: {exc}")
            if isinstance(exc, httpx.ConnectError):
                print(f"Could not reach Ollama at {OLLAMA_BASE_URL}. Is `ollama serve` running?")
            history.pop()  # Remove the HumanMessage to avoid consecutive user messages
            continue

        print()
        if final_messages:
            history = final_messages


if __name__ == "__main__":
    run()
