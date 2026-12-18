from collections.abc import Iterator
from datetime import datetime

import httpx
import pandas as pd
import streamlit as st
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
)

from dental_agent.agent import dental_graph
from dental_agent.agents.info_agent import patient_appointment_response
from dental_agent.config.settings import CSV_PATH, OLLAMA_BASE_URL, OLLAMA_MODEL


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str)
            or (isinstance(block, dict) and isinstance(block.get("text"), str))
        )
    return ""


def _assistant_response(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            answer = _content_text(message.content).strip()
            if answer:
                return answer
    return ""


def _stream_response(
    messages: list[BaseMessage],
    final_messages: list[BaseMessage],
) -> Iterator[str]:
    patient_response = patient_appointment_response(messages)
    if patient_response is not None:
        final_messages[:] = [
            *messages,
            AIMessage(content=patient_response),
        ]
        yield patient_response
        return

    for event_type, data in dental_graph.stream(
        {"messages": messages},
        stream_mode=["messages", "values"],
        config={"recursion_limit": 20},
    ):
        if event_type == "messages":
            chunk, metadata = data
            if (
                isinstance(chunk, AIMessageChunk)
                and metadata.get("langgraph_node") != "supervisor"
                and chunk.content
                and not getattr(chunk, "tool_calls", None)
            ):
                text = _content_text(chunk.content)
                if text:
                    yield text
        elif event_type == "values":
            final_messages[:] = data.get("messages", [])


@st.fragment(run_every="1s")
def _live_clock() -> None:
    now = datetime.now().astimezone()
    offset = now.strftime("%z")
    formatted_offset = f"{offset[:3]}:{offset[3:]}" if offset else ""
    st.caption(
        f"Local date and time: {now:%A, %B %d, %Y} · "
        f"{now:%I:%M:%S %p} (UTC{formatted_offset})"
    )


@st.fragment(run_every="5s")
def _availability_panel() -> None:
    st.subheader("Live availability")
    st.caption(
        "Demo weekday slots, 9 AM–5 PM in 30-minute intervals. "
        "Only future slots are shown; the list refreshes every 5 seconds."
    )

    st.button("Refresh now", key="refresh_availability")

    try:
        appointments = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        st.error(f"Appointment data was not found at {CSV_PATH}.")
        return
    except pd.errors.EmptyDataError:
        st.error("The appointment CSV is empty.")
        return
    except pd.errors.ParserError as exc:
        st.error(f"Could not read the appointment CSV: {exc}")
        return

    appointments.columns = appointments.columns.str.strip()
    required_columns = {
        "date_slot",
        "specialization",
        "doctor_name",
        "is_available",
    }
    missing_columns = required_columns.difference(appointments.columns)
    if missing_columns:
        st.error(
            "The appointment CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
        return

    try:
        appointments["date_slot"] = pd.to_datetime(
            appointments["date_slot"],
            format="mixed",
            dayfirst=False,
        )
    except (TypeError, ValueError) as exc:
        st.error(f"The appointment CSV contains an invalid date: {exc}")
        return

    appointments["is_available"] = (
        appointments["is_available"].astype(str).str.strip().str.upper() == "TRUE"
    )
    appointments["specialization"] = (
        appointments["specialization"].astype(str).str.strip().str.lower()
    )
    appointments["doctor_name"] = (
        appointments["doctor_name"].astype(str).str.strip().str.title()
    )

    upcoming = appointments["date_slot"] >= pd.Timestamp.now()
    open_slots = appointments.loc[appointments["is_available"] & upcoming].copy()
    open_slots = open_slots.sort_values("date_slot")
    specialties = ["All specialties"] + sorted(
        open_slots["specialization"].dropna().unique().tolist()
    )
    selected_specialty = st.selectbox(
        "Filter by specialty",
        specialties,
        format_func=lambda value: (
            value.replace("_", " ").title()
            if value != "All specialties"
            else value
        ),
        key="availability_specialty",
    )
    if selected_specialty != "All specialties":
        open_slots = open_slots.loc[
            open_slots["specialization"] == selected_specialty
        ]

    count_column, specialty_column = st.columns(2)
    count_column.metric("Open slots", len(open_slots))
    specialty_column.metric(
        "Specialties",
        open_slots["specialization"].nunique(),
    )

    if open_slots.empty:
        st.info("No open slots match this filter.")
    else:
        display_slots = open_slots[
            ["date_slot", "doctor_name", "specialization"]
        ].copy()
        display_slots["date_slot"] = display_slots["date_slot"].dt.strftime(
            "%b %d, %Y %I:%M %p"
        )
        display_slots = display_slots.rename(
            columns={
                "date_slot": "Date and time",
                "doctor_name": "Doctor",
                "specialization": "Specialty",
            }
        )
        st.dataframe(
            display_slots,
            hide_index=True,
            height=360,
        )

    st.caption(f"Last refreshed at {datetime.now().strftime('%H:%M:%S')}.")


st.set_page_config(
    page_title="Dental Appointment Assistant",
    page_icon="🦷",
    layout="wide",
)
st.markdown(
    """
    <style>
    .stMainBlockContainer {
        max-width: 1300px;
        padding-top: 2rem;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(120, 130, 150, 0.18);
        border-radius: 1rem;
        padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "graph_messages" not in st.session_state:
    st.session_state.graph_messages = []

with st.sidebar:
    st.title("🦷 Dental Care")
    st.caption("Your local AI appointment assistant")
    st.divider()
    st.caption(f"**Model:** `{OLLAMA_MODEL}`")
    st.caption(f"**Ollama:** `{OLLAMA_BASE_URL}`")
    st.divider()
    st.markdown("**Try asking**")
    st.markdown(
        "- Show available slots for an orthodontist\n"
        "- What appointments does patient 1000048 have?\n"
        "- Book patient 1000082 with Emily Johnson using a future slot from the calendar"
    )
    if st.button("Start a new conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.graph_messages = []
        st.rerun()

st.title("Dental Appointment Assistant")
st.markdown(
    "Check availability, manage appointments, and ask questions about your dental care."
)
st.caption("Powered by LangGraph and your local Ollama model.")
_live_clock()

chat_column, availability_column = st.columns([1.3, 1], gap="large")
with chat_column:
    st.subheader("Assistant")
    for entry in st.session_state.chat_history:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])

    prompt = st.chat_input("Ask about appointments, doctors, or available slots")
    if prompt and prompt.strip():
        prompt = prompt.strip()
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        request_messages = [
            *st.session_state.graph_messages,
            HumanMessage(content=prompt),
        ]
        final_messages: list[BaseMessage] = []
        with st.chat_message("assistant"):
            try:
                with st.spinner("Working on your request..."):
                    streamed_answer = st.write_stream(
                        _stream_response(request_messages, final_messages)
                    )
            except httpx.ConnectError:
                st.error(
                    f"Could not reach Ollama at {OLLAMA_BASE_URL}. "
                    "Make sure Ollama is running."
                )
            except httpx.HTTPStatusError as exc:
                st.error(
                    f"Ollama returned an HTTP {exc.response.status_code} error: {exc}"
                )
            else:
                answer = _assistant_response(final_messages)
                if answer and final_messages:
                    if not isinstance(streamed_answer, str) or not streamed_answer.strip():
                        st.markdown(answer)
                    st.session_state.graph_messages = final_messages
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": answer}
                    )
                else:
                    st.error("The assistant finished without returning a text response.")

with availability_column:
    _availability_panel()
