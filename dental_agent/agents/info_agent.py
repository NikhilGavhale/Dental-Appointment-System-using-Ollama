import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage
from langgraph.prebuilt import ToolNode
from dental_agent.llm import get_llm
from dental_agent.models.state import AppointmentState
from dental_agent.tools.csv_reader import (
    get_available_slots,
    get_patient_appointments,
    check_slot_availability,
    list_doctors_by_specialization,
)
from dental_agent.utils import sanitize_messages

INFO_TOOLS = [
    get_available_slots,
    get_patient_appointments,
    check_slot_availability,
    list_doctors_by_specialization,
]

PATIENT_LOOKUP_PATTERN = re.compile(
    r"\bpatient(?:\s+(?:id|number))?\s*[:#]?\s*(\d+)\b",
    re.IGNORECASE,
)

INFO_SYSTEM = """You are the Information Agent for a dental appointment system.

Your role is to answer queries about doctor availability, schedules, and appointment status.

## Available Tools
- get_available_slots(specialization, doctor_name, date_filter) — find open slots
- get_patient_appointments(patient_id) — look up a patient's bookings
- check_slot_availability(doctor_name, date_slot) — verify a specific slot
- list_doctors_by_specialization(specialization) — list doctors in a specialty

## Guidelines
1. Use tools to fetch real data. Never invent slot times or doctor names.
2. If the user has not provided enough parameters, ask a focused clarifying question.
3. Present results in a clear, friendly, numbered list.
4. Valid specializations: general_dentist, oral_surgeon, orthodontist, cosmetic_dentist, prosthodontist, pediatric_dentist, emergency_dentist.
5. After answering, ask if the user needs anything else.

## Date Format
All dates follow M/D/YYYY H:MM format (e.g., 5/10/2026 9:00).
"""

INFO_PROMPT = ChatPromptTemplate.from_messages([
    ("system", INFO_SYSTEM),
    ("placeholder", "{messages}"),
])

info_tool_node = ToolNode(tools=INFO_TOOLS)


def patient_appointment_response(messages: list) -> str | None:
    latest_user_message = next(
        (message for message in reversed(messages) if message.type == "human"),
        None,
    )
    if latest_user_message is None or not isinstance(latest_user_message.content, str):
        return None

    content = latest_user_message.content
    if not re.search(r"\b(?:appointments?|bookings?)\b", content, re.IGNORECASE):
        return None

    patient_match = PATIENT_LOOKUP_PATTERN.search(content)
    if patient_match is None:
        return None

    patient_id = patient_match.group(1)
    appointments = get_patient_appointments.invoke({"patient_id": patient_id})
    if not appointments:
        return f"I couldn't find any appointments for patient {patient_id}."

    appointment_lines = [
        (
            f"- {appointment['date_slot']} — "
            f"Dr. {appointment['doctor_name'].title()} "
            f"({appointment['specialization'].replace('_', ' ').title()})"
        )
        for appointment in appointments
    ]
    count = len(appointments)
    label = "appointment" if count == 1 else "appointments"
    return (
        f"Patient {patient_id} has {count} {label}:\n"
        + "\n".join(appointment_lines)
    )


def info_agent_node(state: AppointmentState) -> dict:
    patient_response = patient_appointment_response(state["messages"])
    if patient_response is not None:
        return {
            "messages": [AIMessage(content=patient_response)],
            "final_response": patient_response,
        }

    llm = get_llm().bind_tools(INFO_TOOLS)

    chain = INFO_PROMPT | llm
    response = chain.invoke({"messages": sanitize_messages(state["messages"])})
    return {
        "messages": [response],
        "final_response": response.content if not response.tool_calls else None,
    }
