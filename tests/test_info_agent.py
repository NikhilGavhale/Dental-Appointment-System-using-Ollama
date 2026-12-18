import unittest
from unittest.mock import patch

from langchain_core.messages import HumanMessage

from dental_agent.agents.info_agent import info_agent_node
from dental_agent.models.state import AppointmentState


class InfoAgentPatientLookupTests(unittest.TestCase):
    @patch(
        "dental_agent.agents.info_agent.get_llm",
        side_effect=AssertionError("Patient lookups should not use the LLM."),
    )
    def test_patient_appointments_are_reported_from_csv(self, _get_llm):
        result = info_agent_node(
            AppointmentState(
                messages=[
                    HumanMessage(
                        content="What appointments does patient 1000048 have?"
                    )
                ]
            )
        )

        response = result["final_response"]
        self.assertIn("Patient 1000048 has 22 appointments:", response)
        self.assertIn("05/08/2026 09:00 — Dr. John Doe", response)

    @patch(
        "dental_agent.agents.info_agent.get_llm",
        side_effect=AssertionError("Patient lookups should not use the LLM."),
    )
    def test_empty_patient_lookup_reports_no_appointments(self, _get_llm):
        result = info_agent_node(
            AppointmentState(
                messages=[
                    HumanMessage(
                        content="Show appointments for patient 999999999"
                    )
                ]
            )
        )

        self.assertEqual(
            result["final_response"],
            "I couldn't find any appointments for patient 999999999.",
        )


if __name__ == "__main__":
    unittest.main()
