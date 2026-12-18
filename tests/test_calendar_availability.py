import tempfile
import unittest
from pathlib import Path

import pandas as pd

from dental_agent.tools import csv_reader, csv_writer


class CalendarAvailabilityTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temporary_directory.name) / "appointments.csv"
        self.original_reader_path = csv_reader.CSV_PATH
        self.original_writer_path = csv_writer.CSV_PATH

        today = pd.Timestamp.now().normalize()
        self.past_slot = today - pd.Timedelta(days=1) + pd.Timedelta(hours=9)
        self.future_slot = today + pd.Timedelta(days=1) + pd.Timedelta(hours=9)
        pd.DataFrame(
            [
                [self.past_slot, "orthodontist", "emily johnson", "TRUE", ""],
                [self.future_slot, "orthodontist", "emily johnson", "TRUE", ""],
            ],
            columns=[
                "date_slot",
                "specialization",
                "doctor_name",
                "is_available",
                "patient_to_attend",
            ],
        ).to_csv(self.csv_path, index=False)
        csv_reader.CSV_PATH = str(self.csv_path)
        csv_writer.CSV_PATH = str(self.csv_path)

    def tearDown(self):
        csv_reader.CSV_PATH = self.original_reader_path
        csv_writer.CSV_PATH = self.original_writer_path
        self.temporary_directory.cleanup()

    def test_available_slots_excludes_past_dates(self):
        result = csv_reader.get_available_slots.invoke({})

        self.assertEqual(len(result), 1)
        self.assertEqual(
            result[0]["date_slot"],
            self.future_slot.strftime("%m/%d/%Y %H:%M"),
        )

    def test_past_slot_cannot_be_booked(self):
        result = csv_writer.book_appointment.invoke(
            {
                "patient_id": "1000072",
                "doctor_name": "Emily Johnson",
                "date_slot": self.past_slot.strftime("%m/%d/%Y %H:%M"),
            }
        )

        self.assertFalse(result["success"])
        self.assertIn("past", result["message"])

    def test_past_slot_is_not_reported_as_available(self):
        result = csv_reader.check_slot_availability.invoke(
            {
                "doctor_name": "Emily Johnson",
                "date_slot": self.past_slot.strftime("%m/%d/%Y %H:%M"),
            }
        )

        self.assertTrue(result["found"])
        self.assertFalse(result["is_available"])


if __name__ == "__main__":
    unittest.main()
