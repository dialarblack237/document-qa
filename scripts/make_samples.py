"""Generate the three FICTIONAL sample PDFs into samples/ (needs reportlab).

Every company, product and policy below is invented for demonstration.
Run:  python scripts/make_samples.py
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "samples"
NOTE = "FICTIONAL SAMPLE DOCUMENT - invented for the docqa demo; not a real policy, product or company."

DOCS = {
    "leave_policy.pdf": ("Harbourline Trading Ltd - Employee Leave Policy", [
        ("1. Annual leave", [
            "Full-time employees receive 24 days of paid annual leave per calendar year. Leave accrues at 2 days per month worked.",
            "Up to 5 unused days may be carried over into the next year and must be used by 31 March, after which they expire.",
            "Requests for more than 5 consecutive days must be approved at least 4 weeks in advance by the line manager. Public holidays are not deducted from annual leave.",
        ]),
        ("2. Sick leave", [
            "Employees receive 10 days of paid sick leave per year. A medical certificate is required for absences longer than 3 consecutive days.",
            "Employees must notify their manager before 9:30 on the first day of absence. Unused sick leave does not carry over and is never paid out.",
            "For illness lasting more than 30 days, Human Resources will agree a phased return-to-work plan with the employee.",
        ]),
        ("3. Parental and other leave", [
            "The birth parent receives 16 weeks of fully paid parental leave. The other parent receives 6 weeks of paid leave, which must be taken within 6 months of the birth.",
            "Bereavement leave is 5 days for the death of an immediate family member and 2 days for an extended family member.",
            "After 2 years of service an employee may request unpaid leave of up to 3 months, subject to approval by a director. Employees also receive 3 paid study days per year for approved exams.",
        ]),
        ("4. Remote work", [
            "Employees may work remotely up to 2 days per week. Core hours, when everyone must be reachable, are 10:00 to 15:00.",
            "Each employee receives a home-office stipend of 150 euros per year. Company equipment must be returned within 14 days after leaving the company.",
        ]),
    ]),
    "airpure_manual.pdf": ("Solenne AirPure 300 - User Manual", [
        ("1. Safety and box contents", [
            "Place the purifier at least 30 cm away from walls and curtains. Do not use it outdoors or in a bathroom, and never block the air outlet.",
            "The box contains the AirPure 300 unit, a pre-installed HEPA H13 filter, a remote control, a 1.8 m power cable and a quick-start card. The unit covers rooms up to 35 square metres.",
        ]),
        ("2. Setup and controls", [
            "Plug in the unit and press the power button for 1 second. Fan speeds range from 1 to 4. Auto mode adjusts the fan using the built-in particle sensor.",
            "Sleep mode dims the display and runs the fan at 22 dB. To pair with the app, hold the Wi-Fi button for 5 seconds until the light blinks blue; only 2.4 GHz networks are supported.",
            "To activate the child lock, hold the lock button for 3 seconds.",
        ]),
        ("3. Maintenance", [
            "Replace the HEPA filter every 6 months, or as soon as the filter light turns red. Reset the filter counter by holding the reset button for 3 seconds.",
            "Clean the pre-filter mesh every 2 weeks with a vacuum cleaner. Never wash the HEPA filter with water. Wipe the particle sensor with a dry cotton swab every 3 months.",
        ]),
        ("4. Troubleshooting and warranty", [
            "Error E1 means the fan is blocked, E2 means the sensor is dirty, and E3 means the filter is missing. A faint smell during the first 24 hours of use is normal.",
            "To restore factory settings, hold the power and Wi-Fi buttons together for 10 seconds. The warranty lasts 2 years from the purchase date and covers manufacturing defects but not filters.",
            "Contact support at support@solenne.example for warranty claims.",
        ]),
    ]),
    "shipping_faq.pdf": ("Tamarind Goods - Shipping and Returns FAQ", [
        ("1. Delivery times and costs", [
            "Standard shipping takes 3 to 5 business days and costs 4.90 euros; orders above 50 euros ship free. Express shipping takes 1 to 2 business days and costs 9.90 euros.",
            "Orders placed before 14:00 on a business day are dispatched the same day. Express delivery is not available to PO boxes.",
            "We deliver to 28 European countries. Orders outside the EU take 7 to 12 business days, and the recipient pays any customs duties.",
        ]),
        ("2. Tracking and delivery problems", [
            "A tracking number is emailed as soon as your parcel is dispatched. Tracking updates can take up to 24 hours to appear.",
            "If a parcel has not arrived 10 business days after dispatch, contact support and we will open an investigation with the courier. For a damaged parcel, send photos within 48 hours of delivery.",
            "The delivery address can only be changed within 2 hours of ordering and before dispatch. After 3 failed delivery attempts the courier holds the parcel for 7 days at a pickup point.",
        ]),
        ("3. Returns and refunds", [
            "You have 30 days to return unused items in their original packaging. The return label is free for orders within the EU; customers outside the EU pay return postage.",
            "Refunds are issued to the original payment method within 5 business days after the returned parcel is received.",
            "Items marked Final Sale and gift cards cannot be returned or refunded.",
        ]),
    ]),
}


def build(name: str, title: str, sections: list) -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(OUT / name), pagesize=A4, title=title, author="docqa sample generator")
    flow = []
    for i, (head, paras) in enumerate(sections):
        if i:
            flow.append(PageBreak())
        if i == 0:
            flow += [Paragraph(title, styles["Title"]), Paragraph(NOTE, styles["Italic"]), Spacer(1, 12)]
        flow.append(Paragraph(head, styles["Heading2"]))
        for para in paras:
            flow += [Paragraph(para, styles["BodyText"]), Spacer(1, 6)]
    doc.build(flow)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for n, (t, s) in DOCS.items():
        build(n, t, s)
        print("wrote", OUT / n)
