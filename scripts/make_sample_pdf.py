"""Generate sample_docs/it_security_policy.pdf (2 pages) so the PDF path is exercised.

Requires reportlab (dev only): pip install reportlab
"""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

PAGES = [
    [
        "Nile Retail Co. - IT Security Policy (sample document)",
        "",
        "Passwords must be at least 12 characters and are changed every 90 days.",
        "Multi-factor authentication (MFA) is mandatory for email, VPN and the ERP system.",
        "Company laptops use full-disk encryption and lock after 5 minutes of inactivity.",
    ],
    [
        "Incident reporting",
        "",
        "Suspected phishing emails must be reported to security@nile-retail.example",
        "within 1 hour. Lost or stolen devices must be reported to the IT help desk",
        "on extension 4040 immediately so the device can be wiped remotely.",
        "Backups of the ERP database run every night at 2 AM and are kept for 35 days.",
    ],
]


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "sample_docs" / "it_security_policy.pdf"
    c = canvas.Canvas(str(out), pagesize=A4)
    for lines in PAGES:
        y = 800
        for line in lines:
            c.drawString(60, y, line)
            y -= 22
        c.showPage()
    c.save()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
