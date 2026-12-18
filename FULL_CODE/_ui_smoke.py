"""Headless smoke test: run every Saffron Pulse page through Streamlit's
AppTest so runtime errors surface locally, not on the cloud deployment."""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["Home", "Overview", "Store intelligence", "Emerging alerts",
         "Feedback explorer", "Action centre", "Regional reports",
         "Model trust centre", "Ingest"]

at = AppTest.from_file(str(ROOT / "FULL_CODE" / "app.py"), default_timeout=240)
at.run()
assert not at.exception, f"default page raised: {at.exception}"
for page in PAGES[1:]:
    target = None
    for sc in at.segmented_control:
        if "Navigate" in (sc.label or ""):
            target = sc
            break
    if target is None:
        raise SystemExit("navigate segmented control not found")
    target.set_value(page)
    at.run()
    assert not at.exception, f"{page} raised: {at.exception}"
    print("page OK:", page)
print("UI SMOKE PASSED")
