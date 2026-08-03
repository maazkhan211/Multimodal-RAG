"""Shared test fixtures."""

import io

import fitz
from PIL import Image


def sample_pdf() -> bytes:
    image_buffer = io.BytesIO()
    Image.new("RGB", (200, 100), "#336699").save(image_buffer, "PNG")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Quarterly revenue report. Q3 delivered the strongest growth.")
    page.insert_image(fitz.Rect(50, 100, 300, 230), stream=image_buffer.getvalue())
    for x in (50, 175, 300):
        page.draw_line((x, 280), (x, 360))
    for y in (280, 320, 360):
        page.draw_line((50, y), (300, y))
    page.insert_text((65, 305), "Quarter")
    page.insert_text((190, 305), "Revenue")
    page.insert_text((65, 345), "Q3")
    page.insert_text((190, 345), "$12m")
    pdf = doc.tobytes()
    doc.close()
    return pdf
