import pymupdf

from pathlib import Path
from typing import List


class PDFProcessor:

    def extract_pages(self, pdf_path: str) -> List[dict]:

        pdf_path = Path(pdf_path)

        document = pymupdf.open(pdf_path)

        pages = []

        for page_index, page in enumerate(document):

            text = page.get_text("text")

            pages.append(
                {
                    "page_number": page_index + 1,
                    "text": text.strip(),
                }
            )

        document.close()

        return pages