import pymupdf

from pathlib import Path


class ImageProcessor:

    def __init__(self, output_directory: str):

        self.output_directory = Path(output_directory)

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    def extract_images(
        self,
        pdf_path: str,
        document_id: str,
    ) -> list:

        pdf = pymupdf.open(pdf_path)

        images = []

        for page_index, page in enumerate(pdf):

            page_number = page_index + 1

            image_list = page.get_images(full=True)

            for image_index, image in enumerate(image_list):

                xref = image[0]

                base_image = pdf.extract_image(xref)

                image_bytes = base_image["image"]

                extension = base_image["ext"]

                image_id = (
                    f"{document_id}_"
                    f"p{page_number}_"
                    f"img{image_index}"
                )

                image_path = (
                    self.output_directory /
                    f"{image_id}.{extension}"
                )

                with open(image_path, "wb") as f:
                    f.write(image_bytes)

                images.append(
                    {
                        "document_id": document_id,
                        "page_number": page_number,
                        "image_id": image_id,
                        "image_path": str(image_path),
                    }
                )

        pdf.close()

        return images