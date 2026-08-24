import torch

from PIL import Image
from transformers import CLIPProcessor, CLIPModel

from app.embeddings.base import EmbeddingProvider
from app.config.settings import settings


class CLIPEmbeddingProvider(EmbeddingProvider):

    def __init__(
        self,
        model_name: str = settings.CLIP_MODEL_NAME,
        device: str = settings.DEVICE,
    ):

        self.device = device

        print(f"Loading CLIP model: {model_name}")

        self.model = CLIPModel.from_pretrained(
            model_name
        ).to(device)

        self.processor = CLIPProcessor.from_pretrained(
            model_name
        )

        self.model.eval()

        print("CLIP model loaded successfully.")

    # =====================================================
    # TEXT EMBEDDING
    # =====================================================

    def embed_text(self, text: str) -> list[float]:

        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            # Get the CLIP text encoder output
            outputs = self.model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )

            # Get pooled text representation
            pooled_output = outputs.pooler_output

            # Project it into CLIP's shared embedding space
            features = self.model.text_projection(
                pooled_output
            )

        # Normalize vector
        features = features / features.norm(
            dim=-1,
            keepdim=True
        )

        return features[0].cpu().tolist()

    # =====================================================
    # IMAGE EMBEDDING
    # =====================================================

    def embed_image(
        self,
        image_path: str
    ) -> list[float]:

        image = Image.open(
            image_path
        ).convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            # Get CLIP vision encoder output
            outputs = self.model.vision_model(
                pixel_values=inputs["pixel_values"]
            )

            # Get pooled image representation
            pooled_output = outputs.pooler_output

            # Project into the same CLIP embedding space
            features = self.model.visual_projection(
                pooled_output
            )

        # Normalize vector
        features = features / features.norm(
            dim=-1,
            keepdim=True
        )

        return features[0].cpu().tolist()

    # =====================================================
    # VECTOR DIMENSION
    # =====================================================

    def dimension(self) -> int:

        return self.model.projection_dim