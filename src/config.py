import os
from functools import lru_cache
from pydantic import BaseModel

DEFAULT_KEYFRAME_CONTAINER = "keyframes"


class Settings(BaseModel):
    azure_blob_connection_string: str | None = None
    azure_blob_container: str | None = None
    phi4_endpoint: str | None = None
    phi4_api_key: str | None = None
    render_backend_base_url: str | None = None

    @classmethod
    def load(cls):
        return cls(
            azure_blob_connection_string=os.getenv("AZURE_BLOB_CONNECTION_STRING"),
            azure_blob_container=os.getenv("AZURE_BLOB_CONTAINER") or DEFAULT_KEYFRAME_CONTAINER,
            phi4_endpoint=os.getenv("AZURE_PHI_ENDPOINT"),
            phi4_api_key=os.getenv("AZURE_PHI_API_KEY"),
            render_backend_base_url=os.getenv("RENDER_BACKEND_BASE_URL"),
        )

@lru_cache()
def get_settings():
    return Settings.load()
