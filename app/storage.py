from pathlib import PurePosixPath
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from supabase import acreate_client

from app.config import get_settings
from app.database.models import citations, documents, messages, threads


async def signed_citation_pdf(
    db: AsyncSession, user_id: UUID, citation_id: UUID
) -> str:
    """Issue a short-lived URL for a PDF cited in the caller's own history."""
    query = (
        select(documents.c.file_path, citations.c.pdf_page)
        .select_from(
            citations.join(messages)
            .join(threads)
            .join(documents, documents.c.id == citations.c.document_id)
        )
        .where(threads.c.user_id == user_id, citations.c.id == citation_id)
    )
    path, page = (await db.execute(query)).one()
    if (
        not path.strip()
        or PurePosixPath(path).is_absolute()
        or ".." in path.replace("\\", "/").split("/")
    ):
        raise ValueError("Expected a private bucket object key")
    settings = get_settings()
    client = await acreate_client(
        settings.supabase_url, settings.supabase_service_role_key.get_secret_value()
    )
    try:
        signed = await client.storage.from_(settings.supabase_pdf_bucket).create_signed_url(
            path, 60
        )
    finally:
        for http_client in (
            getattr(getattr(client, "_storage", None), "_client", None),
            getattr(getattr(client, "auth", None), "_http_client", None),
        ):
            if http_client is not None and hasattr(http_client, "aclose"):
                await http_client.aclose()
    url = signed.get("signedURL")
    if not url:
        raise ValueError("Storage returned an empty signed URL")
    return f"{url}#page={page}"
