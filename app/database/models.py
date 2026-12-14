from app.config import get_settings
from app.database.schema_v1 import schema

metadata = schema(get_settings().embedding_dimensions)
users = metadata.tables["users"]
documents = metadata.tables["source_documents"]
passages = metadata.tables["document_passages"]
threads = metadata.tables["chat_threads"]
messages = metadata.tables["chat_messages"]
citations = metadata.tables["message_citations"]
