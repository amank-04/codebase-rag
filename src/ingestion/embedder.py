from FlagEmbedding import FlagModel
from core.config import Config

def encoder(text: list[str] | str):
    model = FlagModel("BAAI/bge-base-en-v1.5",
                      batch_size=Config.embed_batch_size)

    return model.encode(text)
