import os, glob
import chromadb
from chromadb.utils import embedding_functions
from config import CHROMA_PATH, CHROMA_COLLECTION

def build():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    try:
        client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass
    coll = client.create_collection(CHROMA_COLLECTION, embedding_function=ef)

    files = glob.glob("data/sample_docs/*.txt")
    docs, ids, metas = [], [], []
    for f in files:
        text = open(f).read()
        for j, chunk in enumerate(text.split("\n\n")):
            chunk = chunk.strip()
            if len(chunk) < 20:
                continue
            docs.append(chunk)
            ids.append(f"{os.path.basename(f)}-{j}")
            metas.append({"source": os.path.basename(f)})

    coll.add(documents=docs, ids=ids, metadatas=metas)
    print(f"Indexed {len(docs)} chunks into Chroma at {CHROMA_PATH}")

if __name__ == "__main__":
    build()