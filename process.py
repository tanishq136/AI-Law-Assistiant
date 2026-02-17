import os, re, faiss, pickle, numpy as np
from sentence_transformers import SentenceTransformer
# CPU safety limits

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

BATCH_SIZE = 8
CHUNK_SIZE = 300
OVERLAP = 40

# ---------------- CONFIG ----------------
DATA_PATH = r"data/text/"
INDEX_PATH = "legal_index.faiss"
META_PATH = "metadata.pkl"


# ---------------- MODEL -----------------
model = SentenceTransformer("all-MiniLM-L6-v2")
dim = model.get_sentence_embedding_dimension()

index = faiss.IndexFlatIP(dim)  # cosine similarity
metadata = []

# ---------------- CLEANING ----------------
def clean_md(text):
    text = re.sub(r'!\[.*?\]\(.*?\)', '', text)   # images
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)  # keep link text
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

# ---------------- CHUNKING ----------------
def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    words = text.split()
    step = size - overlap
    for i in range(0, len(words), step):
        yield " ".join(words[i:i+size])

# ---------------- PROCESS ----------------
files = [f for f in os.listdir(DATA_PATH) if f.endswith(".md")]
total_files = len(files)

for i, filename in enumerate(files, start=1):
    with open(os.path.join(DATA_PATH, filename), "r", encoding="utf-8") as f:
        text = clean_md(f.read())

    chunks = list(chunk_text(text))
    if not chunks:
        continue

    vectors = model.encode(
        chunks,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    index.add(np.asarray(vectors, dtype=np.float32))

    for j in range(len(chunks)):
        metadata.append({
            "file": filename,
            "chunk_id": j
        })

    # ---- checkpoints ----
    if i % 1000 == 0:
        print(f"✅ Processed {i}/{total_files} files")

# ---------------- SAVE ----------------
faiss.write_index(index, INDEX_PATH)
with open(META_PATH, "wb") as f:
    pickle.dump(metadata, f)

print(f"🎉 Done! Indexed {total_files} markdown files.")
