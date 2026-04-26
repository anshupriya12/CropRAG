import sys
sys.path.insert(0, '.')

from src.vector_store import CropRAGVectorStore

store = CropRAGVectorStore()
results = store.query_patches("What land cover has NDVI 0.72 and VH -14 dB?")
dists = results["distances"][0]
metas = results["metadatas"][0]

print("Distances:", [round(d, 4) for d in dists])
print()
for i, (d, m) in enumerate(zip(dists, metas)):
    sim = round(max(0.0, 1.0 - d / 2.0) * 100, 2)
    name = m.get("class_name", "Unknown")
    print(f"Patch {i+1}: {name:<35} dist={round(d,4)}   sim={sim}%")
