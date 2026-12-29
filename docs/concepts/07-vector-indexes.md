# 7. Vector Indexes

- **Pillar:** Retrieval & Knowledge
- **Implementation in this repo:** [`vector_indexes.py`](../../01-enterprise-knowledge-rag/src/enterprise_rag/vector_indexes.py)

## 1. How does it work?
Data structures trading recall, latency, and RAM: Flat scans every vector (exact), HNSW traverses a multi-layer proximity graph, IVF searches only top `nprobe` k-means clusters, and PQ compresses vectors into byte codes.

## 2. Why is it needed?
Brute-force Flat search is `O(N)` and becomes too slow at hundreds of thousands or millions of vectors.

## 3. When should you use it?
Use Flat under ~10K-50K vectors. Use HNSW for low-latency high-recall production search. Use IVF/PQ when RAM cost dominates at massive scale.

## 4. What are its limitations and trade-offs?
HNSW has the highest RAM footprint and slow index build; IVF requires tuning `nlist`/`nprobe`; PQ introduces quantization error and lower recall unless paired with rescoring.
