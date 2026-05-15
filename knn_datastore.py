"""
kNN Datastore — builds and searches the key-value store used by kNN-KD.

Steps (from paper Section 2.2):
  1. Build datastore: keys = encoder-decoder hidden states, values = ground-truth tokens
  2. kNN search in advance: for each training context, retrieve k nearest neighbors
  3. Compute kNN distribution to use as teacher

Requires: faiss  (pip install faiss-gpu  or  faiss-cpu)
"""

import os
import math
import numpy as np
import torch
import torch.nn.functional as F

try:
    import faiss

    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print(
        "WARNING: faiss not found. Install with: pip install faiss-gpu (or faiss-cpu)."
        " kNN-KD will be disabled."
    )


class KNNDatastore:
    """
    Manages the kNN datastore for kNN-KD.

    Args:
        embed_dim:   Dimensionality of decoder hidden states (keys).
        datastore_size: Upper bound on number of entries (pre-allocate).
        k:           Number of nearest neighbours to retrieve.
        temperature: Temperature τ for kNN distribution (Eq. 7).
        use_gpu:     Use GPU-accelerated FAISS index.
        save_dir:    Directory to save/load datastore files.
    """

    def __init__(
        self,
        embed_dim: int,
        datastore_size: int = 5_000_000,
        k: int = 8,
        temperature: float = 10.0,
        use_gpu: bool = False,
        save_dir: str = "./datastore",
    ):
        self.embed_dim = embed_dim
        self.datastore_size = datastore_size
        self.k = k
        self.temperature = temperature
        self.use_gpu = use_gpu
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Memory-mapped arrays for large datastores (avoids OOM)
        self.keys_path = os.path.join(save_dir, "keys.npy")
        self.vals_path = os.path.join(save_dir, "vals.npy")
        self.index_path = os.path.join(save_dir, "faiss.index")

        self.keys = None
        self.vals = None
        self.index = None
        self._n_added = 0

    # ------------------------------------------------------------------
    # Step 1: Datastore Building  (Eq. 6)
    # ------------------------------------------------------------------

    def init_storage(self):
        """Allocate memory-mapped arrays for keys and values."""
        self.keys = np.memmap(
            self.keys_path,
            dtype=np.float32,
            mode="w+",
            shape=(self.datastore_size, self.embed_dim),
        )
        self.vals = np.memmap(
            self.vals_path,
            dtype=np.int64,
            mode="w+",
            shape=(self.datastore_size,),
        )
        self._n_added = 0
        print(f"[KNNDatastore] Allocated storage for {self.datastore_size} entries.")

    def add(self, keys: torch.Tensor, values: torch.Tensor):
        """
        Add a batch of (key, value) pairs to the datastore.

        Args:
            keys:   [N, D] float tensor — decoder hidden states
            values: [N]    long  tensor — ground-truth token ids
        """
        # L2-normalize keys so distances are in [0, 2] range, making
        # temperature τ=10 meaningful (avoids exp(-d/τ) underflow).
        keys = torch.nn.functional.normalize(keys.detach().float(), dim=-1)
        keys_np = keys.cpu().numpy()
        vals_np = values.detach().cpu().numpy().astype(np.int64)

        n = keys_np.shape[0]
        end = self._n_added + n

        if end > self.datastore_size:
            # Trim to fit
            n = self.datastore_size - self._n_added
            keys_np = keys_np[:n]
            vals_np = vals_np[:n]
            end = self.datastore_size

        self.keys[self._n_added: end] = keys_np
        self.vals[self._n_added: end] = vals_np
        self._n_added += n

    def build_index(self, use_ivf: bool = True, nlist: int = None):
        """
        Build FAISS index from stored keys.
        Uses IVFFlat (approximate) by default for fast CPU search;
        falls back to exact FlatL2 for small datastores.
        """
        if not FAISS_AVAILABLE:
            raise RuntimeError("faiss is required to build the index.")

        n = self._n_added
        print(f"[KNNDatastore] Building FAISS index over {n} entries ...")
        keys = np.array(self.keys[:n], dtype=np.float32)

        # Use IVFFlat for large datastores — ~50x faster than FlatL2 on CPU
        # Requires at least 39*nlist training vectors
        min_for_ivf = 10_000
        if use_ivf and n >= min_for_ivf:
            if nlist is None:
                nlist = min(int(math.sqrt(n)), 2048)
            quantizer = faiss.IndexFlatL2(self.embed_dim)
            index = faiss.IndexIVFFlat(quantizer, self.embed_dim, nlist,
                                       faiss.METRIC_L2)
            print(f"[KNNDatastore] Training IVFFlat index (nlist={nlist})...")
            index.train(keys)
            index.add(keys)
            # nprobe=32 balances speed/recall (exact needs nprobe=nlist)
            index.nprobe = min(32, nlist)
        else:
            index = faiss.IndexFlatL2(self.embed_dim)
            index.add(keys)

        self.index = index
        self._save_index()
        print(f"[KNNDatastore] Index built with {index.ntotal} vectors.")

    def _save_index(self):
        if self.use_gpu:
            cpu_index = faiss.index_gpu_to_cpu(self.index)
        else:
            cpu_index = self.index
        faiss.write_index(cpu_index, self.index_path)
        print(f"[KNNDatastore] Index saved to {self.index_path}")

    def load_index(self):
        """Load a previously built FAISS index from disk."""
        if not FAISS_AVAILABLE:
            raise RuntimeError("faiss is required.")
        print(f"[KNNDatastore] Loading index from {self.index_path} ...")
        cpu_index = faiss.read_index(self.index_path)
        if self.use_gpu:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
        else:
            self.index = cpu_index

        # Load stored keys/values
        self.keys = np.memmap(
            self.keys_path, dtype=np.float32, mode="r",
            shape=(self.datastore_size, self.embed_dim),
        )
        self.vals = np.memmap(
            self.vals_path, dtype=np.int64, mode="r",
            shape=(self.datastore_size,),
        )
        print(f"[KNNDatastore] Loaded index with {self.index.ntotal} entries.")

    # ------------------------------------------------------------------
    # Step 2: kNN Search in Advance  (Eq. 7)
    # ------------------------------------------------------------------

    def retrieve(self, queries: torch.Tensor):
        """
        For each query vector, retrieve k nearest neighbours.

        Args:
            queries: [N, D] tensor of query vectors (decoder hidden states)

        Returns:
            distances: [N, k] float32 — squared L2 distances
            values:    [N, k] int64  — ground-truth token ids of neighbours
        """
        if self.index is None:
            raise RuntimeError("Call build_index() or load_index() first.")

        # Normalize query vectors to match normalized keys in the datastore
        queries_norm = torch.nn.functional.normalize(
            queries.detach().float(), dim=-1
        )
        q_np = queries_norm.cpu().numpy()
        distances, indices = self.index.search(q_np, self.k)

        # Map indices to token values
        retrieved_vals = self.vals[indices]  # [N, k]

        return (
            torch.from_numpy(distances).float(),
            torch.from_numpy(retrieved_vals).long(),
        )

    # ------------------------------------------------------------------
    # Step 3: kNN Distribution  (Eq. 8 & 9)
    # ------------------------------------------------------------------

    def compute_knn_distribution(
        self,
        distances: torch.Tensor,
        retrieved_vals: torch.Tensor,
        vocab_size: int,
    ) -> torch.Tensor:
        """
        Convert retrieved (distance, token) pairs into a distribution over vocabulary.

        p_kNN(y | x, y<i) ∝ Σ_{(k_j, v_j)} I[y=v_j] * exp(-d_j / τ)

        Args:
            distances:      [N, k] squared L2 distances
            retrieved_vals: [N, k] token ids
            vocab_size:     V

        Returns:
            knn_probs: [N, V] normalised probability distribution
        """
        device = distances.device if distances.is_cuda else torch.device("cpu")

        # Compute unnormalized scores: exp(-d / τ)
        scores = torch.exp(-distances / self.temperature)  # [N, k]

        # Scatter into vocabulary distribution
        N = distances.shape[0]
        knn_dist = torch.zeros(N, vocab_size, dtype=torch.float32)
        knn_dist.scatter_add_(
            dim=1,
            index=retrieved_vals.long(),
            src=scores,
        )

        # Normalize
        knn_dist = knn_dist / (knn_dist.sum(dim=-1, keepdim=True) + 1e-9)
        return knn_dist.to(device)

    # ------------------------------------------------------------------
    # kNN-KD Loss  (Eq. 8 in paper)
    # ------------------------------------------------------------------

    def knn_kd_loss(
        self,
        queries: torch.Tensor,
        model_log_probs: torch.Tensor,
        vocab_size: int,
        pad_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Full kNN-KD loss: L_kNN-KD = -Σ p^T_kNN * log p_MT

        Args:
            queries:         [N, D]  decoder hidden states for current batch
            model_log_probs: [N, V]  log-softmax output of MT model
            vocab_size:      V
            pad_mask:        [N]     bool mask — True where position is padding

        Returns:
            scalar loss
        """
        distances, retrieved_vals = self.retrieve(queries)
        knn_probs = self.compute_knn_distribution(
            distances, retrieved_vals, vocab_size
        ).to(model_log_probs.device)

        # Cross-entropy: -Σ p_kNN * log p_MT
        loss = -(knn_probs * model_log_probs).sum(dim=-1)  # [N]

        if pad_mask is not None:
            loss = loss.masked_fill(pad_mask, 0.0)
            n_valid = (~pad_mask).sum().clamp(min=1)
            loss = loss.sum() / n_valid
        else:
            loss = loss.mean()

        return loss
