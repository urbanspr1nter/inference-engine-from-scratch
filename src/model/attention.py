import numpy as np
import math

CONTEXT_LENGTH = 1024
BLOCK_SIZE = 64


class Attention:
    def __init__(
        self,
        c_attn_w: np.ndarray,
        c_attn_b: np.ndarray,
        c_proj_w: np.ndarray,
        c_proj_b: np.ndarray,
        n_heads: int,
        use_flash_attention: bool = False,
    ):
        self._c_attn_w = c_attn_w
        self._c_attn_b = c_attn_b
        self._c_proj_w = c_proj_w
        self._c_proj_b = c_proj_b

        self._n_heads = n_heads

        self._use_flash_attention = use_flash_attention

    def forward(self, x: np.ndarray):
        seq_len, d_model = x.shape

        Wq = self._c_attn_w[:, :d_model]
        Wk = self._c_attn_w[:, d_model : 2 * d_model]
        Wv = self._c_attn_w[:, 2 * d_model :]

        bq = self._c_attn_b[:d_model]
        bk = self._c_attn_b[d_model : 2 * d_model]
        bv = self._c_attn_b[2 * d_model :]

        Q = x @ Wq + bq
        K = x @ Wk + bk
        V = x @ Wv + bv

        # scaling factor
        d_head = d_model // self._n_heads

        # mask
        allowed_mask = np.tril(np.ones((len(x), len(x)), dtype=bool))

        q_h = Q.reshape(seq_len, self._n_heads, d_head).transpose(1, 0, 2)
        k_h = K.reshape(seq_len, self._n_heads, d_head).transpose(1, 0, 2)
        v_h = V.reshape(seq_len, self._n_heads, d_head).transpose(1, 0, 2)

        # Used for storing outputs as we accumulate
        attn_out = np.zeros((self._n_heads, seq_len, d_head), dtype=x.dtype)

        if self._use_flash_attention:
            for head in range(self._n_heads):
                for i in range(0, seq_len, BLOCK_SIZE):
                    block_q = q_h[head, i : i + BLOCK_SIZE, :]

                    dtype = block_q.dtype
                    running_max = np.full(block_q.shape[0], -np.inf, dtype=dtype)
                    running_sum = np.zeros(block_q.shape[0], dtype=dtype)
                    partial_out = np.zeros((block_q.shape[0], d_head), dtype=dtype)

                    for j in range(0, seq_len, BLOCK_SIZE):
                        if j > i + block_q.shape[0] - 1:
                            break

                        # First, try to compute the softmax, block by block
                        block_k = k_h[
                            head, j : j + BLOCK_SIZE, :
                        ]  # up to (BLOCK_SIZE, d_head)
                        block_v = v_h[
                            head, j : j + BLOCK_SIZE, :
                        ]  # up to (BLOCK_SIZE, d_head)

                        scores_block = (block_q @ block_k.T) / (
                            d_head**0.5
                        )  # up to (BLOCK_SIZE, BLOCK_SIZE)
                        masked = allowed_mask[
                            i : i + BLOCK_SIZE, j : j + BLOCK_SIZE
                        ]  # up to (BLOCK_SIZE, BLOCK_SIZE)
                        scores_block = np.where(
                            masked, scores_block, -np.inf
                        )  # up to (BLOCK_SIZE, BLOCK_SIZE)

                        # These operations result in (BLOCK_SIZE,) shape (normal traditional looking list)
                        tile_max = scores_block.max(axis=1)  # (BLOCK_SIZE,)
                        new_max = np.maximum(running_max, tile_max)  # (BLOCK_SIZE,)

                        # fix up value
                        fixup = np.exp(running_max - new_max)  # up to (BLOCK_SIZE,)

                        running_sum *= fixup  # (BLOCK_SIZE,)

                        # Convert fixup to be (B, d)
                        partial_out *= fixup[:, None]  # (B, 1)

                        tile_weights = np.exp(
                            scores_block - new_max[:, None]
                        )  # (BLOCK_SIZE, BLOCK_SIZE) - (BLOCK_SIZE, 1) -> broadcast and it becomes (BLOCK_SIZE, BLOCK_SIZE)

                        # Sum up the column values for every row (axis=1)
                        running_sum += tile_weights.sum(
                            axis=1
                        )  # (BLOCK_SIZE,) + (BLOCK_SIZE,) -> (BLOCK_SIZE,)

                        # Add to partial out to be used as numerator
                        partial_out += (
                            tile_weights @ block_v
                        )  # (BLOCK_SIZE, BLOCK_SIZE) @ (BLOCK_SIZE, d_head) -> (BLOCK_SIZE, d_head)

                        # Move the reference point forward for the next tile
                        running_max = new_max

                    out = (
                        partial_out / running_sum[:, None]
                    )  # (BLOCK_SIZE, d_head) / (BLOCK_SIZE, 1) -> (BLOCK_SIZE, d_head)

                    attn_out[head, i : i + block_q.shape[0]] = out

            out_h = attn_out

            h = out_h.transpose(1, 0, 2).reshape(seq_len, d_model)

            return h @ self._c_proj_w + self._c_proj_b

        else:
            scores = q_h @ k_h.transpose(0, 2, 1) / (d_head**0.5)

            masked = np.where(allowed_mask, scores, -1e10)

            e = np.exp(masked - masked.max(axis=-1, keepdims=True))

            out = e / e.sum(axis=-1, keepdims=True)

            out_h = out @ v_h

            h = out_h.transpose(1, 0, 2).reshape(seq_len, d_model)

            return h @ self._c_proj_w + self._c_proj_b
