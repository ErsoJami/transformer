import torch

"""Задача:
1. Проверь, нет ли внутри update() жёсткой зависимости от n_heads=12.
2. Убедись, что кеш принимает k_new и v_new формы [B, 4, T, 64].
3. Проверь, что возвращаемые K/V содержат все накопленные токены, а не только новые.
4. Убедись, что advance() по-прежнему вызывается один раз после прохождения всех слоёв GPT."""
class KVCache:
    def __init__(self, n_layer: int, batch_size: int, n_kv_heads: int, max_seq_len: int, head_dim: int, device: torch.device, dtype = torch.float32) -> None:
        self.n_layer = n_layer
        self.batch_size = batch_size
        self.n_kv_heads = n_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        shape = (n_layer, batch_size, n_kv_heads, max_seq_len, head_dim)
        self.k = torch.empty(shape, dtype=dtype, device=device)
        self.v = torch.empty(shape, dtype=dtype, device=device)
        # self.seq_lens = torch.zeros(batch_size, dtype=torch.long, device=device) # варик 2 будет попом
        self.seq_len = 0
    def update(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor):
        _, _, T, _ = k_new.shape
        if self.seq_len + T > self.max_seq_len:
            raise IndexError("Переполнился кв-кеш")
        self.k[layer_idx, ..., self.seq_len : self.seq_len + T, :] = k_new
        self.v[layer_idx, ..., self.seq_len : self.seq_len + T, :] = v_new
        return self.k[layer_idx, ..., :self.seq_len + T, :], self.v[layer_idx, ..., :self.seq_len + T, :]
    def advance(self, n_tokens: int):
        if n_tokens <= 0:
            raise ValueError("Число токенов должно быть натруальным")
        if self.seq_len + n_tokens > self.max_seq_len:
            raise IndexError("Переполнился кв-кеш")
        self.seq_len += n_tokens
    def reset(self):
        self.seq_len = 0
    
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L, B, H, max_seq_len, D = 2, 1, 4, 16, 8
    kv_cache = KVCache(L, B, H, max_seq_len, D, device=device)

    token_len = 3
    shape = (B, H, token_len, D)
    k_new = torch.rand(shape, device=device)
    v_new = torch.rand(shape, device=device)

    k_new_update, v_new_update = kv_cache.update(0, k_new, v_new)
    assert k_new_update.shape == (1, 4, 3, 8) and v_new_update.shape == (1, 4, 3, 8), "Неправильный размер"
    torch.testing.assert_close(k_new_update, k_new, atol=1e-7, rtol=0)
    torch.testing.assert_close(v_new_update, v_new, atol=1e-7, rtol=0)
    assert kv_cache.seq_len == 0, "Лишнее изменение размерности"

    k_new2 = torch.rand(shape, device=device)
    v_new2 = torch.rand(shape, device=device)

    k_new_update2, v_new_update2 = kv_cache.update(1, k_new2, v_new2)
    assert k_new_update2.shape == (1, 4, 3, 8) and v_new_update2.shape == (1, 4, 3, 8), "Неправильный размер"
    torch.testing.assert_close(k_new_update2, k_new2, atol=1e-7, rtol=0)
    torch.testing.assert_close(v_new_update2, v_new2, atol=1e-7, rtol=0)
    assert kv_cache.seq_len == 0, "Лишнее изменение размерности"
    kv_cache.advance(token_len)
    assert kv_cache.seq_len == token_len, "Oшибка изменение размерности"

    torch.testing.assert_close(kv_cache.k[0, ..., : token_len, :], k_new, atol=1e-7, rtol=0)
    torch.testing.assert_close(kv_cache.v[0, ..., : token_len, :], v_new, atol=1e-7, rtol=0)

    torch.testing.assert_close(kv_cache.k[1, ..., : token_len, :], k_new2, atol=1e-7, rtol=0)
    torch.testing.assert_close(kv_cache.v[1, ..., : token_len, :], v_new2, atol=1e-7, rtol=0)
    print("Все данные коректно хранятся в kv-кеше")

    shape2 = (B, H, 1, D)
    k_new3 = torch.rand(shape2, device=device)
    v_new3 = torch.rand(shape2, device=device)


    k_new_update3, v_new_update3 = kv_cache.update(0, k_new3, v_new3)
    k_new_update4, v_new_update4 = kv_cache.update(1, k_new3, v_new3)
    kv_cache.advance(1)
    assert kv_cache.seq_len == token_len + 1, "Oшибка изменение размерности"
    assert k_new_update3.shape == (1, 4, token_len + 1, 8), "Oшибка изменение размерности"
    assert k_new_update4.shape == (1, 4, token_len + 1, 8), "Oшибка изменение размерности"


    torch.testing.assert_close(kv_cache.k[0, ..., token_len : token_len + 1, :], k_new3, atol=1e-7, rtol=0)
    torch.testing.assert_close(kv_cache.v[0, ..., token_len : token_len + 1, :], v_new3, atol=1e-7, rtol=0)

    torch.testing.assert_close(kv_cache.k[1, ..., token_len : token_len + 1, :], k_new3, atol=1e-7, rtol=0)
    torch.testing.assert_close(kv_cache.v[1, ..., token_len : token_len + 1, :], v_new3, atol=1e-7, rtol=0)

    torch.testing.assert_close(kv_cache.k[0, ..., : token_len, :], k_new, atol=1e-7, rtol=0)
    torch.testing.assert_close(kv_cache.v[0, ..., : token_len, :], v_new, atol=1e-7, rtol=0)

    torch.testing.assert_close(kv_cache.k[1, ..., : token_len, :], k_new2, atol=1e-7, rtol=0)
    torch.testing.assert_close(kv_cache.v[1, ..., : token_len, :], v_new2, atol=1e-7, rtol=0)
    print("Все данные коректно хранятся в kv-кеше")