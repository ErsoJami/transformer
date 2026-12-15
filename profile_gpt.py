from gpt import GPT
import torch
from kv_cache import KVCache

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpt = GPT(block_size=4096).to(device)
gpt.eval()
data = torch.randint(0, 1024, (1, 4096), dtype=torch.long).to(device)
with torch.inference_mode():
    with torch.inference_mode():
        for _ in range(5):
            gpt(data)
        torch.cuda.synchronize()

    torch.cuda.nvtx.range_push("FULL")

    gpt(data)
    torch.cuda.synchronize()

    torch.cuda.nvtx.range_pop()
    with torch.inference_mode():
            for _ in range(5):
                kv_cache = KVCache(6, 1, 12, 4096, 64, torch.device("cuda"))
                gpt(data[:, :4095], kv_cache)
            torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("PREFILL")

    kv_cache = KVCache(6, 1, 12, 4096, 64, torch.device("cuda"))
    gpt(data[:, :4095], kv_cache)
    torch.cuda.synchronize()

    torch.cuda.nvtx.range_pop()

    with torch.inference_mode():
        
        for _ in range(5):
            gpt(data[:, 4095:], kv_cache)
            kv_cache.seq_len -= 1
        torch.cuda.synchronize()

    torch.cuda.nvtx.range_push("DECODE")

    gpt(data[:, 4095:], kv_cache)
    torch.cuda.synchronize()

    torch.cuda.nvtx.range_pop()