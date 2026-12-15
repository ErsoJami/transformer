from gpt import GPT
import torch
from kv_cache import KVCache

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpt = GPT(block_size=4096).to(device)
gpt.eval()
data = torch.randint(0, 1024, (1, 4096), dtype=torch.long).to(device)

with torch.inference_mode():
    kv_cache = KVCache(6, 1, 12, 4096, 64, torch.device("cuda"))
    gpt(data[:, :4095], kv_cache)
    # with torch.inference_mode():
    #     for _ in range(5):
    #         gpt(data[:, 4095:], kv_cache)
    #         kv_cache.seq_len -= 1
    #     torch.cuda.synchronize()


    with torch.inference_mode():
        static_input = data[:, 4095:4096].clone()
        print(static_input.shape, static_input.data_ptr(), kv_cache.seq_len)
    
    torch.cuda.synchronize()


    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_output = gpt(static_input, kv_cache)

    torch.cuda.synchronize()
    print("Cache length:", kv_cache.seq_len)
    print("Output shape:", static_output.shape)

    original = static_output.clone()

    graph.replay()
    torch.cuda.synchronize()

    print("Max diff:", (original - static_output).abs().max().item())
    print("Cache length:", kv_cache.seq_len)
    replay1 = static_output.clone()

    torch.cuda.nvtx.range_push("DECODE")
    graph.replay()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()

    print("Capture vs Replay:", (original - replay1).abs().max().item())
    print("Replay 1 vs Replay 2:", (replay1 - static_output).abs().max().item())
    reference = gpt(data)[:, -1:, :]
    print("Eager vs Graph:", (reference - static_output).abs().max().item())