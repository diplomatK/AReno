"""Two-rank CUDA regression for uneven vocabulary shards."""
import os

import torch
import torch.distributed as dist

from areno.accel.cce import cut_logprobs

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
torch.cuda.set_per_process_memory_fraction(0.10, rank)
torch.set_float32_matmul_precision("highest")
dist.init_process_group("nccl")
try:
    for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
        for shift in (0., 32., -32.):
            for target in (0, 128):
                x = torch.ones((1, 1), device="cuda", dtype=dtype, requires_grad=True)
                w = torch.full((129, 1), shift - 32, device="cuda", dtype=dtype)
                w[127 if target == 128 else 128] = shift - 12
                w[target] = shift
                w.requires_grad_()
                y = torch.tensor([target], device="cuda")
                ref = (x @ w.T).float().log_softmax(-1)[:, target]
                dx, dw = torch.autograd.grad(ref.sum(), (x, w))
                sl = slice(0, 128) if rank == 0 else slice(128, 129)
                ws = w[sl].detach().requires_grad_()
                a = cut_logprobs(x, ws, y, vocab_start=rank*128, world_size=2)
                gx, gw = torch.autograd.grad(a.sum(), (x, ws))
                dist.all_reduce(gx)
                torch.testing.assert_close(a, ref, rtol=1e-5, atol=1e-7)
                for actual, expected in ((gx, dx), (gw, dw[sl])):
                    assert (actual.float()-expected.float()).norm() <= tol*expected.float().norm(), (actual, expected)
    print("TP_PASS", rank, flush=True)
finally:
    dist.destroy_process_group()
