"""patch_rms_norm on tiny random Llama and Qwen2 models: same logits and gradients as stock Hugging Face."""
import copy
import unittest

import torch

import fused_rmsnorm_cuda as frn

try:
    import transformers
except Exception:  # missing or incompatible transformers
    transformers = None


def tiny(kind):
    common = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=64)
    if kind == "llama":
        return transformers.LlamaForCausalLM(transformers.LlamaConfig(**common))
    return transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**common))


@unittest.skipIf(transformers is None, "transformers is not installed")
class PatchTest(unittest.TestCase):
    def check(self, kind, device, dtype, tol):
        torch.manual_seed(0)
        stock = tiny(kind).to(device=device, dtype=dtype)
        fused = frn.patch_rms_norm(copy.deepcopy(stock))
        ids = torch.randint(0, 128, (2, 16), device=device)
        out_s, out_f = stock(input_ids=ids, labels=ids), fused(input_ids=ids, labels=ids)
        torch.testing.assert_close(out_f.logits, out_s.logits, rtol=tol, atol=tol)
        out_s.loss.backward()
        out_f.loss.backward()
        for (name, a), (_, b) in zip(stock.named_parameters(), fused.named_parameters()):
            torch.testing.assert_close(b.grad, a.grad, rtol=tol * 10, atol=tol * 10, msg=lambda m: f"{name}: {m}")
        calls = sum(1 for m in fused.modules() if "RMSNorm" in type(m).__name__ and "forward" in vars(m))
        self.assertEqual(calls, 2 * 2 + 1)  # input + post-attention per layer, plus the final norm

    def test_llama_and_qwen2_cpu(self):
        for kind in ("llama", "qwen2"):
            self.check(kind, "cpu", torch.float32, 1e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
    def test_llama_and_qwen2_cuda_bf16(self):
        for kind in ("llama", "qwen2"):
            self.check(kind, "cuda", torch.bfloat16, 3e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
    def test_cuda_graph_replay_of_patched_model(self):
        torch.manual_seed(0)
        model = frn.patch_rms_norm(tiny("llama").cuda().to(torch.bfloat16)).eval()
        ids = torch.randint(0, 128, (2, 16), device="cuda")
        with torch.no_grad():
            expect = model(input_ids=ids).logits.clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                model(input_ids=ids)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = model(input_ids=ids).logits
            graph.replay()
        self.assertTrue(torch.equal(out, expect))

    def test_unsupported_model_is_rejected(self):
        with self.assertRaises(ValueError):
            frn.patch_rms_norm(torch.nn.Linear(2, 2))


if __name__ == "__main__":
    unittest.main()
