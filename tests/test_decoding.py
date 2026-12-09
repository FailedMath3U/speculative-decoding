import importlib.util
import unittest

import torch

from speculative.benchmark import Benchmark, summarize
from speculative.decoding import generate
from speculative.policies import FixedPolicy, LengthNetwork, NeuralPolicy, confidence_features, hazard_loss
from speculative.sources import PythiaModel, ToyModel
from speculative.traces import collect_trace, replay


class DecodingTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.target = ToyModel(False, self.device)
        self.draft = ToyModel(True, self.device)

    def full_prefix_reference(self, model, prompt, eos, limit):
        ids = list(prompt)
        for _ in range(limit):
            logits, _ = model.forward(torch.tensor([ids]), model.new_cache(), 1)
            ids.append(logits.argmax().item())
            if ids[-1] == eos:
                break
        return ids[len(prompt):]

    def test_cache_rollbacks_and_full_accepts(self):
        outcomes = set()
        for prompt in ([1], [14, 2, 16], [31, 7, 2, 1]):
            expected = self.full_prefix_reference(self.target, prompt, 0, 23)
            for length in (1, 2, 4, 7):
                actual, rounds = generate(
                    self.target, self.draft, prompt, 0, 23, length, FixedPolicy(length),
                )
                self.assertEqual(expected, actual)
                for step in rounds:
                    if step.proposed:
                        outcome = "partial"
                        if step.accepted == step.proposed:
                            outcome = "full"
                        elif not step.accepted:
                            outcome = "none"
                        outcomes.add(outcome)
        self.assertEqual(outcomes, {"none", "partial", "full"})

    def test_eos_can_be_a_match_a_correction_or_a_bonus(self):
        prompt = [4, 17, 23]
        target = ToyModel(False, self.device, eos_at=5)
        for draft, length, accepted in ((target, 4, 3), (self.target, 4, 2), (target, 2, 2)):
            with self.subTest(length=length, accepted=accepted):
                actual, rounds = generate(target, draft, prompt, 0, 16, 4, FixedPolicy(length))
                self.assertEqual(self.full_prefix_reference(target, prompt, 0, 16), actual)
                self.assertEqual(3, len(actual))
                self.assertEqual(0, actual[-1])
                self.assertEqual(1, len(rounds))
                self.assertEqual(accepted, rounds[0].accepted)

    def test_last_token_needs_no_proposal(self):
        expected = self.full_prefix_reference(self.target, [1], 0, 1)
        actual, rounds = generate(self.target, self.draft, [1], 0, 1, 4, FixedPolicy(4))
        self.assertEqual(expected, actual)
        self.assertEqual(0, rounds[0].proposed)

    def test_replay_visits_same_rounds_including_eos_and_output_cap(self):
        prompts = [[4, 17, 23], [3, 7, 11, 13], [17]]
        target = ToyModel(False, self.device, eos_at=8)
        trace = collect_trace(target, self.draft, prompts, 0, 6, 4)
        for length in range(1, 5):
            measured_calls = 0
            for prompt, expected in zip(prompts, trace["completions"]):
                actual, rounds = generate(target, self.draft, prompt, 0, 6, 4, FixedPolicy(length))
                self.assertEqual(expected, actual)
                measured_calls += len(rounds)
            estimated = replay(trace, [1] * 5, lambda _row, cap, _state: min(cap, length))
            self.assertEqual(estimated["target_calls"], measured_calls)

    def test_benchmark_audits_greedy_mismatches(self):
        prompt = [4, 17, 23]
        benchmark = Benchmark(self.target, self.draft, self.device, 0, 5, 3)
        references = benchmark.greedy_references([prompt])
        self.assertEqual(references, [self.full_prefix_reference(self.target, prompt, 0, 5)])
        references[0][0] = -1
        methods = {"target_greedy": lambda _rng: None, "fixed": lambda _rng: FixedPolicy(3)}
        with self.assertRaisesRegex(RuntimeError, "at generated token 0"):
            benchmark.run([prompt], references, prompt, methods, 1, 42)
        rows, lengths = benchmark.run([prompt], references, prompt, methods, 1, 42, record_mismatches=True)
        self.assertTrue(all(row["first_greedy_mismatch"] == 0 for row in rows))
        report = summarize(rows, lengths, methods, 1)
        self.assertEqual(report["fixed"]["greedy_matches"], 0)
        self.assertEqual(report["fixed"]["completions"], 1)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires the Transformers dependency")
    @torch.no_grad()
    def test_gpt_neox_cache_matches_full_prefix(self):
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

        torch.manual_seed(7)
        config = GPTNeoXConfig(
            vocab_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=64, max_position_embeddings=64,
        )
        model = GPTNeoXForCausalLM(config).eval()
        target = PythiaModel(model)
        draft = PythiaModel(GPTNeoXForCausalLM(config).eval())
        prompt = [1, 4, 5]
        expected = self.full_prefix_reference(target, prompt, None, 9)
        for assistant in (target, draft):
            actual, _ = generate(target, assistant, prompt, None, 9, 4, FixedPolicy(4))
            self.assertEqual(expected, actual)


class PolicyTests(unittest.TestCase):
    def test_hazard_loss_ignores_positions_past_first_rejection(self):
        logits = torch.zeros(2, 4, requires_grad=True)
        hazard_loss(logits, torch.tensor([0, 2])).backward()
        self.assertTrue(logits.grad[0, 1:].eq(0).all())
        self.assertTrue(logits.grad[1, 3:].eq(0).all())
        self.assertGreater(logits.grad[1, 2].item(), 0)
        self.assertLess(logits.grad[1, 1].item(), 0)

    def test_confidence_features_are_invariant_to_token_permutation(self):
        logits = torch.linspace(-3, 3, 32)
        torch.testing.assert_close(confidence_features(logits), confidence_features(logits.flip(0)))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_overlapped_controller_matches_synchronous_and_target(self):
        device = torch.device("cuda")
        target, draft = ToyModel(False, device), ToyModel(True, device)
        network = LengthNetwork(4, 16, 4).to(device).eval()
        costs = torch.tensor([1.0, 0.95, 1.0, 1.0, 1.0], device=device)
        expected, _ = generate(target, None, [1, 3, 5], 0, 15, 0)
        synchronous, rounds = generate(target, draft, [1, 3, 5], 0, 15, 4, NeuralPolicy(network, costs))
        overlapped, overlap_rounds = generate(
            target, draft, [1, 3, 5], 0, 15, 4, NeuralPolicy(network, costs, overlap=True),
        )
        self.assertEqual(expected, synchronous)
        self.assertEqual(expected, overlapped)
        self.assertEqual(rounds, overlap_rounds)


if __name__ == "__main__":
    unittest.main()
