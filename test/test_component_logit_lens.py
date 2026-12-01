"""Component readouts, live enrichment, and probability transport without downloads."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from ipe.webutils.component_logit_lens import (
	_component_vector, _isolated_readouts, decode_circuit_components, LiveComponentLogitLens,
	READOUT_FIELDS,
)


PROMPT_TOKENS = ["<BOS>", "The", " capital", " of", " Italy", " is"]


class FakeModel:
	def __init__(self):
		self.cfg = SimpleNamespace(
			n_layers=1, n_heads=2, d_head=3, d_model=3, use_attn_result=False, device="cpu"
		)
		self.projection = torch.tensor([
			[10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
			[1.0, 2.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 0.0],
			[1.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0, 9.0],
		])
		self.z = torch.zeros(1, len(PROMPT_TOKENS), 2, 3)
		self.z[0, 4, 0] = torch.tensor([1.0, 0.0, 0.0])
		self.z[0, 4, 1] = torch.tensor([0.0, 0.0, 1.0])
		self.mlp = torch.zeros(1, len(PROMPT_TOKENS), 3)
		self.run_count = 0
		self.blocks = [SimpleNamespace(attn=SimpleNamespace(W_O=torch.eye(3).repeat(2, 1, 1)))]

	def to_tokens(self, prompt, prepend_bos=True):
		return torch.arange(len(PROMPT_TOKENS)).unsqueeze(0)

	def to_str_tokens(self, value, prepend_bos=True):
		if isinstance(value, str):
			return PROMPT_TOKENS
		if isinstance(value, torch.Tensor) and value.numel() == 1:
			return [f"token-{int(value.reshape(-1)[0])}"]
		return PROMPT_TOKENS

	def to_single_str_token(self, token_id):
		return f"token-{token_id}"

	def reset_hooks(self):
		pass

	def run_with_cache(self, tokens, names_filter):
		self.run_count += 1
		assert not names_filter("blocks.0.attn.hook_result")
		cache = {}
		if names_filter("blocks.0.hook_mlp_out"):
			cache["blocks.0.hook_mlp_out"] = self.mlp
		if names_filter("blocks.0.attn.hook_z"):
			cache["blocks.0.attn.hook_z"] = self.z
		return torch.zeros(1, len(PROMPT_TOKENS), 10), cache

	def ln_final(self, vector):
		return vector

	def unembed(self, vector):
		return vector @ self.projection


def test_decodes_mlp_positions_and_individual_attention_heads():
	model = FakeModel()
	mlp = torch.zeros(1, len(PROMPT_TOKENS), 3)
	mlp[0, 0] = torch.tensor([1.0, 0.0, 0.0])
	mlp[0, 4] = torch.tensor([1.0, 0.0, 0.0])
	mlp[0, 5] = torch.tensor([0.0, 1.0, 0.0])
	graph = {"nodes": [
		{"id": "mlp:0:0", "kind": "mlp", "layer": 0, "position": 0},
		{"id": "mlp:0:4", "kind": "mlp", "layer": 0, "position": 4},
		{"id": "mlp:0:5", "kind": "mlp", "layer": 0, "position": 5},
		{"id": "attn:0:0:4", "kind": "attn", "layer": 0, "head": 0, "position": 4},
		{"id": "attn:0:1:4", "kind": "attn", "layer": 0, "head": 1, "position": 4},
	], "edges": [{"source": "mlp:0:0", "target": "mlp:0:4", "contribution": 0.25}], "metadata": "preserved"}
	original_ids = [node["id"] for node in graph["nodes"]]

	decoded = decode_circuit_components(
		model, graph, "The capital of Italy is",
		activation_cache={"blocks.0.hook_mlp_out": mlp, "blocks.0.attn.hook_z": model.z},
	)
	by_id = {node["id"]: node["component_logit_lens"] for node in decoded["nodes"]}
	assert decoded is graph
	assert [node["id"] for node in decoded["nodes"]] == original_ids
	assert decoded["edges"] == [{"source": "mlp:0:0", "target": "mlp:0:4", "contribution": 0.25}]
	assert decoded["metadata"] == "preserved"
	assert by_id["mlp:0:0"]["position_token"] == "<BOS>"

	assert by_id["mlp:0:4"]["position"] == 4
	assert by_id["mlp:0:4"]["position_token"] == " Italy"
	assert by_id["mlp:0:4"]["top_tokens"][0]["token"] == "token-0"
	assert by_id["mlp:0:5"]["top_tokens"][0]["token"] == "token-2"
	assert by_id["attn:0:0:4"]["top_tokens"][0]["token"] == "token-0"
	assert by_id["attn:0:1:4"]["top_tokens"][0]["token"] == "token-9"
	for result in by_id.values():
		assert result["available"]
		assert len(result["top_tokens"]) == 5
		assert all(0.0 <= item["probability"] <= 1.0 for item in result["top_tokens"])
	assert model.run_count == 0
	assert model.cfg.use_attn_result is False  # the shared model setting is unchanged


def test_initialization_captures_z_and_reconstructs_a_head():
	model = FakeModel()
	model.z[0, 4, 0] = torch.tensor([0.0, 1.0, 0.0])
	graph = {"nodes": [
		{"id": "attn:0:0:4", "kind": "attn", "layer": 0, "head": 0, "position": 4},
	], "edges": []}

	lens = LiveComponentLogitLens(model, "The capital of Italy is")
	assert model.run_count == 1
	lens.enrich(graph)

	readout = graph["nodes"][0]["component_logit_lens"]
	assert readout["available"]
	assert readout["top_tokens"][0]["token"] == "token-2"
	assert model.run_count == 1
	assert model.cfg.use_attn_result is False


def test_reuses_cached_z_at_the_requested_head_and_position():
	model = FakeModel()
	model.z[0, 3, 1] = torch.tensor([0.0, 0.0, 1.0])
	graph = {"nodes": [
		{"id": "attn:0:1:3", "kind": "attn", "layer": 0, "head": 1, "position": 3},
	], "edges": []}

	decode_circuit_components(
		model, graph, "The capital of Italy is",
		activation_cache={"blocks.0.attn.hook_z": model.z},
	)

	readout = graph["nodes"][0]["component_logit_lens"]
	assert readout["available"]
	assert readout["position"] == 3
	assert readout["top_tokens"][0]["token"] == "token-9"
	assert model.run_count == 0


def test_reuses_existing_component_activations_without_another_forward_pass():
	model = FakeModel()
	mlp = torch.zeros(1, len(PROMPT_TOKENS), 3)
	mlp[0, 2] = torch.tensor([0.0, 0.0, 1.0])
	graph = {"nodes": [
		{"id": "mlp:0:2", "kind": "mlp", "layer": 0, "position": 2},
	], "edges": []}

	decode_circuit_components(
		model, graph, "The capital of Italy is",
		activation_cache={"blocks.0.hook_mlp_out": mlp},
	)

	assert graph["nodes"][0]["component_logit_lens"]["available"]
	assert model.run_count == 0


def test_live_events_and_final_graph_reuse_readouts(monkeypatch):
	model = FakeModel()
	mlp = torch.ones(1, len(PROMPT_TOKENS), 3)
	# Reuse MLP output, capture missing head z once before the search.
	lens = LiveComponentLogitLens(
		model, "The capital of Italy is", {"blocks.0.hook_mlp_out": mlp}
	)
	assert model.run_count == 1
	decoded_batches = []
	original_unembed = model.unembed

	def counted_unembed(vectors):
		decoded_batches.append(vectors.shape[0])
		return original_unembed(vectors)

	monkeypatch.setattr(model, "unembed", counted_unembed)
	# Once search hooks are active, neither forwards nor resets are permitted.
	def forbidden(*args, **kwargs):
		raise AssertionError("Live enrichment must not execute or reset the model")

	monkeypatch.setattr(model, "run_with_cache", forbidden)
	monkeypatch.setattr(model, "reset_hooks", forbidden)
	nodes = [
		{"id": "mlp:0:4", "kind": "mlp", "layer": 0, "position": 4},
		{"id": "attn:0:1:4", "kind": "attn", "layer": 0, "head": 1, "position": 4},
	]
	# Duplicate admissions, path events and completed graphs share the same keys.
	lens.enrich({"nodes": nodes + [dict(nodes[0])]})
	assert decoded_batches == [2]
	assert all(n["component_logit_lens"]["available"] for n in nodes)
	repeated = {"nodes": [dict(n) for n in nodes]}
	lens.enrich(repeated)
	lens.enrich(repeated)
	assert decoded_batches == [2]
	assert repeated["nodes"][0]["component_logit_lens"] is nodes[0]["component_logit_lens"]


@pytest.mark.parametrize("kind", ["attn", "mlp"])
def test_live_top_nine_reuses_the_existing_decoder_and_full_vocabulary_probabilities(kind):
	model = FakeModel()
	# Keep vocabulary mass outside the displayed nine tokens.
	model.projection = torch.cat((model.projection, torch.full((3, 2), -2.0)), dim=1)
	cache = {"blocks.0.hook_mlp_out": torch.ones(1, len(PROMPT_TOKENS), 3),
		"blocks.0.attn.hook_z": model.z}
	lens = LiveComponentLogitLens(model, "clean prompt", cache, top_k=9)
	node = {"id": "component", "kind": kind, "layer": 0, "head": 0, "position": 4}
	lens.enrich({"nodes": [node]})
	readout = node["component_logit_lens"]
	logits = model.projection[0] if kind == "attn" else model.projection.sum(dim=0)
	expected = torch.softmax(logits.float(), dim=-1).topk(9).values
	assert len(readout["top_tokens"]) == 9
	assert [t["probability"] for t in readout["top_tokens"]] == pytest.approx(expected.tolist())
	assert sum(t["probability"] for t in readout["top_tokens"]) < 1
	assert readout["position"] == 4 and readout["position_token"] == PROMPT_TOKENS[4]
	repeated = {"nodes": [dict(node, id="another-occurrence")]}
	lens.enrich(repeated)
	assert repeated["nodes"][0]["component_logit_lens"] is readout
	assert model.run_count == 0


def test_live_acdc_snapshots_use_last_position_and_are_job_local():
	model = FakeModel()
	cache = {
		"blocks.0.hook_mlp_out": torch.ones(1, len(PROMPT_TOKENS), 3),
		"blocks.0.attn.hook_z": model.z,
	}
	first = LiveComponentLogitLens(model, "The capital of Italy is", cache)
	second = LiveComponentLogitLens(model, "Another prompt", cache)
	graph = {"nodes": [
		{"id": "attn:0:1:*", "kind": "attn", "layer": 0, "head": 1, "position": None},
	]}
	first.enrich(graph)
	assert graph["nodes"][0]["component_logit_lens"]["position"] == 5
	assert len(first.readouts) == 1
	assert second.readouts == {}
	assert model.run_count == 0


@pytest.mark.parametrize("cache_kind", ["complete", "partial", "none", "empty"])
def test_initialization_reuses_valid_activations_and_captures_missing_once(monkeypatch, cache_kind):
	model = FakeModel()
	full = {
		"blocks.0.hook_mlp_out": torch.ones(2, len(PROMPT_TOKENS) + 2, 3, requires_grad=True),
		"blocks.0.attn.hook_z": model.z,
	}
	supplied = {
		"complete": full,
		"partial": {"blocks.0.hook_mlp_out": full["blocks.0.hook_mlp_out"]},
		"none": None,
		"empty": {},
	}[cache_kind]
	capture = Mock(side_effect=lambda tokens, names_filter: (
		None, {name: value for name, value in full.items() if names_filter(name)}
	))
	monkeypatch.setattr(model, "run_with_cache", capture)

	lens = LiveComponentLogitLens(model, "clean prompt", supplied)

	assert capture.call_count == (0 if cache_kind == "complete" else 1)
	assert set(lens.activations) == set(full)
	for name, value in full.items():
		retained = lens.activations[name]
		# The clean row is copied; padding beyond the prompt need not be trimmed.
		torch.testing.assert_close(retained, value[:1])
		assert retained.data_ptr() != value.data_ptr()
		assert not retained.requires_grad
	if capture.called:
		captured_names = {name for name in full if capture.call_args.kwargs["names_filter"](name)}
		expected = set(full) if cache_kind in ("none", "empty") else {"blocks.0.attn.hook_z"}
		assert captured_names == expected


def test_preparation_errors_propagate_without_retry(monkeypatch):
	model = FakeModel()
	capture = Mock(side_effect=RuntimeError("capture failed"))
	monkeypatch.setattr(model, "run_with_cache", capture)
	with pytest.raises(RuntimeError, match="capture failed"):
		LiveComponentLogitLens(model, "clean prompt")
	assert capture.call_count == 1


def test_completed_acdc_graph_decodes_unseen_components_without_forwarding(monkeypatch):
	model = FakeModel()
	cache = {
		"blocks.0.hook_mlp_out": torch.ones(1, len(PROMPT_TOKENS), 3),
		"blocks.0.attn.hook_z": model.z,
	}
	capture = Mock(return_value=(None, cache))
	monkeypatch.setattr(model, "run_with_cache", capture)
	lens = LiveComponentLogitLens(model, "clean prompt")  # ACDC supplies no cache.
	assert capture.call_count == 1
	unembed = Mock(wraps=model.unembed)
	monkeypatch.setattr(model, "unembed", unembed)

	node = {"kind": "attn", "layer": 0, "head": 0, "position": None}
	lens.enrich({"nodes": [node]})
	readout = node["component_logit_lens"]
	completed = {"nodes": [
		dict(node, id="another-occurrence"),
		{"kind": "attn", "layer": 0, "head": 1, "position": None},
		{"kind": "mlp", "layer": 0, "position": None},
	]}
	lens.enrich(completed)
	lens.enrich(completed)

	assert capture.call_count == 1
	assert unembed.call_count == 2
	assert unembed.call_args.args[0].shape[0] == 2  # Only the newly seen components.
	assert completed["nodes"][0]["component_logit_lens"] is readout
	assert all(n["component_logit_lens"]["available"] for n in completed["nodes"])
	assert all(n["component_logit_lens"]["position"] == len(PROMPT_TOKENS) - 1 for n in completed["nodes"])


def test_decoder_extraction_errors_propagate_without_forwarding(monkeypatch):
	model = FakeModel()
	extract = Mock(side_effect=[RuntimeError("unusable activation"), model.z[0, 4, 0]])
	monkeypatch.setattr("ipe.webutils.component_logit_lens._component_vector", extract)
	graph = {"nodes": [
		{"id": "failed", "kind": "attn", "layer": 0, "head": 0, "position": 4},
		{"id": "valid", "kind": "attn", "layer": 0, "head": 0, "position": 4},
	]}

	with pytest.raises(RuntimeError, match="unusable activation"):
		decode_circuit_components(model, graph, "clean prompt", {"blocks.0.attn.hook_z": model.z})

	assert extract.call_count == 1
	assert model.run_count == 0


def test_standalone_accepts_clean_cache_prefix_covering_requested_position():
	model = FakeModel()
	cache = {"blocks.0.attn.hook_z": model.z[:, :5]}
	node = {"kind": "attn", "layer": 0, "head": 1, "position": 4}

	decode_circuit_components(model, {"nodes": [node]}, "The capital of Italy is", cache)

	readout = node["component_logit_lens"]
	assert readout["available"]
	assert readout["position_token"] == PROMPT_TOKENS[4]
	assert readout["top_tokens"][0]["token"] == "token-9"
	assert model.run_count == 0


def test_projects_with_the_correct_head_weights_dtype_and_residual_width():
	model = FakeModel()
	model.cfg.d_head = 2
	w_o = torch.tensor([[[1., 2., 3.], [4., 5., 6.]], [[7., 8., 9.], [10., 11., 12.]]])
	model.blocks[0].attn.W_O = w_o
	model.blocks[0].attn.b_O = torch.full((3,), 100.)
	z = torch.zeros(2, 6, 2, 2, dtype=torch.float64)
	z[1, 4, 1] = torch.tensor([2., 3.])
	vector = _component_vector(model, {"kind": "attn", "layer": 0, "head": 1},
		{"blocks.0.attn.hook_z": z}, 4, 1)
	torch.testing.assert_close(vector, torch.tensor([44., 49., 54.]))
	assert vector.shape == (model.cfg.d_model,)
	assert vector.dtype == w_o.dtype
	assert model.run_count == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_readout_batches_preserve_order_probabilities_and_token_cache(monkeypatch, dtype):
	model = FakeModel()
	model.projection = model.projection.to(dtype)
	vectors = [torch.eye(3, dtype=dtype)[i % 3] for i in range(35)]
	for i in (15, 16, 34):
		vectors[i] = torch.full((3,), float("nan"), dtype=dtype)
	unembed = Mock(wraps=model.unembed)
	decode_token = Mock(wraps=model.to_single_str_token)
	monkeypatch.setattr(model, "unembed", unembed)
	monkeypatch.setattr(model, "to_single_str_token", decode_token)
	token_cache = {}

	readouts = _isolated_readouts(model, vectors, 5, token_cache)

	assert [call.args[0].shape for call in unembed.call_args_list] == [
		(16, 3), (16, 3), (3, 3)]
	assert len(readouts) == len(vectors)
	for i, (vector, readout) in enumerate(zip(vectors, readouts)):
		if i in (15, 16, 34):
			assert readout is None
			continue
		probs, ids = (vector @ model.projection).float().softmax(-1).topk(5)
		assert [item["rank"] for item in readout] == list(range(1, 6))
		assert [item["token"] for item in readout] == [f"token-{t}" for t in ids.tolist()]
		assert [item["probability"] for item in readout] == pytest.approx(probs.tolist())
	assert token_cache == {token_id: f"token-{token_id}" for token_id in token_cache}
	assert len(decode_token.call_args_list) == len(token_cache)
	assert {call.args[0] for call in decode_token.call_args_list} == set(token_cache)


def test_full_token_strings_and_existing_token_cache_are_preserved(monkeypatch):
	model = FakeModel()
	# Leading spaces, control characters and multi-character tokens must not be sliced.
	strings = [" leading space", "multiple characters", "\t", "\n", "🧠", "<|endoftext|>"]
	model.projection = torch.tensor([
		[6., 5., 4., 3., 2., 1.], [1., 2., 3., 4., 5., 6.], [0.] * 6])
	decode_token = Mock(side_effect=lambda token_id: strings[token_id])
	monkeypatch.setattr(model, "to_single_str_token", decode_token)
	token_cache = {2: strings[2]}

	first = _isolated_readouts(model, [torch.tensor([1., 0., 0.])], 6, token_cache)
	second = _isolated_readouts(model, [torch.tensor([0., 1., 0.])], 6, token_cache)

	assert [item["token"] for item in first[0]] == strings
	assert [item["token"] for item in second[0]] == list(reversed(strings))
	assert token_cache == dict(enumerate(strings))
	assert decode_token.call_count == 5  # The supplied token and repeated IDs are reused.
	assert {call.args[0] for call in decode_token.call_args_list} == {0, 1, 3, 4, 5}


def test_decoder_requires_activation_cache():
	with pytest.raises(TypeError, match="activation_cache"):
		decode_circuit_components(FakeModel(), {"nodes": []}, "prompt")


@pytest.mark.parametrize("cache_kind", ["empty", "result_only", "mlp_only", "attn_only", "complete"])
def test_decoder_uses_prepared_entries_without_forwarding(monkeypatch, cache_kind):
	model = FakeModel()
	full = {
		"blocks.0.hook_mlp_out": torch.ones(1, len(PROMPT_TOKENS), 3),
		"blocks.0.attn.hook_z": model.z,
	}
	cache = {
		"empty": {},
		"result_only": {"blocks.0.attn.hook_result": torch.ones(1, 6, 2, 3)},
		"mlp_only": {"blocks.0.hook_mlp_out": full["blocks.0.hook_mlp_out"]},
		"attn_only": {"blocks.0.attn.hook_z": model.z},
		"complete": full,
	}[cache_kind]
	forbidden = Mock(side_effect=AssertionError("Decoding must not execute or reset the model"))
	monkeypatch.setattr(model, "run_with_cache", forbidden)
	monkeypatch.setattr(model, "reset_hooks", forbidden)
	# The standalone decoder receives the activations for every requested component;
	# LiveComponentLogitLens, not the decoder, collects missing entries.
	components = [
		("blocks.0.hook_mlp_out", {"kind": "mlp", "layer": 0, "position": 4}),
		("blocks.0.attn.hook_z", {"kind": "attn", "layer": 0, "head": 0, "position": 4}),
	]
	graph = {"nodes": [node for name, node in components if name in cache]}
	decode_circuit_components(model, graph, "prompt", cache)
	assert all(node["component_logit_lens"]["available"] for node in graph["nodes"])
	forbidden.assert_not_called()
	assert model.run_count == 0


def test_live_reuses_tokenization_strings_and_owns_only_clean_row(monkeypatch):
	model = FakeModel()
	counts = {"tokens": 0, "strings": 0, "single": 0}
	original_tokens = model.to_tokens
	original_strings = model.to_str_tokens
	original_single = model.to_single_str_token
	def tokens(*args, **kwargs):
		counts["tokens"] += 1
		return original_tokens(*args, **kwargs)
	def strings(value, **kwargs):
		counts["strings"] += 1
		return original_strings(value, **kwargs)
	def single(token_id):
		counts["single"] += 1
		return original_single(token_id)
	monkeypatch.setattr(model, "to_tokens", tokens)
	monkeypatch.setattr(model, "to_str_tokens", strings)
	monkeypatch.setattr(model, "to_single_str_token", single)
	mlp = torch.zeros(3, 8, 3)
	mlp[0, :6, 0] = 1
	mlp[1:, :, 2] = 1  # other prompts must not affect the displayed clean row
	lens = LiveComponentLogitLens(model, "The capital of Italy is", {
		"blocks.0.hook_mlp_out": mlp, "blocks.0.attn.hook_z": model.z,
		"blocks.0.attn.hook_result": torch.ones(3, 8, 2, 3),
	})
	assert set(lens.activations) == {"blocks.0.hook_mlp_out", "blocks.0.attn.hook_z"}
	assert lens.activations["blocks.0.hook_mlp_out"].shape == (1, 8, 3)
	retained_z = lens.activations["blocks.0.attn.hook_z"].clone()
	assert lens.activations["blocks.0.attn.hook_z"].data_ptr() != model.z.data_ptr()
	mlp.zero_()  # the search may mutate its cache after initialization
	model.z.fill_(99)
	torch.testing.assert_close(lens.activations["blocks.0.attn.hook_z"], retained_z)
	for position in (4, 5, None):
		graph = {"nodes": [{"kind": "mlp", "layer": 0, "position": position}]}
		lens.enrich(graph)
		assert graph["nodes"][0]["component_logit_lens"]["top_tokens"][0]["token"] == "token-0"
	assert counts == {"tokens": 1, "strings": 1, "single": 5}
	assert len(lens.readouts) == 2  # None aliases the final BOS-inclusive position
	assert model.run_count == 0


def test_nonfinite_readouts_are_cached_without_retry(monkeypatch):
	model = FakeModel()
	cache = {"blocks.0.hook_mlp_out": torch.ones(1, len(PROMPT_TOKENS), 3),
		"blocks.0.attn.hook_z": model.z}
	lens = LiveComponentLogitLens(model, "prompt", cache)
	capture = Mock(side_effect=AssertionError("Enrichment must never forward"))
	monkeypatch.setattr(model, "run_with_cache", capture)
	original_unembed = model.unembed
	broken_unembed = Mock(side_effect=lambda vectors: torch.full(
		(vectors.shape[0], model.projection.shape[-1]), float("nan")))
	monkeypatch.setattr(model, "unembed", broken_unembed)
	graph = {"nodes": [{"kind": "attn", "layer": 0, "head": 0, "position": 4}]}
	lens.enrich(graph)
	readout = graph["nodes"][0]["component_logit_lens"]
	broken_unembed.assert_called_once()

	healthy_unembed = Mock(wraps=original_unembed)
	monkeypatch.setattr(model, "unembed", healthy_unembed)
	lens.enrich(graph)
	completed = {"nodes": [dict(graph["nodes"][0], id="another-occurrence")]}
	lens.enrich(completed)
	capture.assert_not_called()
	healthy_unembed.assert_not_called()
	assert model.run_count == 0
	assert readout == {"available": False}
	assert completed["nodes"][0]["component_logit_lens"] is readout


def test_decoding_errors_propagate_without_changing_edges(monkeypatch):
	model = FakeModel()
	def broken_unembed(vectors):
		raise RuntimeError("unembedding failed")
	monkeypatch.setattr(model, "unembed", broken_unembed)
	node = {"id": "failed-readout", "kind": "attn", "layer": 0, "head": 0, "position": 4}
	graph = {"nodes": [node], "edges": [{"source": "a", "target": "b"}]}
	with pytest.raises(RuntimeError, match="unembedding failed"):
		decode_circuit_components(model, graph, "prompt", {"blocks.0.attn.hook_z": model.z})
	assert graph["edges"] == [{"source": "a", "target": "b"}]


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("stage", ["activation", "ln_final", "logits", "probabilities"])
def test_nonfinite_readouts_are_unavailable_without_affecting_valid_rows(monkeypatch, stage, invalid):
	model = FakeModel()
	mlp = torch.zeros(1, len(PROMPT_TOKENS), 3)
	mlp[0, :, 0] = 1
	if stage == "activation":
		mlp[0, 0, 0] = invalid
	else:
		owner, name = {
			"ln_final": (model, "ln_final"),
			"logits": (model, "unembed"),
			"probabilities": (torch, "softmax"),
		}[stage]
		original = getattr(owner, name)
		def nonfinite(*args, **kwargs):
			result = original(*args, **kwargs).clone()
			# Include -Inf logits, which can otherwise yield finite softmax values.
			result[0, -1] = invalid
			return result
		monkeypatch.setattr(owner, name, nonfinite)
	graph = {"nodes": [
		{"kind": "mlp", "layer": 0, "position": position} for position in (0, 1)
	]}
	decode_circuit_components(model, graph, "prompt", {"blocks.0.hook_mlp_out": mlp})
	assert graph["nodes"][0]["component_logit_lens"] == {"available": False}
	valid = graph["nodes"][1]["component_logit_lens"]
	assert valid["available"]
	expected_probs, expected_ids = model.projection[0].softmax(dim=-1).topk(5)
	assert [item["token"] for item in valid["top_tokens"]] == [f"token-{i}" for i in expected_ids.tolist()]
	assert [item["probability"] for item in valid["top_tokens"]] == expected_probs.tolist()
	assert model.run_count == 0


@pytest.mark.parametrize("kv_heads", [None, 1])
def test_transformer_lens_projection_and_scoped_hook_safety(monkeypatch, kv_heads):
	transformer_lens = pytest.importorskip("transformer_lens")
	model = transformer_lens.HookedTransformer(transformer_lens.HookedTransformerConfig(
		n_layers=1, n_heads=2, n_key_value_heads=kv_heads, d_model=10, d_head=4,
		d_mlp=16, n_ctx=8, d_vocab=16, act_fn="relu", device="cpu", seed=42,
	))
	model.eval()
	tokens = torch.tensor([[0, 1, 2]])
	names = lambda name: name.endswith(("attn.hook_z", "hook_attn_out"))
	with torch.no_grad():
		_, cache = model.run_with_cache(tokens, names_filter=names)
	z = cache["blocks.0.attn.hook_z"]
	w_o = model.blocks[0].attn.W_O
	# Independent elementwise expression for the per-head projection.
	expected = (z.unsqueeze(-1) * w_o).sum(-2)
	torch.testing.assert_close(expected.sum(2) + model.blocks[0].attn.b_O, cache["blocks.0.hook_attn_out"])
	for head in range(2):
		node = {"kind": "attn", "layer": 0, "head": head}
		actual = _component_vector(model, node, cache, 2, 0)
		torch.testing.assert_close(actual, expected[0, 2, head])
	# Decode the prepared cache inside an outer search-like hook context.
	# Neither a direct forward nor run_with_cache may execute during decoding.
	forbidden = Mock(side_effect=AssertionError("Decoding must not forward"))
	monkeypatch.setattr(model, "forward", forbidden)
	monkeypatch.setattr(model, "run_with_cache", forbidden)
	calls = []
	# This real transformer has no tokenizer; supply only the display-string API.
	monkeypatch.setattr(model, "to_single_str_token", lambda token_id: f"token-{token_id}")
	probs, ids = model.unembed(model.ln_final(expected[0, 2, 1])).float().softmax(-1).topk(5)
	hook = model.hook_dict["blocks.0.attn.hook_z"]
	with model.hooks(fwd_hooks=[("blocks.0.attn.hook_z", lambda value, hook: calls.append(value.shape))]):
		hook.ctx["search-owned"] = True
		graph = {"nodes": [{"kind": "attn", "layer": 0, "head": 1, "position": 2}]}
		decode_circuit_components(model, graph, "unused", cache, _prompt=(tokens, ["BOS", "one", "two"]))
		forbidden.assert_not_called()
		assert calls == []
		assert len(hook.fwd_hooks) == 1
		assert hook.ctx["search-owned"] is True
		assert graph["nodes"][0]["component_logit_lens"]["available"]
		readout = graph["nodes"][0]["component_logit_lens"]
		assert [item["token"] for item in readout["top_tokens"]] == [
			f"token-{token_id}" for token_id in ids.tolist()]
		assert [item["probability"] for item in readout["top_tokens"]] == pytest.approx(probs.tolist())
	assert not hook.fwd_hooks
	assert model.cfg.use_attn_result is False


# Clean-prompt decoder contract and isolation between saved/live results.

def _make_readout_contract():
	"""Use distinct batch rows, nontrivial normalization, and a shared-bias sentinel."""
	model = SimpleNamespace(cfg=SimpleNamespace(n_layers=1, n_heads=1, d_head=2, d_model=2))
	model.to_tokens = Mock(return_value=torch.tensor([[0, 1, 2]]))
	model.to_str_tokens = lambda ids, **kwargs: [f" token{int(i)}" for i in ids]
	model.to_single_str_token = lambda token_id: f" token{token_id}"
	model.blocks = [SimpleNamespace(attn=SimpleNamespace(W_O=torch.eye(2).unsqueeze(0), b_O=torch.tensor([999., 999.])))]
	model.ln_final = Mock(side_effect=lambda vector: vector / 2)
	weights = torch.tensor([[1., 2., -1., 0., 3., -2.], [0., -1., 2., 3., -2., 1.]])
	model.unembed = Mock(side_effect=lambda vector: vector @ weights)
	model.run_with_cache = Mock(side_effect=AssertionError("No forward allowed"))
	activation = torch.tensor([[[1., 0.], [0., 1.], [2., -1.]], [[99., 99.], [99., 99.], [99., 99.]]])
	cache = {"blocks.0.hook_mlp_out": activation, "blocks.0.attn.hook_z": activation.unsqueeze(2)}
	return model, cache, weights


@pytest.mark.parametrize("method", ["tree", "path", "acdc"])
def test_decoder_uses_first_clean_row_last_position_and_normalized_softmax(method):
	model, cache, weights = _make_readout_contract()
	nodes = [
		dict(id="mlp:0:*", kind="mlp", layer=0, position=None),
		dict(id="attn:0:0:*", kind="attn", layer=0, head=0, position=None, kv_position=0, variant="KV"),
		dict(id="mlp:0:1", kind="mlp", layer=0, position=1), dict(id="embed:*", kind="embed"),
	]
	graph = {"nodes": nodes, "edges": [], "method": method}
	assert decode_circuit_components(model, graph, "first clean prompt", cache) is graph
	expected, ids = torch.softmax((cache["blocks.0.hook_mlp_out"][0, 2] / 2 @ weights).float(), -1).topk(5)
	lens = nodes[0]["component_logit_lens"]
	assert lens == nodes[1]["component_logit_lens"]  # no shared attention bias; KV position is not readout position
	assert lens["position"] == 2 and lens["position_token"] == " token2"
	assert [t["probability"] for t in lens["top_tokens"]] == pytest.approx(expected.tolist())
	assert [t["token"] for t in lens["top_tokens"]] == [f" token{i}" for i in ids.tolist()]
	assert nodes[2]["component_logit_lens"]["position"] == 1
	assert "component_logit_lens" not in nodes[3]
	model.to_tokens.assert_called_with("first clean prompt", prepend_bos=True)
	model.run_with_cache.assert_not_called()


def test_live_readouts_share_q_kv_payloads_but_remain_job_local():
	model, cache, _ = _make_readout_contract()
	lens = LiveComponentLogitLens(model, "first clean prompt", cache)
	def graph(variant):
		return {"nodes": [dict(id="attn:0:0:*", kind="attn", layer=0, head=0, position=None, variant=variant, kv_position=0)], "edges": []}
	q, kv = graph("Q"), graph("KV")
	lens.enrich(q)
	count = model.unembed.call_count
	lens.enrich(kv)
	assert q["nodes"][0]["component_logit_lens"] is kv["nodes"][0]["component_logit_lens"]
	assert model.unembed.call_count == count
	model2, cache2, _ = _make_readout_contract()
	cache2["blocks.0.attn.hook_z"] = -cache2["blocks.0.attn.hook_z"]
	other = graph("Q")
	LiveComponentLogitLens(model2, "other saved prompt", cache2).enrich(other)
	assert other["nodes"][0]["component_logit_lens"] != q["nodes"][0]["component_logit_lens"]
	model.run_with_cache.assert_not_called()


@pytest.mark.parametrize("kind", ["mlp", "attn"])
@pytest.mark.parametrize("position", [0, 1, None])
def test_sources_retain_original_first_rows_and_memoize_separate_readouts(kind, position):
	model, clean_cache, weights = _make_readout_contract()
	cf_tokens = torch.tensor([[0, 3, 4, 5]])
	model.to_tokens.side_effect = lambda prompt, **kwargs: (
		cf_tokens if prompt == "counterfactual" else torch.tensor([[0, 1, 2]])
	)
	activation = torch.tensor([
		[[0., -1.], [-2., 1.], [1., -3.], [-1., 2.]],
		[[99., 99.]] * 4,
	])
	cf_cache = {"blocks.0.hook_mlp_out": activation, "blocks.0.attn.hook_z": activation.unsqueeze(2)}
	clean_vector = clean_cache["blocks.0.hook_mlp_out"][0, 2 if position is None else position].clone()
	cf_vector = activation[0, 3 if position is None else position].clone()
	lenses = [
		LiveComponentLogitLens(model, "clean", clean_cache),
		LiveComponentLogitLens(model, "counterfactual", cf_cache, source="counterfactual"),
	]
	for lens, cache in zip(lenses, [clean_cache, cf_cache]):
		for name, value in cache.items():
			torch.testing.assert_close(lens.activations[name], value[:1])
			assert lens.activations[name].data_ptr() != value.data_ptr()
			assert lens.activations[name].shape[0] == 1
		for value in cache.values():
			value.zero_()  # Subsequent search/cache changes must not affect either source.
	node = dict(id="component", kind=kind, layer=0, head=0, position=position, kv_position=0)
	graph = {"nodes": [node, dict(node, id="duplicate")], "edges": []}
	lenses[0].enrich(graph)
	clean = node["component_logit_lens"]
	assert "component_logit_lens_counterfactual" not in node  # No unconditional second decoding.
	lenses[1].enrich(graph)
	assert node["component_logit_lens"] is clean
	assert model.unembed.call_count == model.ln_final.call_count == 2

	for lens, vector, prompt_position in zip(
		lenses, [clean_vector, cf_vector],
		[2 if position is None else position, 3 if position is None else position],
	):
		field = READOUT_FIELDS[lens.source]
		readout = node[field]
		probabilities, ids = (vector / 2 @ weights).float().softmax(-1).topk(5)
		assert readout["position"] == prompt_position
		assert readout["position_token"] == lens.prompt[1][prompt_position]
		assert [item["token"] for item in readout["top_tokens"]] == [f" token{i}" for i in ids.tolist()]
		assert [item["probability"] for item in readout["top_tokens"]] == pytest.approx(probabilities.tolist())
		lens.enrich(graph)
		assert all(n[field] is readout for n in graph["nodes"])
		assert len(lens.readouts) == 1
	assert node["component_logit_lens"] != node["component_logit_lens_counterfactual"]
	assert model.unembed.call_count == 2
	model.run_with_cache.assert_not_called()


@pytest.mark.parametrize("position", [0, 1, None])
@pytest.mark.parametrize("kv_position", [0, 1, None])
def test_inspector_readouts_use_query_not_kv_and_keep_full_vocabulary_softmax(position, kv_position):
	model, cache, weights = _make_readout_contract()
	lens = LiveComponentLogitLens(model, "first clean prompt", cache)
	node = dict(id="head", kind="attn", layer=0, head=0, position=position,
		kv_position=kv_position, variant="KV")
	graph = {"nodes": [node], "edges": []}
	lens.enrich(graph)
	readout = node["component_logit_lens"]
	query = 2 if position is None else position
	probabilities = torch.softmax((cache["blocks.0.attn.hook_z"][0, query, 0] / 2 @ weights).float(), -1)
	expected, _ = probabilities.topk(5)
	assert readout["position"] == query
	assert readout["position_token"] == f" token{query}"
	assert [item["probability"] for item in readout["top_tokens"]] == pytest.approx(expected.tolist())
	assert sum(item["probability"] for item in readout["top_tokens"]) < 1
	# Switching occurrences/patch streams reuses this component-position payload.
	other = dict(node, id="another-occurrence", kv_position=None, variant="Q")
	count = model.unembed.call_count
	lens.enrich({"nodes": [other]})
	assert other["component_logit_lens"] is readout
	assert model.unembed.call_count == count
	model.run_with_cache.assert_not_called()


def test_nonfinite_last_token_readout_is_unavailable():
	model, cache, _ = _make_readout_contract()
	cache["blocks.0.hook_mlp_out"][0, 2, 0] = float("nan")
	graph = {"nodes": [dict(id="mlp:0:*", kind="mlp", layer=0, position=None)]}
	decode_circuit_components(model, graph, "prompt", cache)
	assert graph["nodes"][0]["component_logit_lens"] == {"available": False}


# JSON transport: invalid component probabilities must not reach the browser.

@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("field", READOUT_FIELDS.values())
def test_server_scrubs_invalid_component_readouts_without_mutating_payload(invalid, field):
	from visualization.server import Job, _scrub

	def node(probability):
		return {field: {
			"available": True, "top_tokens": [{"token": "test", "probability": probability}],
		}}

	payload = {"graph": {"nodes": [node(invalid), node(0.0), node(0.25)]}, "metric": float("nan")}
	clean = _scrub(payload)
	assert clean["graph"]["nodes"][0][field] == {"available": False}
	assert clean["graph"]["nodes"][1:] == payload["graph"]["nodes"][1:]
	assert clean["metric"] is None
	assert payload["graph"]["nodes"][0][field]["available"]
	assert json.loads(json.dumps(clean, allow_nan=False)) == clean
	assert _scrub(clean) == clean
	job = Job("test", {})
	job.push(payload)
	assert job.events == [clean]
