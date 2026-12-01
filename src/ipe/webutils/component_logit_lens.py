"""Component Logit Lens for original-prompt circuit visualization.

Decode MLP outputs and individual attention heads through final layer
normalization, unembedding and softmax.

Attention head outputs are reconstructed using hook_z and W_O[head],
without the shared output bias.

Readouts represent isolated component outputs, not patching
contributions or final model predictions. Original activations and
readouts are cached across circuit updates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, Any, Literal

import torch

if TYPE_CHECKING:
	from transformer_lens import ActivationCache, HookedTransformer

ActivationSource = Literal["clean", "counterfactual"]
READOUT_FIELDS = {
	"clean": "component_logit_lens",
	"counterfactual": "component_logit_lens_counterfactual",
}


def _component_vector(
	model: HookedTransformer,
	node: dict[str, Any],
	cache: dict[str, torch.Tensor] | ActivationCache,
	position: int,
	batch_index: int,
) -> torch.Tensor:
	"""Extract an MLP output or reconstruct the attention head output
	in the residual space.

	Args:
		model (HookedTransformer):
			The transformer model.
		node (dict):
			The component to inspect, identified by its kind and layer
			and by its head index for attention components.
		cache (dict or ActivationCache):
			The cache containing the original prompt activations.
		position (int):
			The token position to extract, including BOS.
		batch_index (int):
			The batch index containing the prompt.

	Returns:
		torch.Tensor:
			The component output vector in residual space, with
			shape (d_model,).
	"""
	layer = int(node["layer"])

	# Extract the MLP output.
	if node["kind"] == "mlp":
		name = f"blocks.{layer}.hook_mlp_out"
		value = cache[name]
		return value[batch_index, position] # shape (d_model,)

	# Extract the attention head output.
	head = int(node["head"])
	name = f"blocks.{layer}.attn.hook_z"
	value = cache[name]

	# Reconstruct the attention head output in residual space.
	z = value[batch_index, position, head] # shape (d_head,)
	w_o = model.blocks[layer].attn.W_O[head] # shape (d_head, d_model)

	return z.to(w_o) @ w_o # shape (d_model,)


def _isolated_readouts(
	model: HookedTransformer,
	vectors: list[torch.Tensor],
	top_k: int,
	token_cache: dict[int, str],
) -> list[list[dict] | None]:
	"""Decode isolated component vectors into top-k vocabulary tokens.
	Apply final layer normalization, unembedding and softmax in batches.

	Args:
		model (HookedTransformer):
			The transformer model.
		vectors (list[torch.Tensor]):
			The component vectors in residual space, each of shape (d_model,).
		top_k (int):
			Number of tokens to return per component.
			Must be positive and not exceed the vocabulary size.
		token_cache (dict[int, str]):
			A cache storing previously decoded token IDs and their strings,
			to avoid repeated conversions.

	Returns:
		list[list[dict] | None]:
			For each vector, a list of dictionaries containing the token
			rank, decoded string and probability, ordered by decreasing
			probability. Returns None for a vector if non-finite values
			are encountered.
	"""
	readouts = []

	# Process vectors in batches to limit memory usage.
	for batch in torch.stack(vectors).split(16):

		# Apply final layer normalization, unembedding and softmax.
		normalized = model.ln_final(batch) # shape (batch, d_model)
		logits = model.unembed(normalized) # shape (batch, vocab_size)
		probabilities = torch.softmax(logits.float(), dim=-1) # shape (batch, vocab_size)
		
		# Get the top-k tokens and their probabilities, checking for finite values.
		top_probs, top_ids = probabilities.topk(top_k, dim=-1)
		finite = (
			torch.isfinite(logits).all(dim=-1)
			& torch.isfinite(probabilities).all(dim=-1)
		).tolist()

		for ids, probs, valid in zip(top_ids.tolist(), top_probs.tolist(), finite):
			
			if not valid:
				readouts.append(None)
				continue
			
			for token_id in ids:
				if token_id not in token_cache:
					# Decode the token ID into a string and store it in the cache.
					token_cache[token_id] = model.to_single_str_token(token_id)

			component_tokens = []

			# Store each token with its rank, decoded string and probability.
			for rank, (token_id, probability) in enumerate(zip(ids, probs), start=1):
				component_tokens.append({
					"rank": rank,
					"token": token_cache[token_id],
					"probability": probability,
				})
			readouts.append(component_tokens)

	return readouts


@torch.no_grad()
def decode_circuit_components(
	model: HookedTransformer,
	graph: dict,
	original_prompt: str,
	activation_cache: dict[str, torch.Tensor] | ActivationCache,
	*,
	top_k: int = 5,
	source: ActivationSource = "clean",
	_prompt: tuple[torch.Tensor, list[str]] | None = None,
	_token_cache: dict[int, str] | None = None,
) -> dict:
	"""Decode prepared original activations for components in a circuit graph.
	The readouts represent isolated component outputs, independently
	of patching contribution scores and final model predictions.
	
	Args:
		model (HookedTransformer):
			The transformer model.
		graph (dict):
			The circuit graph containing the components to decode.
			Each component requires a kind and layer, as well as a head
			index for attention components. If no position is specified,
			the last token of the selected prompt is used.
		original_prompt (str):
			The prompt used to obtain the selected source's activations.
			The parameter name is retained for compatibility.
		activation_cache (dict or ActivationCache):
			Prepared original activations, with BOS-inclusive positions.
		top_k (int, optional):
			Number of tokens to return per component.
			Must be positive and not exceed the vocabulary size. Defaults to 5.
		source (str, optional):
			Activation source, 'clean' or 'counterfactual'. Determines the
			output field; the prompt and cache must match. Defaults to 'clean'.
		_prompt (tuple[torch.Tensor, list[str]], optional):
			Previously computed token IDs and strings, used to avoid
			repeated tokenization. Defaults to None.
		_token_cache (dict[int, str], optional):
			Previously decoded token strings, reused to avoid repeated
			conversions. Defaults to None.

	Returns:
		dict:
			The same graph, updated with a 'component_logit_lens' (clean)
			or 'component_logit_lens_counterfactual' field
			for each MLP and attention node. Available readouts contain
			the selected position, its token, and the top-k tokens with
			their ranks and probabilities. Unavailable readouts are
			marked with 'available': False.
	"""
	nodes = [
		node for node in graph.get("nodes", [])
		if node.get("kind") in ("mlp", "attn")
	]

	if not nodes:
		return graph

	field = READOUT_FIELDS[source]

	# Prepare or reuse the selected prompt tokenization.
	if _prompt is None:
		tokens = model.to_tokens(original_prompt, prepend_bos=True)
		strings = cast(
			list[str],
			model.to_str_tokens(tokens[0], prepend_bos=False)
		)
	else:
		strings = _prompt[1]

	# Determine node positions, defaulting to the last prompt token.
	positions = [
		len(strings) - 1 if node.get("position") is None
		else int(node["position"])
		for node in nodes
	]

	available: list[tuple[int, torch.Tensor]] = []

	# Extract component vectors.
	for i, node in enumerate(nodes):
		node[field] = {"available": False}
		vector = _component_vector(
			model, node, activation_cache, positions[i], 0,
		)
		available.append((i, vector))

	# Compute the isolated readouts for the available component vectors.
	readouts = _isolated_readouts(
		model,[vector for _, vector in available],top_k,
		{} if _token_cache is None else _token_cache,
	)
	
	for (i, _), top_tokens in zip(available, readouts):
		if top_tokens is None:
			continue

		# Update the node with the decoded readouts.
		nodes[i][field] = {
			"available": True,
			"convention": "isolated_component_softmax",
			"position": positions[i],
			"position_token": strings[positions[i]],
			"top_tokens": top_tokens,
		}

	return graph


class LiveComponentLogitLens:
	"""Retain original activations and memoize readouts for one job and source.

	Separate instances for clean and counterfactual prompts keep activations
	and readouts source-local while sharing extraction and decoding logic.
	"""

	@torch.no_grad()
	def __init__(
		self,
		model: HookedTransformer,
		original_prompt: str,
		activation_cache: dict | ActivationCache | None = None,
		*,
		top_k: int = 5,
		source: ActivationSource = "clean",
	) -> None:
		"""Prepare and store original activations for component decoding.
		Reuse the supplied cache when available, collecting missing
		activations with at most one additional forward pass.

		Args:
			model (HookedTransformer):
				The transformer model.
			original_prompt (str):
				The prompt used to obtain the selected source's activations.
				The parameter name is retained for compatibility.
			activation_cache (dict or ActivationCache, optional):
				Previously computed original activations. Defaults to None.
			top_k (int, optional):
				The number of highest-probability tokens to return per
				component, limited to the vocabulary size. Defaults to 5.
			source (str, optional):
				Activation source, 'clean' or 'counterfactual'. The prompt and
				cache must match this source. Defaults to 'clean'.
		"""
		self.model = model
		self.original_prompt = original_prompt
		self.top_k = top_k
		self.source = source
		tokens = model.to_tokens(original_prompt, prepend_bos=True)
		strings = cast(list[str], model.to_str_tokens(tokens[0], prepend_bos=False))
		self.prompt = tokens, strings
		self.activations: dict[str, torch.Tensor] = {}
		self.readouts: dict[tuple, dict] = {}
		self.token_cache: dict[int, str] = {}
		
		names = set()

		# Extract the names of the required activation hooks..
		for layer in range(model.cfg.n_layers):
			for suffix in ("hook_mlp_out", "attn.hook_z"):
				name = f"blocks.{layer}.{suffix}"
				names.add(name)

		if activation_cache is not None:
			for name in names:
				# Reuse cached activations when available.
				if name in activation_cache:
					# Store an independent copy of the first batch element.
					self.activations[name] = (
						activation_cache[name][:1].detach().clone() # shape (1, seq_len, d_model)
					)

		missing = names - self.activations.keys()

		# Run a forward pass to collect missing activations if needed.
		if missing:
			_, cache = model.run_with_cache(
				tokens,
				names_filter=lambda name: name in missing
			)

			for name in missing:
				self.activations[name] = (
					cache[name][:1].detach().clone() # shape (1, seq_len, d_model)
				)

	def enrich(self, graph: dict) -> dict:
		"""Update the circuit graph with Component Logit Lens readouts,
		reusing cached results or decoding new components when needed.

		Args:
			graph (dict):
				The circuit graph containing the components to decode.

		Returns:
			dict:
				The same graph, updated with the selected source's readout
				field for each MLP and attention node.
		"""
		occurrences: dict[tuple, list[dict]] = {}
		field = READOUT_FIELDS[self.source]
		
		# Group occurrences of the same component at the same position.
		for node in graph.get("nodes", []):
			if node.get("kind") not in ("mlp", "attn"):
				continue
			position = len(self.prompt[1]) - 1 if node.get("position") is None else node["position"]
			key = (node["kind"], node["layer"], node.get("head"), position)
			occurrences.setdefault(key, []).append(node)

		# Select one representative per component with no cached readout.
		pending = {
			key: nodes[0] for key, nodes in occurrences.items()
			if key not in self.readouts
		}

		if pending:
			decode_circuit_components(
				self.model, {"nodes": list(pending.values())}, self.original_prompt,
				self.activations, top_k=self.top_k,
				source=self.source,
				_prompt=self.prompt, _token_cache=self.token_cache,
			)
			# Cache the newly computed readouts.
			self.readouts.update((key, node[field]) for key, node in pending.items())
		
		# Update all nodes with their corresponding readouts.
		for key, nodes in occurrences.items():
			for node in nodes:
				node[field] = self.readouts[key]
		return graph
