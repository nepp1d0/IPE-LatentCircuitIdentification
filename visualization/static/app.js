"use strict";

/* IPE circuit discovery frontend.
 *
 * The main view is an SVG grid: token positions (or heads for non-positional
 * searches) on the x axis, layers on the y axis (FINAL at the top, per layer
 * MLP above ATTN, EMB at the bottom).
 * The whole model is drawn as faint placeholder cells; discovered components
 * are rendered as head-level chips on top of it and the circuit's edges as
 * bezier links between chips (a horizontal jog = a K/V read at an earlier
 * position). Results stream in live over SSE while the search runs.
 */

const $ = (s) => document.querySelector(s);

const GUT = 64;      // left gutter for row labels
const COLW = 76;     // column width (one token position or attention head)
const ROWH = 32;     // row height (one layer band)
const HDR = 44;      // header height (position index + token)
const SVGNS = "http://www.w3.org/2000/svg";

const state = {
	config: null,
	meta: null,                 // {tokens, n_layers, n_heads, positional}
	previewVersion: 0,          // invalidates tokenize responses after edits/tab changes
	nodes: new Map(),           // id -> node dict
	edges: new Map(),           // "src->dst" -> {source, target, count, contribution}
	maxAbs: 0,
	threshold: 0,
	method: "tree",
	savedResults: { tree: null, path: null, acdc: null }, // latest successful run per algorithm
	drafts: { tree: null, path: null, acdc: null }, // unfinished form for a method with no saved results
	strategy: "threshold",
	mode: "noising",
	jobId: null,
	es: null,
	activeJob: null,              // request snapshot and stream metadata for the running job
	running: false,
	methodStatus: { tree: null, path: null, acdc: null },
	methodProgress: { tree: null, path: null, acdc: null },
	displayingLiveRun: false,
	result: null,
	view: { x: 16, y: 8, k: 1 },
	dirty: false,
	hover: null,
	pathExplorer: null,          // completed-result provenance; independent of hover/cache
	pathEntries: new Map(),     // sidebar DOM references, separate from cached result data
	pathSearchFilters: [],     // committed component filters; input text remains a live filter
	pathSearchIncludeInput: false, // include temporary Contains matches after explicit path selection
	componentSelection: null,  // {path, index}; local to the summary, never graph selection
	componentDecodingSource: null, // explicit panel preference; null uses the circuit's mode
	admitQueue: [],          // incoming admit events, revealed one by one
	fresh: new Map(),        // node id -> reveal timestamp (drives the pulse)
};

/* ------------------------------------------------------------------ utils */

function el(tag, attrs = {}, parent = null) {
	const node = document.createElementNS(SVGNS, tag);
	for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
	if (parent) parent.appendChild(node);
	return node;
}

function lines(text) {
	return text.split("\n").map((s) => s.replace(/\r/, "")).filter((s) => s.length > 0);
}

function debounce(fn, ms) {
	let t = null;
	return (...args) => {
		clearTimeout(t);
		t = setTimeout(() => fn(...args), ms);
	};
}

function cssVar(name) {
	return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function hexToRgb(hex) {
	const h = hex.replace("#", "");
	return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

function mix(a, b, t) {
	const A = hexToRgb(a), B = hexToRgb(b);
	const c = A.map((v, i) => Math.round(v + (B[i] - v) * t));
	return `rgb(${c[0]},${c[1]},${c[2]})`;
}

/* Diverging color for a signed contribution: neutral midpoint -> blue for
 * positive, red for negative, saturating at the strongest |contribution|. */
function colorFor(c) {
	const live = state.activeJob?.liveState;
	const maxAbs = live && state.nodes === live.nodes ? live.maxAbs : state.maxAbs;
	if (c === null || c === undefined || maxAbs === 0) return null;
	const t = Math.min(1, Math.abs(c) / maxAbs);
	const pole = c >= 0 ? cssVar("--pos") : cssVar("--neg");
	return mix(cssVar("--mid"), pole, 0.3 + 0.7 * t);
}

function fmt(c) {
	return (c >= 0 ? "+" : "") + c.toFixed(4);
}

function escapeHtml(value) {
	return String(value).replace(/[&<>"']/g, (ch) => ({
		"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
	})[ch]);
}

function visibleToken(token) {
	return String(token).replace(/\r\n?/g, "\n").replace(/ /g, "␠")
		.replace(/\t/g, "⇥").replace(/\n/g, "↵");
}

function fmtProbability(probability) {
	if (probability === null || probability === undefined) return "N/A";
	const value = Number(probability);
	if (!Number.isFinite(value)) return "N/A";
	return value !== 0 && Math.abs(value) < 0.0001 ? value.toExponential(3) : value.toFixed(5);
}

function nodeLabel(n) {
	if (n.kind === "final") return "FINAL";
	if (n.kind === "embed") return "EMB";
	if (n.kind === "mlp") return `MLP${n.layer}`;
	return `A${n.layer}H${n.head === null || n.head === undefined ? "*" : n.head}`;
}

/* ------------------------------------------------------------ graph state */

function clearDisplay(message = "Type a clean prompt to preview the model grid.") {
	state.pathExplorer = null;
	state.nodes = new Map();
	state.edges = new Map();
	state.admitQueue = [];
	state.fresh = new Map();
	state.maxAbs = 0;
	state.meta = null;
	state.result = null;
	state.componentDecodingSource = null;
	state.threshold = 0;
	state.hover = null;
	state.displayingLiveRun = false;
	updatePathControls();
	$("#threshold-slider").value = 0;
	$("#threshold-val").textContent = "0";
	$("#summary").innerHTML = "";
	$("#result-box").hidden = true;
	$("#download").hidden = true;
	$("#tooltip").hidden = true;
	$("#empty-state").textContent = message;
	scheduleRender();
}

function createLiveGraphState() {
	return {
		meta: null,
		nodes: new Map(),
		edges: new Map(),
		maxAbs: 0,
		threshold: 0,
		admitQueue: [],
		fresh: new Map(),
	};
}

/* Reveal admitted nodes one by one (draining faster if a burst piles up, e.g.
 * from the beam variants which admit a whole depth at once). */
function applyAdmit(ev, graphState = state) {
	mergeNode(ev.parent, graphState);
	mergeNode(ev.node, graphState);
	graphState.fresh.set(ev.node.id, performance.now());
	mergeEdge(ev.node.id, ev.parent.id, ev.contribution, ev.node.kind === "embed", graphState);
	if (ev.node.kind === "embed") markCompleteUp(ev.node.id, graphState);
}

function drainAdmitQueue(graphState, maxItems = null) {
	const n = maxItems === null
		? Math.max(1, Math.ceil(graphState.admitQueue.length / 25))
		: Math.min(maxItems, graphState.admitQueue.length);
	for (let i = 0; i < n && graphState.admitQueue.length; i++) {
		applyAdmit(graphState.admitQueue.shift(), graphState);
	}
}

setInterval(() => {
	const job = state.activeJob;
	const graphState = job?.liveState || state;
	if (!graphState.admitQueue.length) return;
	drainAdmitQueue(graphState);
	if (!job || isDisplayedJob(job)) scheduleRender();
}, 60);

function mergeNode(d, graphState = state) {
	const cur = graphState.nodes.get(d.id);
	if (!cur) {
		graphState.nodes.set(d.id, {
			...d,
			merged: d.merged || 1,
			complete: d.complete !== undefined ? d.complete : true,
			variants: d.variants ? [...d.variants] : (d.variant ? [d.variant] : []),
			kv_positions: d.kv_positions ? [...d.kv_positions]
				: (d.kv_position !== null && d.kv_position !== undefined ? [d.kv_position] : []),
		});
	} else {
		cur.merged += 1;
		for (const field of ["component_logit_lens", "component_logit_lens_counterfactual"]) {
			if (d[field]?.available || !cur[field]) cur[field] = d[field];
		}
		if (d.contribution !== null && d.contribution !== undefined) {
			if (cur.contribution === null || cur.contribution === undefined
				|| Math.abs(d.contribution) > Math.abs(cur.contribution)) {
				cur.contribution = d.contribution;
			}
		}
		if (d.variant && !cur.variants.includes(d.variant)) cur.variants.push(d.variant);
		if (d.kv_position !== null && d.kv_position !== undefined
			&& !cur.kv_positions.includes(d.kv_position)) cur.kv_positions.push(d.kv_position);
	}
	const c = graphState.nodes.get(d.id).contribution;
	if (c !== null && c !== undefined) graphState.maxAbs = Math.max(graphState.maxAbs, Math.abs(c));
}

function mergeEdge(srcId, dstId, contribution, complete = false, graphState = state) {
	if (srcId === dstId) return;
	const key = `${srcId}->${dstId}`;
	const cur = graphState.edges.get(key);
	if (!cur) {
		graphState.edges.set(key, {
			source: srcId, target: dstId, count: 1,
			contribution: contribution ?? null, complete,
		});
	} else {
		cur.count += 1;
		cur.complete = cur.complete || complete;
		if (contribution !== null && contribution !== undefined) {
			if (cur.contribution === null || Math.abs(contribution) > Math.abs(cur.contribution)) {
				cur.contribution = contribution;
			}
		}
	}
}

/* When a branch reaches an embedding, everything upstream of it (toward FINAL)
 * is part of a complete branch: flip those edges to the coral accent. */
function markCompleteUp(startId, graphState = state) {
	const bySource = new Map();
	for (const e of graphState.edges.values()) {
		if (!bySource.has(e.source)) bySource.set(e.source, []);
		bySource.get(e.source).push(e);
	}
	const stack = [startId];
	const seen = new Set();
	while (stack.length) {
		const cur = stack.pop();
		if (seen.has(cur)) continue;
		seen.add(cur);
		for (const e of bySource.get(cur) || []) {
			e.complete = true;
			stack.push(e.target);
		}
	}
}

function loadGraph(graph, graphState = state, shouldRender = true) {
	const previousNodes = new Map(graphState.nodes);
	graphState.nodes.clear();
	graphState.edges.clear();
	graphState.maxAbs = 0;
	for (const n of graph.nodes) {
		const node = { ...n };
		for (const field of ["component_logit_lens", "component_logit_lens_counterfactual"]) {
			const previousLens = previousNodes.get(n.id)?.[field];
			node[field] = n[field]?.available ? n[field] : previousLens || n[field];
		}
		graphState.nodes.set(n.id, node);
		if (n.contribution !== null && n.contribution !== undefined) {
			graphState.maxAbs = Math.max(graphState.maxAbs, Math.abs(n.contribution));
		}
	}
	for (const e of graph.edges) {
		graphState.edges.set(`${e.source}->${e.target}`, { ...e });
	}
	if (!graph.path_provenance) {
		for (const n of graphState.nodes.values()) {
			if (n.kind === "embed") markCompleteUp(n.id, graphState);
		}
	}
	if (shouldRender) scheduleRender();
}

/* -------------------------------------------------------- node exploration */

function setPathInfoOpen(open) {
	$("#path-info-popover").hidden = !open;
	$("#path-info").setAttribute("aria-expanded", String(open));
}

function setComponentDecodingInfoOpen(open) {
	const popover = $("#component-decoding-info-popover"), info = $("#component-decoding-info");
	if (open) {
		const button = info.getBoundingClientRect(), panel = $("#path-explorer").getBoundingClientRect();
		const above = button.top - Math.max(0, panel.top) - 8;
		const below = Math.min(window.innerHeight, panel.top + panel.height) - button.top - button.height - 8;
		popover.dataset.side = below > above ? "below" : "above";
		popover.style.maxHeight = `${Math.max(0, Math.min(240, window.innerHeight * 0.6, Math.max(above, below)))}px`;
	}
	popover.hidden = !open;
	info.setAttribute("aria-expanded", String(open));
}

function focusPathSortOption(option) {
	for (const item of $("#path-sort").querySelectorAll("button")) item.tabIndex = item === option ? 0 : -1;
	option?.focus({ preventScroll: true });
}

function setPathSortOpen(open, focusOption = false) {
	$("#path-sort-popover").hidden = !open;
	$("#path-sort-toggle").setAttribute("aria-expanded", String(open));
	if (open) {
		setPathInfoOpen(false);
		if (focusOption) focusPathSortOption([...$("#path-sort").querySelectorAll("button")].find((n) => n.getAttribute("aria-checked") === "true"));
	}
}

function updatePathHeader(explorer) {
	const node = state.nodes.get(explorer.nodeId);
	$("#path-heading").textContent = `Paths through ${node ? nodeLabel(node) : explorer.nodeId}`;
	const metadata = [];
	if (node) {
		if (["attn", "mlp"].includes(node.kind) && node.layer != null) metadata.push(`Layer ${node.layer}`);
		if (node.kind === "attn") metadata.push(node.head == null ? "All heads" : `Head ${node.head}`);
		if (node.kind === "embed") metadata.push("Embedding");
		if (node.kind === "final") metadata.push("Final residual");
		metadata.push(node.position == null ? "All tokens" : `Token ${node.position}`);
	}
	$("#path-node").textContent = metadata.join(" · ") || "Component metadata unavailable";
	const total = explorer.eligible.length;
	const incomplete = explorer.index.incompleteByNode.get(explorer.nodeId) || 0;
	const completeCount = document.createElement("strong");
	completeCount.textContent = `${total} complete ${total === 1 ? "path" : "paths"}`;
	const count = $("#path-count");
	count.replaceChildren(completeCount);
	if (incomplete) {
		const excluded = document.createElement("span");
		excluded.setAttribute("class", "path-incomplete-count");
		excluded.textContent = ` · ${incomplete} incomplete ${incomplete === 1 ? "branch" : "branches"} excluded`;
		count.appendChild(excluded);
	}
	$("#path-key").hidden = total === 0;
	$("#path-help").hidden = total > 0;
	$("#path-help").textContent = total ? "" : "No complete discovered paths pass through this node. The circuit is unchanged.";
}

function updatePathControls() {
	const explorer = state.pathExplorer;
	const active = Boolean(explorer?.active);
	const hasPaths = active && explorer.eligible.length > 0;
	$("#path-sort-toggle").disabled = !hasPaths;
	const order = explorer?.sortOrder || "discovery";
	for (const option of $("#path-sort").querySelectorAll("button")) {
		option.disabled = !hasPaths;
		option.setAttribute("aria-checked", String(option.value === order));
	}
	const orderLabel = { discovery: "Discovery", signed: "Signed", absolute: "Absolute" }[order];
	$("#path-sort-current").textContent = orderLabel;
	$("#path-sort-toggle").setAttribute("aria-label", `Sort paths. Current order: ${orderLabel}`);
	$("#path-legend-row").hidden = !hasPaths;
	$("#path-sort-wrap").hidden = !hasPaths;
	$("#path-score-context").hidden = !hasPaths;
	$("#path-search-row").hidden = !hasPaths;
	PathProbabilities.renderGuide($("#path-probability-guide"), hasPaths ? state.result?.meta : null,
		hasPaths ? explorer.listedPaths() : [], state.result?.params);
	if (!hasPaths) setPathSortOpen(false);
	$("#path-explorer").hidden = !active;
	$("#app").classList.toggle("exploring-paths", active);
	$("#threshold-slider").disabled = Boolean(hasPaths);
	if (!active) {
		resetPathSearch();
		setPathInfoOpen(false);
		updatePathList();
		updateSelectedPathDiagram(null);
		return;
	}
	updatePathHeader(explorer);
	const paths = explorer.listedPaths();
	$("#path-score-context").textContent = PathPresentation.scoreContext(paths, state.result?.meta);
	updatePathList();
	updateSelectedPathDiagram(explorer.index.paths.get(explorer.selectedId) || null);
}

function resetPathSearch() {
	state.pathSearchFilters = [];
	state.pathSearchIncludeInput = false;
	$("#path-search").value = "";
}

function pathSearchTerms(filters = [...state.pathSearchFilters, $("#path-search").value]) {
	return filters.map((term) => term.trim().toLowerCase()).filter(Boolean);
}

function updatePathList(scrollSelected = false) {
	const explorer = state.pathExplorer;
	const paths = explorer?.active ? explorer.listedPaths() : [];
	const terms = pathSearchTerms();
	const reference = explorer?.index.paths.get(explorer.selectedId);
	const anchor = state.nodes.get(explorer?.nodeId);
	const anchorName = anchor && PathExploration.componentName(anchor);
	const matches = paths.filter((path) => {
		const components = [...path.components];
		if (terms.length) {
			// Removed or replaced non-anchor reference components extend membership matches.
			for (const diff of PathExploration.comparePaths(reference, path).differences) {
				if (["removed", "component"].includes(diff.type) && PathExploration.componentName(diff.component) !== anchorName) {
					components.push(diff.component);
				}
			}
		}
		return terms.every((term) => components.some((component) =>
			PathExploration.componentName(component).toLowerCase().includes(term)));
	});
	const search = $("#path-search"), chips = $("#path-search-chips");
	chips.replaceChildren();
	for (const [i, filter] of state.pathSearchFilters.entries()) {
		const chip = document.createElement("span");
		chip.setAttribute("class", "path-search-chip");
		chip.setAttribute("role", "listitem");
		const label = document.createElement("span");
		label.textContent = filter;
		const remove = document.createElement("button");
		remove.type = "button";
		remove.textContent = "×";
		remove.setAttribute("aria-label", `Remove ${filter} filter`);
		remove.addEventListener("click", () => {
			state.pathSearchFilters.splice(i, 1);
			updatePathList();
			search.focus({ preventScroll: true });
		});
		chip.appendChild(label);
		chip.appendChild(remove);
		chips.appendChild(chip);
	}
	search.placeholder = state.pathSearchFilters.length ? "Add component..." : "Search component (e.g. A10H7)";
	$("#path-search-count").textContent = `${matches.length} / ${paths.length} paths`;
	$("#path-search-clear").disabled = state.pathSearchFilters.length === 0 && search.value.length === 0;
	$("#path-search-empty").hidden = terms.length === 0 || matches.length > 0;
	const list = $("#path-list");
	for (const entry of state.pathEntries.values()) PathProbabilities.dispose(entry.probabilities);
	list.replaceChildren();
	state.pathEntries.clear();
	for (const path of matches) {
		const row = document.createElement("div");
		row.setAttribute("class", "path-entry");
		row.dataset.pathId = path.id;
		row.addEventListener("click", (event) => {
			// Keep the native selection button in charge of its own clicks.
			if (!event.target.closest("button")) selectPath(path.id);
		});
		const info = document.createElement("div");
		info.setAttribute("class", "path-card-info");
		row.appendChild(info);
		const button = document.createElement("button");
		button.setAttribute("class", "path-select");
		button.type = "button";
		button.dataset.pathId = path.id;
		button.addEventListener("click", () => selectPath(path.id));
		const heading = document.createElement("span");
		heading.setAttribute("class", "path-card-heading");
		const number = document.createElement("strong");
		number.textContent = `Path ${path.ordinal}`;
		const score = document.createElement("strong");
		score.setAttribute("class", "path-score");
		score.textContent = PathPresentation.formatScore(path.score);
		const presentation = PathExploration.scorePresentation(path, state.result?.meta);
		score.title = `${presentation.text}\n${presentation.tooltip}`;
		score.setAttribute("aria-label", presentation.text);
		heading.appendChild(number);
		heading.appendChild(score);
		const summary = document.createElement("span");
		summary.setAttribute("class", "path-card-summary");
		const contains = document.createElement("span");
		contains.setAttribute("class", "path-card-contains");
		contains.hidden = true;
		const note = document.createElement("small");
		note.setAttribute("class", "path-route-note");
		button.appendChild(heading);
		button.appendChild(contains);
		button.appendChild(summary);
		button.appendChild(note);
		info.appendChild(button);
		const probabilities = document.createElement("section");
		probabilities.setAttribute("class", "path-probabilities");
		probabilities.setAttribute("aria-label", `Path ${path.ordinal} final prediction probability comparison`);
		row.appendChild(probabilities);
		list.appendChild(row);
		PathProbabilities.render(probabilities, path, state.result?.meta,
			{ sharedGuide: true, params: state.result?.params, scale: state.result?.probabilityScale });
		state.pathEntries.set(path.id, { row, button, contains, summary, note, probabilities });
	}
	list.scrollTop = 0;
	updatePathSelectionControls(scrollSelected);
}

function updateSelectedPathDiagram(path) {
	$("#selected-path-details").hidden = !path;
	$("#selected-path-meta").textContent = path ? `Path ${path.ordinal}` : "";
	const diagram = $("#selected-path-diagram");
	const changed = diagram.dataset.pathId !== (path?.id || "");
	if (changed || !path) setComponentDecodingInfoOpen(false);
	if (!path || state.componentSelection?.path !== path) state.componentSelection = null;
	PathDiagram.render(diagram, path, {
		name: PathExploration.componentName, variant: PathExploration.patchVariant,
		meta: state.result?.meta,
		occurrences: state.result?.graph?.path_provenance?.occurrences,
		selectedIndex: state.componentSelection?.index,
		onSelect: (index) => selectPathComponent(path, index),
	});
	diagram.dataset.pathId = path?.id || "";
	if (changed) diagram.scrollTop = 0;
	updateComponentDecoding();
}

function updateComponentDecoding() {
	const selection = state.componentSelection;
	const component = selection?.path.components[selection.index];
	const nodeId = selection?.path.sequence[selection.index];
	const node = state.result?.graph.nodes.find((n) => n.id === nodeId);
	const container = $("#component-decoding-content");
	const source = state.componentDecodingSource
		|| (state.result?.meta.mode === "denoising" ? "counterfactual" : "clean");
	const selector = $("#component-decoding-source");
	selector.hidden = !component;
	for (const button of selector.querySelectorAll("button")) {
		const selected = button.dataset.value === source;
		button.classList.toggle("on", selected);
		button.setAttribute("aria-pressed", String(selected));
	}
	ComponentDecoding.render(container, { component, node, meta: state.result?.meta,
		name: PathExploration.componentName, source });
	container.scrollTop = 0;
}

function selectPathComponent(path, index) {
	if (!path || state.pathExplorer?.index.paths.get(state.pathExplorer.selectedId) !== path
		|| !Number.isInteger(index) || !path.components[index]) return;
	state.componentSelection = { path, index };
	PathDiagram.select($("#selected-path-diagram"), index);
	updateComponentDecoding();
}

function updatePathSelectionControls(scrollSelected = false) {
	const explorer = state.pathExplorer;
	const reference = explorer?.index.paths.get(explorer.selectedId);
	const terms = pathSearchTerms();
	const containsTerms = state.pathSearchIncludeInput ? terms : pathSearchTerms(state.pathSearchFilters);
	for (const [id, entry] of state.pathEntries) {
		const path = explorer.index.paths.get(id);
		const matchingNames = new Set(terms.length ? [...reference.components, ...path.components]
			.map(PathExploration.componentName).filter((name) => terms.some((term) => name.toLowerCase().includes(term))) : []);
		const selected = id === reference?.id;
		entry.button.setAttribute("aria-pressed", String(selected));
		entry.row.setAttribute("data-selected", String(selected));
		const comparison = PathExploration.comparePaths(reference, path);
		const diffs = comparison.differences;
		const labels = selected ? ["Selected reference"] : diffs.length ? diffs.map(PathPresentation.differenceLabel)
			: [comparison.metadataIncomplete ? "No differences in available metadata" : "Same components and patching"];
		entry.contains.replaceChildren();
		entry.contains.hidden = true;
		if (containsTerms.length) {
			// Removed names and the left side of replacements describe the reference, not this path.
			const representedNames = new Set(diffs.filter((diff) => diff.type !== "removed").flatMap((diff) =>
				(diff.type === "component" ? diff.label.split(" → ")[1] : diff.label).match(/[\w*]+/g)));
			const names = [...new Set(path.components.map(PathExploration.componentName))]
				.filter((name) => containsTerms.some((term) => name.toLowerCase().includes(term)) && !representedNames.has(name));
			entry.contains.hidden = names.length === 0;
			if (names.length) {
				const label = document.createElement("span");
				label.textContent = "Contains:";
				entry.contains.appendChild(label);
				for (const name of names) {
					const tag = document.createElement("span");
					tag.setAttribute("class", "path-contains-tag");
					tag.textContent = name;
					entry.contains.appendChild(tag);
				}
			}
		}
		entry.summary.replaceChildren();
		for (const [i, label] of labels.entries()) {
			const line = document.createElement("span");
			if (terms.length) {
				// Keep component names separate from operation text and intervention metadata.
				for (const part of label.match(/[\w*]+|[^\w*]+/g)) {
					// Mark the union of matches so overlapping filters never nest bold elements.
					const highlighted = Array(part.length).fill(false);
					if (matchingNames.has(part)) {
						const lower = part.toLowerCase();
						for (const term of terms) {
							for (let at = lower.indexOf(term); at !== -1; at = lower.indexOf(term, at + 1)) {
								highlighted.fill(true, at, at + term.length);
							}
						}
					}
					let start = 0;
					while (start < part.length) {
						let end = start + 1;
						while (end < part.length && highlighted[end] === highlighted[start]) end++;
						const text = document.createElement(highlighted[start] ? "strong" : "span");
						text.textContent = part.slice(start, end);
						line.appendChild(text);
						start = end;
					}
				}
			} else line.textContent = label;
			if (!selected && diffs[i]) line.dataset.type = diffs[i].type;
			entry.summary.appendChild(line);
		}
		const notes = [];
		if (!selected && comparison.sameGeometry) notes.push(comparison.patchingOnly
			? "Same route · different patching" : "Same route · distinct path");
		if (comparison.metadataIncomplete) notes.push("Some intervention metadata unavailable");
		const scoreNote = PathPresentation.scoreNote(path);
		if (scoreNote) notes.push(scoreNote);
		entry.note.textContent = notes.join(" · ");
		entry.note.hidden = notes.length === 0;
		if (scrollSelected && selected) entry.button.scrollIntoView({ block: "nearest" });
	}
}

function savePathListScroll(id = state.pathExplorer?.selectedId) {
	const list = $("#path-list"), scrollTop = list.scrollTop;
	const row = state.pathEntries.get(id)?.row;
	const offset = row ? row.getBoundingClientRect().top - list.getBoundingClientRect().top : null;
	return () => {
		list.scrollTop = scrollTop;
		const selectedRow = state.pathEntries.get(id)?.row;
		// Anchor the row visually even if comparisons change its position in the rebuilt list.
		if (selectedRow && offset !== null) {
			list.scrollTop += selectedRow.getBoundingClientRect().top - list.getBoundingClientRect().top - offset;
		}
	};
}

function selectPath(id, fromGraph = false) {
	if (!state.result || !state.pathExplorer?.select(id)) return;
	const restoreScroll = fromGraph ? null : savePathListScroll(id);
	const terms = pathSearchTerms();
	if (!fromGraph && terms.length && state.pathEntries.has(id)) {
		const names = state.pathExplorer.index.paths.get(id).components
			.map((component) => PathExploration.componentName(component).toLowerCase());
		const matches = (term) => names.some((name) => name.includes(term.trim().toLowerCase()));
		state.pathSearchFilters = state.pathSearchFilters.filter(matches);
		const search = $("#path-search");
		if (!matches(search.value)) search.value = "";
	}
	state.pathSearchIncludeInput = true;
	clearHover();
	if (terms.length) updatePathList(fromGraph);
	else updatePathSelectionControls(fromGraph);
	updateSelectedPathDiagram(state.pathExplorer.index.paths.get(id));
	restoreScroll?.();
	scheduleRender();
}

function onClickNode(n) {
	const previousNodeId = state.pathExplorer?.nodeId;
	if (!state.result || !state.pathExplorer?.open(n.id)) return;
	if (n.id !== previousNodeId) resetPathSearch();
	clearHover();
	updatePathControls();
	scheduleRender();
}

/* --------------------------------------------------------------- geometry */

function rowList() {
	const rows = [{ key: "final", label: "FINAL" }];
	for (let l = state.meta.n_layers - 1; l >= 0; l--) {
		rows.push({ key: `mlp${l}`, label: `L${l} mlp` });
		rows.push({ key: `attn${l}`, label: `L${l} attn` });
	}
	rows.push({ key: "embed", label: "EMB" });
	return rows;
}

function rowKeyFor(n) {
	if (n.kind === "final") return "final";
	if (n.kind === "embed") return "embed";
	return `${n.kind}${n.layer}`;
}

/* Positional IPE searches use token columns. All position-agnostic searches
 * share ACDC's head columns, plus a trailing column for MLP / EMB / FINAL.
 * Derive this from positional metadata as well as the explicit layout so
 * previews, live runs and saved results (including older metadata) agree. */
function byHead() {
	return state.meta.layout === "head" || state.meta.positional === false;
}

function colList() {
	if (byHead()) {
		const cols = [];
		for (let h = 0; h < state.meta.n_heads; h++) cols.push({ p: h, label: "head" });
		cols.push({ p: null, label: "mlp / emb" });
		return cols;
	}
	if (!state.meta.positional) return [{ p: null, label: "any" }];
	const cols = state.meta.tokens.map((t, i) => ({ p: i, label: t }));
	for (const n of state.nodes.values()) {
		if (n.position === null || n.position === undefined) {
			cols.push({ p: null, label: "any" });
			break;
		}
	}
	return cols;
}

/* Which column a node sits in, under the active layout. */
function colKeyFor(n) {
	const v = byHead() ? n.head : n.position;
	return v === undefined ? null : v;
}

function nodeVisible(n) {
	if (n.kind === "final") return true;
	if (n.contribution === null || n.contribution === undefined) return true;
	return Math.abs(n.contribution) >= state.threshold;
}

/* ----------------------------------------------------------------- render */

function scheduleRender() {
	state.dirty = true;
}

function completedEdgeStyle(edge) {
	return { stroke: "var(--accent)",
		"stroke-width": 2.2 + Math.min(2.4, Math.log2(edge.count + 1)), opacity: 0.85 };
}

setInterval(() => {
	if (state.dirty) {
		state.dirty = false;
		render();
	}
}, 120);

function render() {
	const svg = $("#grid");
	svg.innerHTML = "";
	if (!state.meta) {
		svg.classList.remove("exploring-paths");
		$("#empty-state").style.display = "flex";
		return;
	}
	$("#empty-state").style.display = "none";

	const vp = el("g", {
		id: "viewport",
		transform: `translate(${state.view.x},${state.view.y}) scale(${state.view.k})`,
	}, svg);

	const rows = rowList();
	const cols = colList();
	const rowIdx = new Map(rows.map((r, i) => [r.key, i]));
	const colIdx = new Map(cols.map((c, i) => [c.p, i]));
	const colX = (i) => GUT + i * COLW;
	const rowY = (i) => HDR + i * ROWH;
	const width = GUT + cols.length * COLW;
	const pathView = state.pathExplorer?.view();
	const exploring = Boolean(pathView?.paths.length);
	const stableChipSlots = Boolean(state.pathExplorer?.index.available);
	svg.classList.toggle("exploring-paths", exploring);

	/* header: position index + token, then a rule */
	const gh = el("g", {}, vp);
	cols.forEach((c, i) => {
		const cx = colX(i) + COLW / 2;
		el("text", { class: "hdr-pos", x: cx, y: 12 }, gh).textContent = c.p === null ? "*" : c.p;
		const tok = (c.label || "").trim() || "·";
		el("text", { class: "hdr-tok", x: cx, y: 28 }, gh)
			.textContent = tok.length > 9 ? tok.slice(0, 8) + "…" : tok;
	});
	el("line", { class: "hdr-rule", x1: GUT - 6, y1: HDR - 8, x2: width, y2: HDR - 8 }, gh);

	/* row labels + faint skeleton cells (the whole model as background) */
	const gc = el("g", {}, vp);
	rows.forEach((r, ri) => {
		el("text", { class: "row-label", x: GUT - 10, y: rowY(ri) + ROWH / 2 }, gc).textContent = r.label;
		cols.forEach((c, ci) => {
			el("rect", {
				class: "cell", x: colX(ci) + 2, y: rowY(ri) + 2,
				width: COLW - 6, height: ROWH - 6, rx: 4,
			}, gc);
		});
	});

	/* chip layout: group nodes per cell, spread them side by side */
	// Exploration-capable results reserve filtered chip slots so revealing path
	// context never moves existing chips. Other methods keep their old layout.
	const cells = new Map(); // "rowKey|colIdx" -> [node,...]
	for (const n of state.nodes.values()) {
		if (!stableChipSlots && !nodeVisible(n)) continue;
		const ri = rowIdx.get(rowKeyFor(n));
		const ci = colIdx.get(colKeyFor(n));
		if (ri === undefined || ci === undefined) continue;
		const key = `${ri}|${ci}`;
		if (!cells.has(key)) cells.set(key, []);
		cells.get(key).push(n);
	}

	const anchors = new Map(); // id -> {cx, top, bottom}
	const gE = el("g", {}, vp); // edges under chips
	const gP = exploring ? el("g", { class: "path-overlay" }, vp) : null;
	const gAlternatives = gP ? el("g", { class: "path-alternatives" }, gP) : null;
	const gSelected = gP ? el("g", { class: "path-selection" }, gP) : null;
	const gN = el("g", {}, vp);

	for (const [key, nodesInCell] of cells) {
		const [ri, ci] = key.split("|").map(Number);
		nodesInCell.sort((a, b) => (a.head ?? -1) - (b.head ?? -1));
		const cw = (COLW - 8) / nodesInCell.length;
		nodesInCell.forEach((n, i) => {
			if (!exploring && !nodeVisible(n)) return;
			const x = colX(ci) + 4 + i * cw;
			const y = rowY(ri) + 4;
			const h = ROWH - 10;
			anchors.set(n.id, { cx: x + cw / 2, top: y, bottom: y + h });
			const freshAt = state.fresh.get(n.id);
			const age = freshAt === undefined ? Infinity : performance.now() - freshAt;
			if (age > 600) state.fresh.delete(n.id);
			const g = el("g", {
				class: "chip" + (n.complete === false ? " incomplete" : "")
					+ (age <= 600 ? " pulse" : ""),
				"data-id": n.id,
			}, gN);
			const fill = colorFor(n.contribution);
			const rect = el("rect", {
				x, y, width: Math.max(cw - 2, 10), height: h, rx: 4,
				fill: fill || "var(--surface-1)",
				stroke: fill ? (n.contribution >= 0 ? "var(--pos)" : "var(--neg)") : "var(--baseline)",
			}, g);
			// Resume the pulse mid-animation after a re-render, not from the top.
			if (age <= 600) rect.style.animationDelay = `-${(age / 1000).toFixed(3)}s`;
			const label = nodeLabel(n);
			const t = el("text", { x: x + cw / 2, y: y + h / 2 }, g);
			t.textContent = (cw < 34 && label.length > 4) ? label.replace(/^A/, "").replace("MLP", "M") : label;
			g.addEventListener("mouseenter", (ev) => onHoverNode(n, ev));
			g.addEventListener("mousemove", (ev) => onHoverNode(n, ev));
			g.addEventListener("mouseleave", clearHover);
			if (state.result && state.pathExplorer?.index.available) {
				g.setAttribute("role", "button");
				g.setAttribute("tabindex", "0");
				g.setAttribute("aria-label", `Explore discovered paths through ${n.id}`);
				g.addEventListener("click", () => onClickNode(n));
				g.addEventListener("keydown", (ev) => {
					if (ev.key !== "Enter" && ev.key !== " ") return;
					ev.preventDefault();
					onClickNode(n);
				});
			}
		});
	}

	/* edges: child (lower band) -> parent (upper band), bezier through the
	 * vertical midpoint; a horizontal offset reads as a K/V positional jog.
	 * Branches that reach an embedding are drawn in the coral accent, thicker;
	 * while the search runs every edge pumps coral dashes root -> leaves. */
	for (const e of state.edges.values()) {
		const s = anchors.get(e.source), t = anchors.get(e.target);
		if (!s || !t) continue;
		const midY = (s.top + t.bottom) / 2;
		const d = `M ${s.cx} ${s.top} C ${s.cx} ${midY}, ${t.cx} ${midY}, ${t.cx} ${t.bottom}`;
		const attrs = { class: "edge", d, "data-key": `${e.source}->${e.target}` };
		if (e.complete) {
			Object.assign(attrs, completedEdgeStyle(e));
		} else if (state.displayingLiveRun) {
			attrs.stroke = "var(--accent)";
			attrs["stroke-width"] = 1.4;
			attrs.opacity = 0.45;
		} else {
			attrs.stroke = "var(--baseline)";
			attrs["stroke-width"] = 1.2;
			attrs["stroke-dasharray"] = "3 4";
			attrs.opacity = 0.55;
		}
		if (state.displayingLiveRun) attrs.class += " searching";
		const p = el("path", attrs, gE);
		for (const path of pathView?.edges.get(`${e.source}->${e.target}`) || []) {
			const layer = path.selected ? gSelected : gAlternatives;
			const lane = path.offset === 0 ? d : PathExploration.parallelPath(s, t, path.offset);
			// Fit strokes and hit regions between neighboring fixed lanes, even
			// when a dense bundle's active lane is no longer the central one.
			const style = path.selected
				? { ...completedEdgeStyle(e), "stroke-width": Math.min(completedEdgeStyle(e)["stroke-width"], pathView.laneGap * 1.4) }
				: { stroke: "var(--path-alternative)", "stroke-width": Math.min(1.4, pathView.laneGap * 0.5), opacity: 0.8 };
			el("path", { class: `path-stroke ${path.selected ? "path-selected" : "path-alternative"}`,
				"data-path-id": path.id, "data-key": `${e.source}->${e.target}`, d: lane,
				...style }, layer);
			// Hit regions follow each path's own lane rather than choosing an
			// arbitrary member of a merged edge. Keep neighboring regions narrow.
			const hit = el("path", { class: "path-hit", d: lane, "data-path-id": path.id,
				"data-key": `${e.source}->${e.target}`,
				"stroke-width": Math.min(5, pathView.laneGap * 0.85),
				"aria-label": `Select Path ${path.ordinal}` }, layer);
			hit.addEventListener("click", (ev) => {
				ev.stopPropagation();
				selectPath(path.id, true);
			});
			hit.addEventListener("mouseenter", (ev) => onHoverEdge(e, ev));
			hit.addEventListener("mousemove", moveTooltip);
			hit.addEventListener("mouseleave", clearHover);
		}
		if (state.displayingLiveRun) {
			// Keep the dash phase continuous across re-renders.
			p.style.animationDelay = `-${((performance.now() / 1000) % 0.9).toFixed(3)}s`;
		}
		p.addEventListener("mouseenter", (ev) => onHoverEdge(e, ev));
		p.addEventListener("mousemove", moveTooltip);
		p.addEventListener("mouseleave", clearHover);
	}

	applyHighlight();
}

/* -------------------------------------------------------------- highlight */

function relatedSet(id) {
	const up = new Map(), down = new Map();
	for (const e of state.edges.values()) {
		if (!up.has(e.source)) up.set(e.source, []);
		up.get(e.source).push(e);
		if (!down.has(e.target)) down.set(e.target, []);
		down.get(e.target).push(e);
	}
	const nodes = new Set([id]);
	const edges = new Set();
	const walk = (start, adj, next) => {
		const stack = [start];
		while (stack.length) {
			const cur = stack.pop();
			for (const e of adj.get(cur) || []) {
				edges.add(`${e.source}->${e.target}`);
				const n = next(e);
				if (!nodes.has(n)) { nodes.add(n); stack.push(n); }
			}
		}
	};
	walk(id, up, (e) => e.target);    // toward FINAL
	walk(id, down, (e) => e.source);  // toward the leaves
	return { nodes, edges };
}

function applyHighlight() {
	const svg = $("#grid");
	const chips = svg.querySelectorAll(".chip");
	const edges = svg.querySelectorAll(".edge");
	const pathView = state.pathExplorer?.view();
	if (pathView?.paths.length) {
		// Persistent provenance selection takes precedence over temporary hover.
		// Tooltips still work; hovering never replaces the explored/selected path.
		chips.forEach((c) => {
			c.classList.toggle("dim", !pathView.focusNodes.has(c.dataset.id));
			c.classList.toggle("hovered", Boolean(state.hover?.nodes.has(c.dataset.id)));
		});
		edges.forEach((e) => { e.classList.add("dim"); e.classList.remove("hot"); });
		return;
	}
	chips.forEach((c) => c.classList.remove("hovered"));
	if (!state.hover) {
		chips.forEach((c) => c.classList.remove("dim"));
		edges.forEach((e) => { e.classList.remove("dim"); e.classList.remove("hot"); });
		return;
	}
	const rel = state.hover;
	chips.forEach((c) => c.classList.toggle("dim", !rel.nodes.has(c.dataset.id)));
	edges.forEach((e) => {
		const on = rel.edges.has(e.dataset.key);
		e.classList.toggle("dim", !on);
		e.classList.toggle("hot", on);
	});
}

function onHoverNode(n, ev) {
	n = state.nodes.get(n.id) || n;
	state.hover = relatedSet(n.id);
	applyHighlight();
	// Use the displayed circuit's mode, not the form for the next experiment.
	const counterfactual = state.meta?.mode === "denoising";
	const tokens = (counterfactual ? state.meta?.cf_tokens : state.meta?.tokens) || [];
	const rowsOut = [`<div class="tt-title">${escapeHtml(nodeLabel(n))}</div>`];
	if (n.position !== null && n.position !== undefined) {
		rowsOut.push(`position ${escapeHtml(n.position)} <span class="tt-dim">${escapeHtml(visibleToken(tokens[n.position] ?? ""))}</span>`);
	} else {
		rowsOut.push(`<span class="tt-dim">position-agnostic</span>`);
	}
	if (n.contribution !== null && n.contribution !== undefined) rowsOut.push(`contribution <b>${fmt(n.contribution)}</b>`);
	if (n.kind === "embed" && n.contribution === 0) {
		rowsOut.push(`<span class="tt-dim">zero isolated effect — the clean and counterfactual
			embeddings are identical at this position, so patching it does nothing</span>`);
	}
	if (n.variants && n.variants.length) rowsOut.push(`patched streams: ${escapeHtml(n.variants.join(", "))}`);
	if (n.kv_positions && n.kv_positions.length) {
		rowsOut.push(`K/V read at: ${n.kv_positions.map((p) => `${escapeHtml(p)} ${escapeHtml(visibleToken(tokens[p] ?? ""))}`).join(", ")}`);
	}
	if (n.merged > 1 && state.method !== "acdc") rowsOut.push(`<span class="tt-dim">${escapeHtml(n.merged)} tree nodes merged</span>`);
	if (n.complete === false) rowsOut.push(`<span class="tt-dim">on a pruned branch (never reached EMB)</span>`);
	if (n.kind === "mlp" || n.kind === "attn") {
		const lens = counterfactual ? n.component_logit_lens_counterfactual : n.component_logit_lens;
		rowsOut.push(`<br><div class="tt-title">Component Logit Lens (Top 5 Tokens)</div>`);
		rowsOut.push(`<span class="tt-dim">${counterfactual ? "Counterfactual Decoding" : "Clean Decoding"}</span>`);
		if (!lens || lens.available !== true) {
			rowsOut.push(`<span class="tt-dim">Readout unavailable for this component.</span>`);
		} else {
			for (const [index, item] of (lens.top_tokens || []).slice(0, 5).entries()) {
				const rank = Number.isInteger(item.rank) ? item.rank : index + 1;
				rowsOut.push(`${rank}. <code>${escapeHtml(visibleToken(item.token ?? ""))}</code>: <b>${escapeHtml(fmtProbability(item.probability))}</b>`);
			}
		}
	}
	showTooltip(rowsOut.join("<br>"), ev);
}

function onHoverEdge(e, ev) {
	const acdc = state.method === "acdc";
	state.hover = { nodes: new Set([e.source, e.target]), edges: new Set([`${e.source}->${e.target}`]) };
	applyHighlight();
	const s = state.nodes.get(e.source), t = state.nodes.get(e.target);
	const rows = [`<div class="tt-title">${escapeHtml(s ? nodeLabel(s) : e.source)} &rarr; ${escapeHtml(t ? nodeLabel(t) : e.target)}</div>`];
	if (e.contribution !== null && e.contribution !== undefined) {
		rows.push(acdc
			? `strongest effect of cutting it: <b>${fmt(e.contribution)}</b>`
			: `strongest branch: <b>${fmt(e.contribution)}</b>`);
	}
	if (e.count > 1) {
		rows.push(`<span class="tt-dim">${e.count} ${acdc ? "hook-level" : "tree"} edges merged</span>`);
	}
	rows.push(e.complete
		? `<span class="tt-dim">on a complete branch (reaches EMB)</span>`
		: `<span class="tt-dim">pruned branch</span>`);
	showTooltip(rows.join("<br>"), ev);
}

function clearHover() {
	state.hover = null;
	applyHighlight();
	$("#tooltip").hidden = true;
}

function showTooltip(html, ev) {
	const tt = $("#tooltip");
	tt.innerHTML = html;
	tt.hidden = false;
	moveTooltip(ev);
}

function moveTooltip(ev) {
	const tt = $("#tooltip");
	if (tt.hidden) return;
	const wrap = $("#canvas-wrap").getBoundingClientRect();
	let x = ev.clientX - wrap.left + 14;
	let y = ev.clientY - wrap.top + 14;
	if (x + tt.offsetWidth > wrap.width - 8) x = ev.clientX - wrap.left - tt.offsetWidth - 10;
	if (y + tt.offsetHeight > wrap.height - 8) y = ev.clientY - wrap.top - tt.offsetHeight - 10;
	tt.style.left = `${x}px`;
	tt.style.top = `${y}px`;
}

/* ---------------------------------------------------------------- pan/zoom */

function setupPanZoom() {
	const svg = $("#grid");
	let panning = null;
	svg.addEventListener("pointerdown", (e) => {
		if (e.target.closest(".chip") || e.target.closest(".edge") || e.target.closest(".path-hit")) return;
		panning = { x: e.clientX, y: e.clientY, vx: state.view.x, vy: state.view.y };
		svg.classList.add("panning");
		svg.setPointerCapture(e.pointerId);
	});
	svg.addEventListener("pointermove", (e) => {
		if (!panning) return;
		state.view.x = panning.vx + (e.clientX - panning.x);
		state.view.y = panning.vy + (e.clientY - panning.y);
		$("#viewport")?.setAttribute("transform",
			`translate(${state.view.x},${state.view.y}) scale(${state.view.k})`);
	});
	svg.addEventListener("pointerup", () => { panning = null; svg.classList.remove("panning"); });
	svg.addEventListener("wheel", (e) => {
		e.preventDefault();
		const rect = svg.getBoundingClientRect();
		const mx = e.clientX - rect.left, my = e.clientY - rect.top;
		const k0 = state.view.k;
		const k = Math.min(3, Math.max(0.25, k0 * (e.deltaY < 0 ? 1.12 : 0.89)));
		state.view.x = mx - ((mx - state.view.x) / k0) * k;
		state.view.y = my - ((my - state.view.y) / k0) * k;
		state.view.k = k;
		$("#viewport")?.setAttribute("transform",
			`translate(${state.view.x},${state.view.y}) scale(${state.view.k})`);
	}, { passive: false });
	$("#zoom-in").addEventListener("click", () => { state.view.k = Math.min(3, state.view.k * 1.2); scheduleRender(); });
	$("#zoom-out").addEventListener("click", () => { state.view.k = Math.max(0.25, state.view.k / 1.2); scheduleRender(); });
	$("#zoom-reset").addEventListener("click", () => { state.view = { x: 16, y: 8, k: 1 }; scheduleRender(); });
}

/* Inspector-only presentation controls; never change paths or the SVG view. */
function setupPathInspector() {
	const app = $("#app"), panel = $("#path-explorer"), handle = $("#path-resize-handle");
	const search = $("#path-search");
	search.addEventListener("input", () => {
		state.pathSearchIncludeInput = false;
		updatePathList();
	});
	search.addEventListener("keydown", (event) => {
		if (event.isComposing) return;
		if (event.key === "Backspace" && document.activeElement === search && search.value === "" && state.pathSearchFilters.length) {
			event.preventDefault();
			state.pathSearchFilters.pop();
			updatePathList();
			return;
		}
		if (event.key !== "Enter") return;
		event.preventDefault();
		const restoreScroll = savePathListScroll();
		const filter = search.value.trim();
		if (filter && !state.pathSearchFilters.some((term) => term.toLowerCase() === filter.toLowerCase())) {
			state.pathSearchFilters.push(filter);
		}
		state.pathSearchIncludeInput = false;
		search.value = "";
		updatePathList();
		restoreScroll();
	});
	$("#path-search-clear").addEventListener("click", () => {
		resetPathSearch();
		updatePathList();
		search.focus({ preventScroll: true });
	});
	const info = $("#path-info"), infoWrap = $("#path-info-wrap");
	const decodingInfo = $("#component-decoding-info"), decodingInfoWrap = $("#component-decoding-info-wrap");
	decodingInfo.addEventListener("click", () => {
		setPathInfoOpen(false);
		setPathSortOpen(false);
		setComponentDecodingInfoOpen($("#component-decoding-info-popover").hidden);
	});
	decodingInfoWrap.addEventListener("focusout", (event) => {
		if (!decodingInfoWrap.contains(event.relatedTarget)) setComponentDecodingInfoOpen(false);
	});
	const repositionDecodingInfo = () => {
		if (!$("#component-decoding-info-popover").hidden) setComponentDecodingInfoOpen(true);
	};
	panel.addEventListener("scroll", repositionDecodingInfo);
	window.addEventListener("scroll", repositionDecodingInfo);
	window.addEventListener("resize", repositionDecodingInfo);
	const sortToggle = $("#path-sort-toggle"), sortWrap = $("#path-sort-wrap");
	const sortOptions = [...$("#path-sort").querySelectorAll("button")];
	sortToggle.addEventListener("click", () => setPathSortOpen($("#path-sort-popover").hidden, true));
	sortToggle.addEventListener("keydown", (event) => {
		if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
		event.preventDefault();
		setPathSortOpen(true);
		focusPathSortOption(event.key === "ArrowUp" ? sortOptions.at(-1) : sortOptions[0]);
	});
	for (const [index, option] of sortOptions.entries()) {
		option.addEventListener("click", () => {
			if (!state.pathExplorer?.setSortOrder(option.value)) return;
			updatePathControls();
			setPathSortOpen(false);
			sortToggle.focus({ preventScroll: true });
		});
		option.addEventListener("keydown", (event) => {
			const next = { ArrowDown: (index + 1) % sortOptions.length, ArrowUp: (index + sortOptions.length - 1) % sortOptions.length,
				Home: 0, End: sortOptions.length - 1 }[event.key];
			if (next === undefined) return;
			event.preventDefault();
			focusPathSortOption(sortOptions[next]);
		});
	}
	sortWrap.addEventListener("focusout", (event) => {
		if (!sortWrap.contains(event.relatedTarget)) setPathSortOpen(false);
	});
	info.addEventListener("click", () => {
		setPathSortOpen(false);
		setPathInfoOpen($("#path-info-popover").hidden);
	});
	infoWrap.addEventListener("focusout", (event) => {
		if (!infoWrap.contains(event.relatedTarget)) setPathInfoOpen(false);
	});
	document.addEventListener("pointerdown", (event) => {
		if (!decodingInfoWrap.contains(event.target)) setComponentDecodingInfoOpen(false);
		if (!infoWrap.contains(event.target)) setPathInfoOpen(false);
		if (!sortWrap.contains(event.target)) setPathSortOpen(false);
	});
	document.addEventListener("keydown", (event) => {
		if (event.key === "Escape") {
			if (!$("#component-decoding-info-popover").hidden) {
				setComponentDecodingInfoOpen(false);
				decodingInfo.focus({ preventScroll: true });
			}
			setPathInfoOpen(false);
			if (!$("#path-sort-popover").hidden) {
				setPathSortOpen(false);
				sortToggle.focus({ preventScroll: true });
			}
		}
	});

	const desktop = window.matchMedia("(min-width: 1101px)");
	// Read the actual grid-track default once, before drag/resize sets an override.
	const defaultWidth = Number.parseFloat(getComputedStyle(app).getPropertyValue("--path-inspector-width")) || 480;
	let preferredWidth = defaultWidth, drag = null;
	const bounds = () => ({ min: 340,
		max: Math.max(340, Math.min(720, app.getBoundingClientRect().width - $("#sidebar").getBoundingClientRect().width - 320)) });
	const applyWidth = () => {
		const { min, max } = bounds();
		const width = Math.round(Math.max(min, Math.min(max, preferredWidth)));
		app.style.setProperty("--path-inspector-width", `${width}px`);
		handle.setAttribute("aria-valuemin", min);
		handle.setAttribute("aria-valuemax", max);
		handle.setAttribute("aria-valuenow", width);
		handle.setAttribute("aria-valuetext", `${width} pixels`);
		handle.setAttribute("aria-disabled", String(!desktop.matches));
		handle.tabIndex = desktop.matches ? 0 : -1;
	};
	const finishResize = () => {
		const pointerId = drag?.pointerId;
		drag = null;
		app.classList.remove("resizing-path-inspector");
		if (pointerId !== undefined && handle.hasPointerCapture(pointerId)) handle.releasePointerCapture(pointerId);
	};
	handle.addEventListener("pointerdown", (event) => {
		if (!desktop.matches || panel.hidden || event.button !== 0 || event.isPrimary === false) return;
		event.preventDefault();
		event.stopPropagation();
		drag = { pointerId: event.pointerId, x: event.clientX, width: panel.getBoundingClientRect().width };
		handle.setPointerCapture(event.pointerId);
		app.classList.add("resizing-path-inspector");
	});
	handle.addEventListener("pointermove", (event) => {
		if (!drag || event.pointerId !== drag.pointerId) return;
		const { min, max } = bounds();
		preferredWidth = Math.max(min, Math.min(max, drag.width + drag.x - event.clientX));
		applyWidth();
	});
	for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) handle.addEventListener(type, finishResize);
	handle.addEventListener("keydown", (event) => {
		if (!desktop.matches || panel.hidden) return;
		const { min, max } = bounds();
		const width = Number(handle.getAttribute("aria-valuenow"));
		const step = event.shiftKey ? 50 : 20;
		const widths = { ArrowLeft: Math.min(max, width + step), ArrowRight: Math.max(min, width - step), Home: min, End: max };
		if (!(event.key in widths)) return;
		event.preventDefault();
		preferredWidth = widths[event.key];
		applyWidth();
	});
	handle.addEventListener("dblclick", () => { preferredWidth = defaultWidth; applyWidth(); });
	const onResize = () => { finishResize(); applyWidth(); };
	window.addEventListener("resize", onResize);
	desktop.addEventListener("change", onResize);
	applyWidth();
}

/* -------------------------------------------------------------------- API */

async function api(path, body) {
	const res = await fetch(path, {
		method: body === undefined ? "GET" : "POST",
		headers: { "Content-Type": "application/json" },
		body: body === undefined ? undefined : JSON.stringify(body),
	});
	if (!res.ok) {
		let detail = res.statusText;
		try { detail = (await res.json()).detail || detail; } catch { /* not json */ }
		throw new Error(detail);
	}
	return res.json();
}

async function loadConfig() {
	state.config = await api("/api/config");
	$("#device-chip").textContent = `device: ${state.config.device}`;
	const modelSel = $("#model");
	for (const m of state.config.models) {
		const o = document.createElement("option");
		o.value = o.textContent = m;
		modelSel.appendChild(o);
	}
	const metricSel = $("#metric");
	for (const m of state.config.metrics) {
		const o = document.createElement("option");
		o.value = o.textContent = m;
		metricSel.appendChild(o);
	}
	const acdcSel = $("#acdc-metric");
	for (const m of state.config.acdc_metrics || []) {
		const o = document.createElement("option");
		o.value = o.textContent = m;
		acdcSel.appendChild(o);
	}
	if (state.result) restoreParams(state.result.params, state.method);
	updateModeHint();
	applyMethod();
}

const tokenizePreview = debounce(async () => {
	if (state.result || state.displayingLiveRun
		|| (state.activeJob?.method === state.method && state.activeJob.displayActive)) return;
	const method = state.method;
	const prompt = lines($("#prompts").value)[0];
	if (!prompt) return;
	const model = $("#model").value;
	const positional = $("#positional").checked;
	const version = ++state.previewVersion;
	$("#empty-state").textContent = "Tokenizing (first call loads the model)…";
	$("#empty-state").style.display = "flex";
	try {
		const out = await api("/api/tokenize", { model, prompt });
		if (version !== state.previewVersion || state.result || state.displayingLiveRun
			|| state.method !== method || lines($("#prompts").value)[0] !== prompt
			|| $("#model").value !== model || $("#positional").checked !== positional
			|| (state.activeJob?.method === method && state.activeJob.displayActive)) return;
		state.meta = {
			tokens: out.tokens,
			n_layers: out.n_layers,
			n_heads: out.n_heads,
			positional,
			layout: method === "acdc" ? "head" : "position",
		};
		scheduleRender();
	} catch (e) {
		if (version !== state.previewVersion || state.method !== method
			|| state.result || state.displayingLiveRun
			|| lines($("#prompts").value)[0] !== prompt || $("#model").value !== model
			|| (state.activeJob?.method === method && state.activeJob.displayActive)) return;
		$("#empty-state").textContent = `Tokenize failed: ${e.message}`;
	}
}, 600);

/* ----------------------------------------------------------------- search */

function setRunning(on) {
	state.running = on;
	$("#run").disabled = on;
	$("#load-graph").disabled = on;
	$("#load-graph").title = on ? "Wait for discovery to finish or cancel it before loading a graph." : "";
	$("#cancel").hidden = !on;
	refreshMethodStatus();
}

function setStatus(msg, method = state.method) {
	state.methodStatus[method] = msg;
	if (method === state.method) refreshMethodStatus();
}

function setProgress(frac, txt, method = state.method) {
	state.methodProgress[method] = { frac, text: txt };
	if (method === state.method) refreshMethodStatus();
}

function refreshMethodStatus() {
	const method = state.method;
	const status = state.methodStatus[method];
	const progress = state.methodProgress[method];
	const runningHere = state.running && state.activeJob?.method === method;
	$("#status").hidden = status === null && !runningHere;
	$("#status-msg").textContent = status || "";
	$("#progress-fill").style.width = `${Math.round((progress?.frac ?? 0) * 100)}%`;
	$("#progress-txt").textContent = progress?.text || "";
}

async function runSearch() {
	const body = {
		model: $("#model").value,
		prompts: lines($("#prompts").value),
		targets: lines($("#targets").value),
		cf_prompts: lines($("#cf-prompts").value),
		cf_targets: lines($("#cf-targets").value),
		method: state.method,
		strategy: state.strategy,
		mode: state.mode,
		min_contribution: parseFloat($("#min-contribution").value) || 0.05,
		max_width: parseInt($("#max-width").value, 10) || 20,
		metric: $("#metric").value,
		positional: $("#positional").checked,
		include_negative: $("#include-negative").checked,
		acdc_metric: $("#acdc-metric").value,
		acdc_threshold: parseFloat($("#acdc-threshold").value) || 0,
		acdc_abs_threshold: $("#acdc-abs-threshold").checked,
	};
	if (!body.prompts.length) return setStatus("Enter at least one clean prompt.");

	if (state.method === "acdc") {
		const needs = state.config ? state.config.acdc_metrics_needing_targets : [];
		const needsCf = state.config ? state.config.acdc_metrics_needing_cf_targets : [];
		if (needs.includes(body.acdc_metric) && body.targets.length !== body.prompts.length) {
			$("#status").hidden = false;
			return setStatus(`ACDC metric ${body.acdc_metric} needs one target per prompt.`);
		}
		if (needsCf.includes(body.acdc_metric) && body.cf_targets.length !== body.prompts.length) {
			$("#status").hidden = false;
			return setStatus(`ACDC metric ${body.acdc_metric} needs one counterfactual target per prompt.`);
		}
		return submit(body);
	}

	if (body.metric !== "kl_divergence" && body.targets.length !== body.prompts.length) {
		$("#status").hidden = false;
		return setStatus("Provide one target per prompt.");
	}
	if (body.mode === "denoising") {
		if (!body.cf_prompts.length) {
			$("#status").hidden = false;
			return setStatus("Denoising needs counterfactual prompts to patch clean activations back into.");
		}
		if (state.config && !state.config.denoising_metrics.includes(body.metric)) {
			$("#status").hidden = false;
			return setStatus(`Denoising is only supported for metrics: ${state.config.denoising_metrics.join(", ")}.`);
		}
	}

	return submit(body);
}

async function submit(body) {
	state.previewVersion += 1;
	const job = {
		method: body.method,
		params: JSON.parse(JSON.stringify(body)),
		meta: null,
		liveState: createLiveGraphState(),
		completed: false,
		displayActive: true,
	};
	state.activeJob = job;
	setRunning(true);
	setStatus("Submitting job…", job.method);
	setProgress(0, "", job.method);
	clearDisplay("Searching for a circuit…");
	job.displayActive = true;

	try {
		const out = await api("/api/search", body);
		if (state.activeJob !== job) return;
		state.jobId = out.job_id;
		openStream(out.job_id, job);
	} catch (e) {
		if (state.activeJob !== job) return;
		state.activeJob = null;
		state.jobId = null;
		setStatus(`Error: ${e.message}`, job.method);
		setRunning(false);
		if (state.method === job.method) restoreMethodResult(job.method);
	}
}

function isDisplayedJob(job) {
	return state.activeJob === job && job.displayActive && state.method === job.method;
}

function attachLiveGraph(job, restoreControls = false) {
	const live = job.liveState;
	drainAdmitQueue(live, live.admitQueue.length);
	state.meta = live.meta ? { ...live.meta } : null;
	state.nodes = live.nodes;
	state.edges = live.edges;
	state.maxAbs = live.maxAbs;
	state.threshold = live.threshold;
	state.admitQueue = live.admitQueue;
	state.fresh = live.fresh;
	state.result = null;
	state.pathExplorer = null;
	updatePathControls();
	state.hover = null;
	state.displayingLiveRun = Boolean(live.meta);
	$("#summary").innerHTML = "";
	$("#result-box").hidden = true;
	$("#download").hidden = true;
	if (restoreControls) restoreParams(job.params, job.method);
	scheduleRender();
}

function openStream(jobId, job) {
	if (state.es) state.es.close();
	const es = new EventSource(`/api/search/${jobId}/events`);
	state.es = es;
	es.onmessage = (msg) => {
		const ev = JSON.parse(msg.data);
		switch (ev.event) {
			case "status":
				setStatus(ev.message || ev.status, job.method);
				break;
			case "meta":
				job.meta = {
					tokens: ev.tokens, cf_tokens: ev.cf_tokens, mode: ev.mode, n_layers: ev.n_layers,
					n_heads: ev.n_heads, positional: ev.positional,
					layout: ev.layout || (job.method === "acdc" ? "head" : "position"),
				};
				job.liveState.meta = { ...job.meta };
				setStatus("Searching…", job.method);
				if (isDisplayedJob(job)) {
					attachLiveGraph(job);
				}
				break;
			case "progress":
				// ACDC: one event per pruning step, occasionally carrying a
				// snapshot of the graph as it shrinks.
				setProgress(ev.frac ?? 0, ev.text || "", job.method);
				if (ev.message) setStatus(ev.message, job.method);
				if (ev.graph) loadGraph(ev.graph, job.liveState, isDisplayedJob(job));
				break;
			case "depth_start":
				setProgress(0, `depth ${ev.depth} · frontier ${ev.frontier_size}`, job.method);
				break;
			case "leaf_done":
				setProgress(ev.leaf / ev.n_leaves, `depth ${ev.depth} · leaf ${ev.leaf}/${ev.n_leaves}`, job.method);
				break;
			case "depth_end":
				setProgress(1, `depth ${ev.depth} done · admitted ${ev.admitted}`, job.method);
				break;
			case "admit":
				job.liveState.admitQueue.push(ev);
				break;
			case "path_complete":
				const graphState = job.liveState;
				for (const n of ev.path) {
					mergeNode(n, graphState);
					graphState.fresh.set(n.id, performance.now());
				}
				for (let i = 0; i + 1 < ev.path.length; i++) {
					mergeEdge(ev.path[i].id, ev.path[i + 1].id,
						ev.path[i].contribution ?? ev.contribution, true, graphState);
				}
				if (isDisplayedJob(job)) scheduleRender();
				break;
			case "result":
				job.completed = true;
				const method = ev.meta.method || job.method;
				const resultMeta = {
					...(job.meta || {}),
					...ev.meta,
					method,
					layout: ev.meta.layout || job.meta?.layout
						|| (method === "acdc" ? "head" : "position"),
				};
				if (Object.prototype.hasOwnProperty.call(state.savedResults, method)) {
					state.savedResults[method] = {
						graph: ev.graph,
						meta: resultMeta,
						params: job.params,
					};
					state.drafts[method] = null;
				}
				if (state.method === method) restoreSavedResult(method);
				setProgress(1, "", method);
				setStatus(`Done in ${ev.meta.runtime}s.`, method);
				break;
			case "end":
				es.close();
				if (!job.completed && state.method === job.method) restoreMethodResult(job.method);
				finishJob(job);
				if (ev.status !== "complete") setStatus(`Search ${ev.status}.`, job.method);
				break;
		}
	};
	es.onerror = () => {
		// The stream ends when the job does; report only if still running.
		if (state.running) setStatus("Stream interrupted — check the server log.", job.method);
		es.close();
		if (!job.completed && state.method === job.method) restoreMethodResult(job.method);
		finishJob(job);
	};
}

function finishJob(job) {
	if (state.activeJob !== job) return;
	state.activeJob = null;
	state.jobId = null;
	state.es = null;
	state.displayingLiveRun = false;
	setRunning(false);
	scheduleRender();
}

function restoreMethodResult(method) {
	const saved = state.savedResults[method];
	if (saved) restoreSavedResult(method);
	else clearDisplay("No completed circuit for this algorithm. Run discovery to create one.");
}

function restoreSavedResult(method) {
	const saved = state.savedResults[method];
	if (!saved) {
		clearDisplay("No completed circuit for this algorithm. Run discovery to create one.");
		return;
	}
	if (state.activeJob && state.activeJob.method === method) {
		state.activeJob.displayActive = false;
	}
	state.drafts[method] = null;
	state.method = method;
	clearDisplay();
	state.meta = { ...saved.meta };
	loadGraph(saved.graph);
	state.result = { graph: saved.graph, meta: saved.meta, params: saved.params };
	state.pathExplorer = new PathExploration.Explorer(PathExploration.buildIndex(saved.graph, method));
	state.result.probabilityScale = PathProbabilities.scaleFor(state.pathExplorer.index.paths.values(), saved.meta);
	restoreParams(saved.params || {
		positional: saved.meta.positional,
		...(method === "acdc" ? { acdc_metric: saved.meta.metric } : {
			metric: saved.meta.metric, strategy: saved.meta.strategy, mode: saved.meta.mode,
		}),
	}, method);
	showSummary(saved.meta);
	updatePathControls();
	scheduleRender();
}

function captureFormState() {
	return {
		model: $("#model").value,
		prompts: $("#prompts").value,
		targets: $("#targets").value,
		cf_prompts: $("#cf-prompts").value,
		cf_targets: $("#cf-targets").value,
		strategy: state.strategy,
		mode: state.mode,
		min_contribution: $("#min-contribution").value,
		max_width: $("#max-width").value,
		metric: $("#metric").value,
		positional: $("#positional").checked,
		include_negative: $("#include-negative").checked,
		acdc_metric: $("#acdc-metric").value,
		acdc_threshold: $("#acdc-threshold").value,
		acdc_abs_threshold: $("#acdc-abs-threshold").checked,
	};
}

function restoreDraft(draft, method) {
	applyFormState(draft, method);
}

function restoreParams(params, method) {
	if (!params) return;
	// An exported model/metric may not be in this server's configured choices.
	for (const [selector, key] of [["#model", "model"], ["#metric", "metric"], ["#acdc-metric", "acdc_metric"]]) {
		if (params[key] && ![...$(selector).options].some((option) => option.value === params[key])) {
			const option = document.createElement("option");
			option.value = option.textContent = params[key];
			$(selector).appendChild(option);
		}
	}
	applyFormState({
		...params,
		prompts: (params.prompts || []).join("\n"),
		targets: (params.targets || []).join("\n"),
		cf_prompts: (params.cf_prompts || []).join("\n"),
		cf_targets: (params.cf_targets || []).join("\n"),
	}, method);
}

function resetFormToDefaults(method) {
	applyFormState({
		model: state.config?.models?.[0] ?? $("#model").options[0]?.value ?? "",
		prompts: "",
		targets: "",
		cf_prompts: "",
		cf_targets: "",
		strategy: "threshold",
		mode: "noising",
		min_contribution: "0.05",
		max_width: "20",
		metric: state.config?.metrics?.[0] ?? $("#metric").options[0]?.value ?? "",
		positional: true,
		include_negative: true,
		acdc_metric: state.config?.acdc_metrics?.[0] ?? $("#acdc-metric").options[0]?.value ?? "",
		acdc_threshold: "0.0575",
		acdc_abs_threshold: false,
	}, method);
}

function applyFormState(values, method) {
	$("#model").value = values.model || state.config?.models?.[0] || $("#model").options[0]?.value || "";
	$("#prompts").value = values.prompts ?? "";
	$("#targets").value = values.targets ?? "";
	$("#cf-prompts").value = values.cf_prompts ?? "";
	$("#cf-targets").value = values.cf_targets ?? "";
	$("#min-contribution").value = values.min_contribution ?? "0.05";
	$("#max-width").value = values.max_width ?? "20";
	$("#metric").value = values.metric || state.config?.metrics?.[0] || $("#metric").options[0]?.value || "";
	$("#positional").checked = values.positional ?? true;
	$("#include-negative").checked = values.include_negative ?? true;
	$("#acdc-metric").value = values.acdc_metric || state.config?.acdc_metrics?.[0]
		|| $("#acdc-metric").options[0]?.value || "";
	$("#acdc-threshold").value = values.acdc_threshold ?? "0.0575";
	$("#acdc-abs-threshold").checked = values.acdc_abs_threshold ?? false;
	state.method = method;
	state.strategy = values.strategy ?? "threshold";
	state.mode = values.mode ?? "noising";
	setSegValue("#method-seg", state.method);
	setSegValue("#strategy-seg", state.strategy);
	setSegValue("#mode-seg", state.mode);
	applyMethod();
	updateStrategyFields();
	updateModeHint();
}

function showSummary(meta) {
	const bits = [
		`<b>${escapeHtml(meta.method)}</b> search (${escapeHtml(meta.strategy ?? "unavailable")}), <b>${escapeHtml(meta.mode ?? "unavailable")}</b>, metric <b>${escapeHtml(meta.metric ?? "unavailable")}</b>`,
		`runtime <b>${meta.runtime == null ? "Unavailable" : `${escapeHtml(meta.runtime)}s`}</b>`,
		`${escapeHtml(meta.n_nodes)} grid nodes, ${escapeHtml(meta.n_edges)} edges`,
	];
	if (meta.joint_tree_contribution !== null && meta.joint_tree_contribution !== undefined) {
		bits.push(`joint tree contribution <b>${fmt(meta.joint_tree_contribution)}</b>`);
	}
	if (meta.acdc_edges !== undefined) {
		bits.push(`ACDC kept <b>${escapeHtml(meta.acdc_edges)}</b> of ${escapeHtml(meta.acdc_initial_edges)} hook-level edges`);
		bits.push(`final metric <b>${meta.final_metric == null ? "Unavailable" : meta.final_metric.toFixed(4)}</b>`);
	}
	if (meta.method === "acdc") bits.push("Path probabilities unavailable: ACDC's collapsed graph does not retain isolated path interventions.");
	$("#summary").innerHTML = bits.join("<br>");
	const slider = $("#threshold-slider");
	slider.max = state.maxAbs.toFixed(3);
	slider.step = (state.maxAbs / 200 || 0.001).toFixed(5);
	slider.value = 0;
	$("#threshold-val").textContent = "0";
	state.threshold = 0;
	$("#result-box").hidden = false;
	$("#download").hidden = false;
}

/* -------------------------------------------------------------- JSON import */

function parseGraphJSON(text) {
	let saved;
	try { saved = JSON.parse(text); }
	catch { throw new Error("Invalid JSON. Select a file exported with Download graph JSON."); }
	const object = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
	const strings = (value) => Array.isArray(value) && value.every((item) => typeof item === "string");
	const optionalNumber = (value) => value == null || Number.isFinite(value);
	const index = (value, limit) => Number.isInteger(value) && value >= 0 && value < limit;
	if (!object(saved) || !object(saved.graph) || !object(saved.meta)
		|| !Array.isArray(saved.graph.nodes) || !Array.isArray(saved.graph.edges)) {
		throw new Error("Missing graph.nodes, graph.edges or meta.");
	}
	const { graph, meta, params } = saved;
	if (!["tree", "path", "acdc"].includes(meta.method)
		|| !strings(meta.tokens) || !meta.tokens.length
		|| (meta.cf_tokens != null && !strings(meta.cf_tokens))
		|| !Number.isInteger(meta.n_layers) || meta.n_layers < 1
		|| !Number.isInteger(meta.n_heads) || meta.n_heads < 1 || typeof meta.positional !== "boolean"
		|| ["strategy", "mode", "metric", "layout"].some((key) => meta[key] != null && typeof meta[key] !== "string")
		|| ["runtime", "joint_tree_contribution", "final_metric", "acdc_edges", "acdc_initial_edges"]
			.some((key) => !optionalNumber(meta[key]))) {
		throw new Error("Invalid metadata: expected method, tokens, positive n_layers/n_heads and positional.");
	}
	const ids = new Set();
	for (const node of graph.nodes) {
		if (!object(node) || typeof node.id !== "string" || !node.id || ids.has(node.id)
			|| !["embed", "final", "attn", "mlp"].includes(node.kind)
			|| (["attn", "mlp"].includes(node.kind) && !index(node.layer, meta.n_layers))
			|| (node.kind === "attn" && node.head != null && !index(node.head, meta.n_heads))
			|| (node.position != null && !index(node.position, meta.tokens.length))
			|| !optionalNumber(node.contribution)
			|| (node.variants != null && !strings(node.variants))
			|| (node.kv_positions != null && (!Array.isArray(node.kv_positions)
				|| !node.kv_positions.every((p) => Number.isInteger(p) && p >= 0)))
			|| ["component_logit_lens", "component_logit_lens_counterfactual"].some((field) =>
				node[field]?.top_tokens != null
				&& (!Array.isArray(node[field].top_tokens) || !node[field].top_tokens.every(object)))) {
			throw new Error("Invalid graph node: check IDs, component coordinates and contributions.");
		}
		ids.add(node.id);
	}
	for (const edge of graph.edges) {
		if (!object(edge) || !ids.has(edge.source) || !ids.has(edge.target)
			|| !Number.isInteger(edge.count) || edge.count < 1 || !optionalNumber(edge.contribution)) {
			throw new Error("Invalid graph edge: expected existing source/target nodes and a positive count.");
		}
	}
	const provenance = graph.path_provenance;
	if (provenance != null) {
		if (!object(provenance) || provenance.version !== 1 || provenance.source !== meta.method
			|| !Array.isArray(provenance.paths)
			|| (provenance.occurrences != null && (!Array.isArray(provenance.occurrences)
				|| !provenance.occurrences.every((n) => object(n) && typeof n.id === "string" && ids.has(n.node_id))))) {
			throw new Error("Invalid or unsupported path provenance.");
		}
		const pathIds = new Set(), edges = new Set(graph.edges.map((e) => `${e.source}->${e.target}`));
		for (const path of provenance.paths) {
			if (!object(path) || typeof path.id !== "string" || !path.id || pathIds.has(path.id)
				|| typeof path.complete !== "boolean" || !strings(path.node_ids) || !path.node_ids.length
				|| path.node_ids.some((id) => !ids.has(id)) || !optionalNumber(path.score)
				|| (path.occurrence_ids != null && !strings(path.occurrence_ids))
				|| path.node_ids.some((id, i, sequence) => i && id !== sequence[i - 1]
					&& !edges.has(`${sequence[i - 1]}->${id}`))) {
				throw new Error("Invalid path information: check path IDs, nodes, edges and scores.");
			}
			pathIds.add(path.id);
		}
	}
	if (params != null && (!object(params)
		|| ["prompts", "targets", "cf_prompts", "cf_targets"].some((key) => params[key] != null && !strings(params[key]))
		|| ["model", "metric", "acdc_metric"].some((key) => params[key] != null && typeof params[key] !== "string")
		|| ["min_contribution", "max_width", "acdc_threshold"].some((key) => !optionalNumber(params[key]))
		|| ["positional", "include_negative", "acdc_abs_threshold"]
			.some((key) => params[key] != null && typeof params[key] !== "boolean")
		|| (params.method != null && params.method !== meta.method)
		|| (params.strategy != null && !["threshold", "topk"].includes(params.strategy))
		|| (params.mode != null && !["noising", "denoising"].includes(params.mode)))) {
		throw new Error("Invalid experiment parameters.");
	}
	return { graph, meta: { ...meta, n_nodes: graph.nodes.length, n_edges: graph.edges.length }, params };
}

async function importGraphFile(file) {
	if (!file) return;
	const error = $("#graph-import-error");
	try {
		if (state.running) throw new Error("Wait for discovery to finish or cancel it before loading a graph.");
		const saved = parseGraphJSON(await file.text());
		if (state.running) throw new Error("Discovery started while reading the file. Try loading it again when finished.");
		state.previewVersion += 1;
		state.drafts[state.method] = state.savedResults[state.method] ? null : captureFormState();
		const method = saved.meta.method;
		state.savedResults[method] = saved;
		state.view = { x: 16, y: 8, k: 1 };
		restoreSavedResult(method);
		setProgress(1, "", method);
		setStatus(`Loaded ${file.name}.`
			+ (!state.pathExplorer.index.available && method !== "acdc"
				? " Original path information was not recorded; Path Explorer is unavailable." : "")
			+ (!saved.params ? " Experiment parameters were not recorded; form defaults are shown." : ""), method);
		error.hidden = true;
		error.textContent = "";
	} catch (e) {
		error.textContent = `Unable to load graph JSON: ${e.message}`;
		error.hidden = false;
	}
}

/* -------------------------------------------------------------- wire up UI */

function updateModeHint() {
	const el = $("#mode-hint");
	if (!el) return;
	if (state.mode === "denoising") {
		const metric = $("#metric").value;
		const ok = !state.config || state.config.denoising_metrics.includes(metric);
		el.textContent = "patch clean activations into the counterfactual run; "
			+ "measures restored performance"
			+ (ok ? "" : ` — needs metric: ${state.config.denoising_metrics.join(", ")}`);
		el.classList.toggle("warn", !ok);
	} else {
		el.textContent = "patch counterfactual activations into the clean run; measures degraded performance";
		el.classList.remove("warn");
	}
}

function setSegValue(id, value) {
	$(id).querySelectorAll("button").forEach((button) => {
		button.classList.toggle("on", button.dataset.value === value);
	});
}

function updateStrategyFields() {
	$("#min-contribution-field").hidden = state.strategy !== "threshold";
	$("#max-width-field").hidden = state.strategy !== "topk";
}

function selectMethod(method) {
	if (method === state.method) return;
	state.previewVersion += 1;
	const previousMethod = state.method;
	state.drafts[previousMethod] = state.savedResults[previousMethod]
		? null
		: captureFormState();
	const liveJob = state.activeJob && !state.activeJob.completed
		&& state.activeJob.method === method
		? state.activeJob
		: null;
	if (state.activeJob) state.activeJob.displayActive = false;
	state.method = method;
	if (liveJob) {
		clearDisplay("Search in progress…");
		liveJob.displayActive = true;
		attachLiveGraph(liveJob, true);
	} else if (state.savedResults[method]) {
		restoreSavedResult(method);
	} else {
		clearDisplay("No completed circuit for this algorithm. Run discovery to create one.");
		if (state.drafts[method]) {
			restoreDraft(state.drafts[method], method);
			if (lines($("#prompts").value)[0]) tokenizePreview();
		} else {
			resetFormToDefaults(method);
		}
	}
	refreshMethodStatus();
}

/* Show only the knobs the selected algorithm actually reads. ACDC ignores the
 * IPE strategy / patching direction / positional switches entirely: it has one
 * threshold, one metric and one (position-agnostic) pruning pass. */
function applyMethod() {
	const acdc = state.method === "acdc";
	document.querySelectorAll(".ipe-only").forEach((e) => { e.hidden = acdc; });
	document.querySelectorAll(".acdc-only").forEach((e) => { e.hidden = !acdc; });
	const hint = $("#method-hint");
	if (acdc) {
		hint.textContent = "greedy edge pruning over the whole computational graph "
			+ "(benchmark/Automatic-Circuit-Discovery) — position-agnostic, and slow: "
			+ "it evaluates one forward pass per candidate edge";
		$("#acdc-hint").textContent = $("#cf-prompts").value.trim()
			? "counterfactual ablation from the prompts above"
			: "no counterfactual prompts → zero ablation";
	} else {
		hint.textContent = state.method === "tree"
			? "grow one suffix-sharing tree of message paths back from the logits"
			: "score complete root→embedding paths independently";
	}
}

function setupSeg(id, onChange) {
	const seg = $(id);
	seg.querySelectorAll("button").forEach((b) => {
		b.addEventListener("click", () => {
			seg.querySelectorAll("button").forEach((x) => x.classList.remove("on"));
			b.classList.add("on");
			onChange(b.dataset.value);
		});
	});
}

function init() {
	loadConfig().catch((e) => setStatus(`Config failed: ${e.message}`));
	setupPanZoom();
	setupPathInspector();
	$("#path-clear").addEventListener("click", () => {
		state.pathExplorer?.clear();
		clearHover();
		updatePathControls();
		scheduleRender();
	});

	setupSeg("#method-seg", selectMethod);
	setupSeg("#strategy-seg", (v) => {
		state.strategy = v;
		updateStrategyFields();
	});
	setupSeg("#mode-seg", (v) => { state.mode = v; updateModeHint(); });
	setupSeg("#component-decoding-source", (source) => {
		state.componentDecodingSource = source;
		updateComponentDecoding();
	});
	$("#metric").addEventListener("change", updateModeHint);
	updateModeHint();

	$("#prompts").addEventListener("input", tokenizePreview);
	$("#cf-prompts").addEventListener("input", applyMethod);
	$("#model").addEventListener("change", tokenizePreview);
	$("#positional").addEventListener("change", () => {
		if (!state.result && !state.displayingLiveRun && state.meta) {
			state.meta.positional = $("#positional").checked;
			scheduleRender();
		}
	});

	$("#run").addEventListener("click", runSearch);
	$("#cancel").addEventListener("click", async () => {
		if (state.jobId) {
			setStatus("Cancelling…", state.activeJob?.method || state.method);
			await api(`/api/search/${state.jobId}/cancel`, {});
		}
	});

	$("#threshold-slider").addEventListener("input", (e) => {
		state.threshold = parseFloat(e.target.value);
		$("#threshold-val").textContent = state.threshold.toFixed(3);
		scheduleRender();
	});

	$("#download").addEventListener("click", () => {
		if (!state.result) return;
		const blob = new Blob([JSON.stringify(state.result, null, 2)], { type: "application/json" });
		const a = document.createElement("a");
		a.href = URL.createObjectURL(blob);
		a.download = "ipe_circuit.json";
		a.click();
		URL.revokeObjectURL(a.href);
	});
	$("#load-graph").addEventListener("click", () => $("#graph-file").click());
	$("#graph-file").addEventListener("change", async (event) => {
		await importGraphFile(event.target.files[0]);
		event.target.value = ""; // Allow selecting the same file again after an error.
	});

	window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", scheduleRender);
}

init();
