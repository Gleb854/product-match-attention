"use strict";

const byId = (id) => document.getElementById(id);
const make = (tag, content, className) => {
  const element = document.createElement(tag);
  if (content !== undefined) element.textContent = content;
  if (className) element.className = className;
  return element;
};
const pct = (weight) => (100 * weight).toFixed(2) + "%";
const signed = (number, digits = 2) => (number > 0 ? "+" : "") + number.toFixed(digits);
const pp = (weight) => signed(100 * weight) + " pp";
const inputNames = ["query", "title", "alternative", "before", "after", "fields"];
let presets;
let importedCases = [];
let importing = false;
let comparing = false;
let current;
let activeView;
let activeEvidence;
let rankFocus = null;
let version = 0;
const labels = {query: "Query", title: "Candidate A", alternative: "Candidate B", candidates: "All candidates", instruction: "Custom instruction"};
const listEntries = () => byId("candidate-list").value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
const availableCases = () => [...presets.examples, ...importedCases];

function updateFormat() {
  const format = byId("format").value;
  const listMode = format !== "pair";
  byId("pair-input").hidden = listMode;
  byId("list-input").hidden = !listMode;
  byId("query-label").textContent = format === "matching" ? "Reference product" : "Search query";
  byId("query").placeholder = format === "matching" ? "Laptop | RAM=32GB | Display=2560x1600" : "";
  byId("fields-control").hidden = format !== "matching";
  byId("fields-hint").hidden = format !== "matching";
  byId("title").required = !listMode;
  byId("candidate-list").required = listMode;
  const count = listEntries().length;
  byId("candidate-count").textContent = count + " candidates · one per line · limit 100";
  byId("shuffle").disabled = count < 3 || count > 100;
}

async function request(path, body) {
  const reply = await fetch(path, body === undefined ? undefined : {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  });
  return readResponse(reply);
}

async function readResponse(reply) {
  const value = await reply.json();
  if (!reply.ok) throw new Error(value.error || "Request failed.");
  return value;
}

function status(text, error = false) {
  byId("status").classList.toggle("error", error);
  byId("status").textContent = text;
}

function updateActions() {
  byId("submit").disabled = !presets || importing || comparing;
  byId("import-cases").disabled = !presets || importing;
}

function showCaseOptions() {
  const builtIn = make("optgroup");
  builtIn.label = "Built-in examples";
  fillOptions(builtIn, presets.examples.map((example, index) => [index, example.name]));
  byId("example").replaceChildren(builtIn);
  if (importedCases.length) {
    const imported = make("optgroup");
    imported.label = "Imported cases";
    fillOptions(imported, importedCases.map((item, index) => [presets.examples.length + index, item.name]));
    byId("example").append(imported);
  }
}

function importStatus(message, error = false) {
  const note = byId("import-status");
  note.hidden = false;
  note.classList.toggle("error", error);
  note.textContent = message;
}

async function importCaseFile(file) {
  if (!file || importing || !presets) return;
  const filename = file.name.toLowerCase();
  const contentType = filename.endsWith(".csv") ? "text/csv" : filename.endsWith(".jsonl") ? "application/x-ndjson" : null;
  if (!contentType || file.size === 0 || file.size > 1048576) {
    importStatus("Choose a non-empty CSV or JSONL file up to 1 MiB.", true);
    return;
  }
  importing = true;
  updateActions();
  importStatus("Reading " + file.name + "…");
  try {
    const result = await readResponse(await fetch("/api/import-cases", {
      method: "POST",
      headers: {"Content-Type": contentType},
      body: file,
    }));
    importedCases = result.cases;
    showCaseOptions();
    const first = presets.examples.length;
    byId("example").value = first;
    loadExample(first);
    const count = importedCases.length;
    importStatus("Imported " + count + (count === 1 ? " case" : " cases") + " from " + file.name +
      ". Choose a case, then run the comparison.");
  } catch (error) {
    importStatus(error.message, true);
  } finally {
    importing = false;
    updateActions();
  }
}

function loadExample(index) {
  const example = availableCases()[index];
  ++version;
  current = null;
  activeView = null;
  activeEvidence = null;
  rankFocus = null;
  byId("results").hidden = true;
  for (const name of inputNames) byId(name).value = example[name] || "";
  byId("format").value = example.mode === "product_matching" ? "matching" : (example.mode === "ranking" ? "ranking" : "pair");
  byId("candidate-list").value = (example.candidates || []).join("\n");
  const rows = example.mode === "compound" ? 3 : 2;
  for (const name of ["query", "title", "alternative", "before", "after"]) byId(name).rows = rows;
  byId("title-label").textContent = example.alternative ? "Candidate A" : "Catalog title";
  byId("swap").disabled = !example.alternative;
  updateFormat();
  status(example.label ? "WANDS judgment: " + example.label : "Example ready.");
}

function rankingLabel(result) {
  return result.rank_by === "attention"
    ? "Reference attention · " + result.score_fields.join(", ")
    : "Answer logits · probability on valid IDs " + ["before", "after"].map((side) => pct(result[side].answer_mass)).join(" → ");
}

function selectedLabel() {
  byId("section").querySelector('[value="selected"]').textContent =
    current.reference && current.view_source !== "fields" ? "Reference and selected candidate" : "Selected candidate";
}

function setRanking(method) {
  current.rank_by = method;
  current.ranking = current.rankings[method];
  current.ranking_summary = current.ranking_summaries?.[method];
  current.view_source = method === "attention" ? "fields" : "verdict";
}

function showScores(result) {
  if (result.ranking) {
    const cards = ["before", "after"].map((side, index) => {
      const top = result.ranking.find((item) => item[side + "_rank"] === 1);
      const summary = result.ranking_summary?.[side];
      const card = make("article", undefined, "card score " + (index ? "exact" : "other"));
      const specs = top.title.split("|").slice(1).map((field) => field.trim()).join(" · ");
      let detail = specs;
      if (summary && result.reference) {
        detail = "Exact in top 10 · RAM " + summary.exact_ram + " · display " + summary.exact_display +
          " · both " + summary.exact_both;
      } else if (summary) {
        detail = "Top 10 average · " + summary.mean_top10_ram_gb.toFixed(1) + " GB RAM · " +
          summary.mean_top10_screen_mp.toFixed(2) + " MP display";
      }
      card.append(make("h2", (index ? "After" : "Before") + (result.reference ? " · best match" : " · top recommendation")),
        make("strong", top.title.split("|")[0].trim()), make("small", specs || detail));
      if (detail !== specs && specs) card.append(make("small", detail));
      card.append(make("small", "Ranked by " + rankingLabel(result).replace(/^\w/, (c) => c.toLowerCase()), "rank-source"));
      return card;
    });
    byId("scores").replaceChildren(...cards);
    return;
  }
  const cards = [["Before", result.before], ["After", result.after]].map(([label, side]) => {
    const score = side.scores;
    const exact = score.label_choice === "A";
    const choice = result.choice_task ? score.generated_choice : score.label_choice;
    const card = make("article", undefined, "card score " + (choice === "A" ? "exact" : "other"));
    const number = make("div", undefined, "number");
    number.append(make("b", signed(score.label_margin, 3)), make("small", "A − B log-probability margin"));
    const labelText = result.choice_task
      ? (choice ? "Candidate " + choice : "No label parsed")
      : (exact ? "A · Exact match" : "B · Other match");
    const detail = result.choice_task ? "More probable label " + score.label_choice : "A share " + pct(score.label_share_a);
    card.append(
      make("h2", label),
      make("strong", labelText),
      make("small", detail),
      make("small", pct(score.label_mass) + " of the next-token probability on A or B"),
      number,
    );
    if (score.gate_eligible !== undefined) {
      const gate = score.gated_choice ? "Candidate " + score.gated_choice : "No qualifying listing";
      card.append(make("small", "With mandatory filter · " + gate, "gate-readout"));
    }
    return card;
  });
  byId("scores").replaceChildren(...cards);
}

function drawRanking() {
  const values = current.ranking;
  byId("ranking-panel").hidden = !values;
  if (!values) {
    byId("rank-rows").replaceChildren();
    return;
  }
  const sortBy = byId("rank-sort").value;
  const orderValue = (item) => {
    if (sortBy === "before") return item.before_rank;
    if (sortBy === "gain") return -item.change;
    if (sortBy === "loss") return item.change;
    return item.after_rank;
  };
  const sorted = [...values].sort((a, b) => orderValue(a) - orderValue(b) || a.after_rank - b.after_rank);
  byId("ranking-caption").textContent = values.length + " candidates in one prompt. Ranked by " +
    (current.rank_by === "attention" ? "attention from the reference's " + current.score_fields.join(", ") + " values"
      : "the logits of the candidate IDs") + ". Select a row to inspect attention.";
  const rows = sorted.map((item) => {
    const row = make("tr");
    const title = make("td");
    const [name, ...attributes] = item.title.split("|");
    const button = make("button", item.code + " · " + name.trim(), "rank-candidate");
    button.type = "button";
    button.dataset.rankIndex = item.index;
    if (attributes.length) button.append(make("small", attributes.map((part) => part.trim()).join(" · ")));
    button.addEventListener("click", () => selectRanked(item, true));
    title.append(button);
    const change = item.change === 0 ? "—" : (item.change > 0 ? "+" : "−") + Math.abs(item.change);
    row.append(title, make("td", item.before_rank), make("td", item.after_rank),
      make("td", change, item.change > 0 ? "rank-up" : item.change < 0 ? "rank-down" : ""));
    return row;
  });
  byId("rank-rows").replaceChildren(...rows);
  markRankFocus();
}

function markRankFocus() {
  for (const button of byId("rank-rows").querySelectorAll("button")) {
    const selected = Number(button.dataset.rankIndex) === rankFocus?.index;
    button.setAttribute("aria-pressed", String(selected));
    button.closest("tr").classList.toggle("selected", selected);
  }
}

function selectRanked(item, jumpToAttention = false) {
  rankFocus = item;
  byId("rank-focus").value = item.index;
  if (!byId("section").value.startsWith("evidence")) byId("section").value = "selected";
  markRankFocus();
  drawStrips(activeView);
  if (jumpToAttention) byId("attention-title").scrollIntoView({block: "start"});
}

function fillOptions(element, options) {
  element.replaceChildren(...options.map(([value, name]) => new Option(name, value)));
}

function scaleColor(value, max, delta) {
  const amount = Math.min(1, Math.abs(value) / (max || 1));
  const low = delta ? [248, 248, 243] : [239, 249, 247];
  const high = delta ? (value < 0 ? [167, 84, 33] : [40, 99, 170]) : [0, 107, 99];
  const rgb = low.map((component, index) => Math.round(component + amount * (high[index] - component)));
  return ["rgb(" + rgb.join(",") + ")", amount >= .70 ? "#fff" : "#132d35"];
}

function legend(container, max, delta) {
  const gradient = make("span", undefined, "gradient " + (delta ? "delta" : "raw"));
  gradient.setAttribute("aria-hidden", "true");
  container.replaceChildren(make("span", delta ? pp(-max) : "0%"), gradient,
    make("span", delta ? pp(max) : pct(max)));
}

function drawStrips(view) {
  const filter = byId("section").value;
  const isEvidence = filter.startsWith("evidence");
  const candidateSection = rankFocus ? "candidate-" + rankFocus.index : null;
  const showReference = current.reference && current.view_source !== "fields";
  const selectedCandidate = ({section}) => section === candidateSection || (showReference && section === "query");
  const matches = ({section}) => filter === "all" || filter === section ||
    (filter === "selected" && selectedCandidate({section})) ||
    (filter === "product" && (["query", "title", "alternative"].includes(section) || section.startsWith("candidate-")));
  const origin = current.view_source === "fields"
    ? "Attention from the reference's " + current.score_fields.join(", ") + " values"
    : "Verdict attention";
  byId("attention-scope").textContent = rankFocus && (filter === "selected" || isEvidence)
    ? origin + " on " + (showReference ? "the reference and " : "")
      + rankFocus.code + " · " + rankFocus.title.split("|")[0].trim()
    : (current.ranking ? origin + " across the prompt."
      : "Weights from the selected source position to the prompt.");
  const lists = Object.fromEntries(["before", "after", "delta"].map((key) => [key, view[key].filter(matches)]));
  if (isEvidence && activeEvidence) {
    const feature = filter === "evidence" ? null : Number(filter.split("-")[1]);
    const indices = Object.fromEntries(["before", "after"].map((side) => {
      const values = feature === null ? activeEvidence[side] : [activeEvidence[side][feature]];
      return [side, new Set(values.flatMap((item) => item.indices))];
    }));
    const marked = (side, cell) => cell.indices.some((index) => indices[side].has(index));
    for (const side of ["before", "after"]) lists[side] = view[side].filter((cell) => marked(side, cell));
    lists.delta = view.delta.filter((cell) => marked("before", view.before[cell.before_index]));
    if (rankFocus) {
      for (const side of ["before", "after", "delta"]) lists[side] = lists[side].filter(selectedCandidate);
    }
  }
  const maxRaw = Math.max(0, ...lists.before.concat(lists.after).map((cell) => cell.weight));
  const maxDelta = Math.max(0, ...lists.delta.map((cell) => Math.abs(cell.weight)));
  const strips = [
    ["before", "Before"], ["after", "After"], ["delta", "Difference · after − before"],
  ].map(([key, title]) => {
    const isDelta = key === "delta";
    const max = isDelta ? maxDelta : maxRaw;
    const strip = make("section", undefined, "strip");
    const head = make("div", undefined, "strip-head");
    const scale = make("div", undefined, "legend");
    legend(scale, max, isDelta);
    head.append(make("h3", title), scale);
    const tokens = make("div", undefined, "tokens");
    let previousSection;
    for (const cell of lists[key]) {
      if (cell.section !== previousSection && ((isEvidence && !rankFocus) ||
          (current.reference && (filter === "selected" || isEvidence)))) {
        const label = current.reference
          ? (cell.section === "query" ? "Reference" : "Candidate " + rankFocus.code)
          : labels[cell.section];
        tokens.append(make("span", label, "evidence-label"));
      }
      previousSection = cell.section;
      const displayed = cell.text.trim() ? cell.text.replace(/\n/g, "↵") : (cell.text.includes("\n") ? "↵" : "␣");
      const chip = make("span", displayed, "token");
      const [color, ink] = scaleColor(cell.weight, max, isDelta);
      chip.style.backgroundColor = color;
      chip.style.color = ink;
      const reading = isDelta
        ? pp(cell.weight) + " · " + pct(view.before[cell.before_index].weight) + " → " + pct(view.after[cell.after_index].weight)
        : pct(cell.weight);
      chip.title = (labels[cell.section] || cell.section) + " · " + JSON.stringify(cell.text) + " · " + reading;
      tokens.append(chip);
    }
    if (!tokens.childElementCount) tokens.append(make("p", isDelta ? "No shared words or tokens in this section." : "This section is empty.", "hint"));
    strip.append(head, tokens);
    return strip;
  });
  byId("strips").replaceChildren(...strips);
}

function drawMatrix(overview) {
  const heads = current.head_count;
  const max = Math.max(0, ...overview.flatMap((row) => row.delta.map(Math.abs)));
  legend(byId("matrix-scale"), max, true);
  const matrix = make("div", undefined, "matrix");
  matrix.style.gridTemplateColumns = "48px repeat(" + heads + ", 26px)";
  matrix.append(make("span", "Layer", "axis"));
  for (let head = 0; head < heads; head++) matrix.append(make("span", String(head), "axis"));
  for (const row of overview) {
    matrix.append(make("span", String(row.layer), "axis"));
    row.delta.forEach((value, head) => {
      const cell = make("button");
      cell.type = "button";
      cell.title = "Layer " + row.layer + " · Head " + head + " · " + pp(value);
      cell.setAttribute("aria-label", cell.title);
      cell.setAttribute("aria-pressed", String(byId("layer").value === String(row.layer) && byId("head").value === String(head)));
      cell.style.backgroundColor = scaleColor(value, max, true)[0];
      cell.addEventListener("click", async () => {
        byId("layer").value = row.layer;
        byId("head").value = head;
        await updateView();
        byId("attention-title").scrollIntoView({block: "nearest"});
      });
      matrix.append(cell);
    });
  }
  byId("matrix").replaceChildren(matrix);
}

function paint(result) {
  activeView = result.view;
  activeEvidence = result.evidence;
  const list = make("dl");
  for (const [key, label] of Object.entries(labels)) {
    if (key === "alternative" && !current.choice_task) continue;
    if (key === "title" && current.ranking) continue;
    if (key === "candidates" && !current.ranking) continue;
    const sectionLabel = key === "query" && current.reference ? "Reference product"
      : (key === "title" && !current.choice_task ? "Catalog title" : label);
    list.append(make("dt", sectionLabel),
      make("dd", pct(result.mass.before[key]) + " → " + pct(result.mass.after[key])));
  }
  byId("mass").replaceChildren(list);
  byId("feature-summary").hidden = !activeEvidence;
  byId("feature-scope").textContent = current.reference
    ? (current.view_source === "fields" ? "Share within the marked values on the candidate cards."
      : "Share within the marked values on the reference and candidate cards.")
    : (current.ranking ? "Share within the marked values across the catalog." : "Share within the marked candidate values.");
  if (activeEvidence) {
    const shares = make("dl");
    const shareText = (side, index) => {
      const share = activeEvidence[side][index].share;
      return share === null ? "—" : pct(share);
    };
    activeEvidence.attributes.forEach((attribute, index) => {
      shares.append(make("dt", attribute), make("dd", shareText("before", index) + " → " + shareText("after", index)));
    });
    byId("feature-mass").replaceChildren(shares);
  }
  byId("overview-title").textContent = activeEvidence
    ? "Attention share for " + activeEvidence.attributes[0] + " by layer and head"
    : "Catalog-title attention by layer and head";
  byId("attention-title").textContent = "Attention by " + byId("granularity").value;
  drawStrips(activeView);
  drawMatrix(result.overview);
}

function drawChecks(checks) {
  byId("checks-panel").hidden = !checks;
  byId("checks-panel").open = false;
  const rows = (checks || []).map((check) => {
    const row = make("tr");
    const field = make("th", check.attribute);
    field.scope = "row";
    const qualifier = (flags) => flags.every(Boolean) ? "both prompts" : (flags[0] ? "before" : "after");
    if (check.required.some(Boolean)) field.append(make("small", "Mandatory · " + qualifier(check.required)));
    if (check.decisive.some(Boolean)) field.append(make("small", "Deciding field · " + qualifier(check.decisive)));
    row.append(field, make("td", check.goal));
    for (const candidate of check.candidates) {
      row.append(make("td", candidate.value + (candidate.pass ? " · pass" : " · fail"),
        candidate.pass ? "passes" : "fails"));
    }
    return row;
  });
  byId("check-rows").replaceChildren(...rows);
}

async function updateView() {
  if (!current) return;
  const run = ++version;
  const source = byId("source").value;
  const head = byId("head").value;
  try {
    const result = await request("/api/view", {
      comparison: current.comparison,
      layer: byId("layer").value === "mean" ? null : Number(byId("layer").value),
      head: head === "mean" ? null : Number(head),
      anchor: source === "verdict" || current.ranking ? null : current.sources[Number(source)].pair,
      source: current.view_source || "verdict",
      granularity: byId("granularity").value,
    });
    if (run === version) paint(result);
  } catch (error) {
    if (run === version) status(error.message, true);
  }
}

async function compare(event) {
  event?.preventDefault();
  const submit = byId("submit");
  if (submit.disabled || !presets) return;
  const run = ++version;
  comparing = true;
  updateActions();
  byId("results").hidden = true;
  current = null;
  status("Running both prompts on the local model…");
  const inputs = Object.fromEntries(inputNames.map((name) => [name, byId(name).value]));
  const example = availableCases()[Number(byId("example").value)];
  const format = byId("format").value;
  const rankingMode = format !== "pair";
  try {
    const result = await request("/api/compare", rankingMode
      ? {query: inputs.query, before: inputs.before, after: inputs.after, candidates: listEntries(),
         reference: format === "matching", fields: format === "matching" ? inputs.fields : ""}
      : {...inputs, mode: example?.mode});
    if (run !== version) return;
    current = result;
    if (current.rankings) setRanking(current.rank_by);
    const {before, after, layers, sources, head_count: heads} = current;
    rankFocus = current.ranking?.[0] ?? null;
    byId("rank-focus-control").hidden = !rankingMode;
    byId("rank-by-control").hidden = !current.rankings?.attention;
    if (current.rankings) byId("rank-by").value = current.rank_by;
    if (rankingMode) {
      fillOptions(byId("rank-focus"), current.ranking.map((item) =>
        [item.index, item.code + " · " + item.title.split("|")[0].trim()]));
      byId("rank-focus").value = rankFocus.index;
    }
    fillOptions(byId("layer"), [["mean", "Mean of layers"], ...layers.map((layer) => [layer, "Layer " + layer])]);
    byId("layer").value = current.layer ?? "mean";
    fillOptions(byId("head"), [["mean", "Mean"], ...Array.from({length: heads}, (_, head) => [head, "Head " + head])]);
    fillOptions(byId("source"), [["verdict", "Final verdict token"], ...sources.map((item, index) => [index, item.label])]);
    byId("source-control").hidden = rankingMode;
    byId("source-control").parentElement.classList.toggle("ranking-filters", rankingMode);
    byId("granularity").value = "word";
    for (const option of byId("section").querySelectorAll('[value^="evidence-"]')) option.remove();
    if (current.evidence && (current.checks || rankingMode)) {
      for (const [index, name] of current.evidence.attributes.entries()) {
        byId("section").add(new Option("Attribute · " + name, "evidence-" + index));
      }
    }
    byId("section").querySelector('[value="evidence"]').hidden = !current.evidence;
    byId("section").querySelector('[value="selected"]').hidden = !rankingMode;
    selectedLabel();
    byId("section").querySelector('[value="query"]').textContent = current.reference ? "Reference product" : "Search query";
    byId("section").querySelector('[value="title"]').hidden = rankingMode;
    byId("section").querySelector('[value="alternative"]').hidden = !current.choice_task;
    byId("section").value = rankingMode ? "selected" : (current.evidence ? "evidence" : "product");
    byId("title-label").textContent = current.choice_task ? "Candidate A" : "Catalog title";
    showScores(current);
    byId("rank-sort").value = "after";
    drawRanking();
    drawChecks(current.checks);
    paint(current);
    byId("results").hidden = false;
    const matchesExample = example && inputNames.every((name) => inputs[name] === (example[name] || ""));
    let judgment = "";
    if (!rankingMode && matchesExample && example.label) judgment = "WANDS judgment " + example.label + " · ";
    if (current.fixture_target) judgment = "Fixture target " + current.fixture_target.join(" → ") + " · ";
    status(judgment + "Attention captured in " + Math.round(before.ms + after.ms) + " ms");
  } catch (error) {
    if (run === version) status(error.message, true);
  } finally {
    comparing = false;
    updateActions();
  }
}

byId("compare-form").addEventListener("submit", compare);
byId("example").addEventListener("change", (event) => loadExample(Number(event.target.value)));
byId("import-cases").addEventListener("click", () => byId("case-file").click());
byId("case-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  importCaseFile(file);
});
byId("format").addEventListener("change", () => {
  updateFormat();
  status("Format changed. Run the comparison to update the results.");
});
byId("candidate-list").addEventListener("input", () => {
  updateFormat();
  status("Candidate list edited. Run the comparison to update the results.");
});
byId("rank-sort").addEventListener("change", () => { if (current?.ranking) drawRanking(); });
byId("rank-by").addEventListener("change", async (event) => {
  if (!current?.rankings?.[event.target.value]) return;
  setRanking(event.target.value);
  rankFocus = current.ranking.find((item) => item.index === rankFocus?.index) ?? current.ranking[0];
  fillOptions(byId("rank-focus"), current.ranking.map((item) =>
    [item.index, item.code + " · " + item.title.split("|")[0].trim()]));
  byId("rank-focus").value = rankFocus.index;
  selectedLabel();
  showScores(current);
  drawRanking();
  await updateView();
});
byId("rank-focus").addEventListener("change", (event) => {
  if (!current?.ranking) return;
  const item = current.ranking.find((entry) => entry.index === Number(event.target.value));
  if (item) selectRanked(item);
});
byId("shuffle").addEventListener("click", () => {
  if (byId("submit").disabled) return;
  const entries = listEntries();
  for (let index = entries.length - 1; index > 0; index--) {
    const other = Math.floor(Math.random() * (index + 1));
    [entries[index], entries[other]] = [entries[other], entries[index]];
  }
  byId("candidate-list").value = entries.join("\n");
  compare();
});
byId("swap").addEventListener("click", () => {
  if (byId("submit").disabled) return;
  const first = byId("title").value;
  byId("title").value = byId("alternative").value;
  byId("alternative").value = first;
  compare();
});
byId("section").addEventListener("change", () => { if (activeView) drawStrips(activeView); });
for (const name of ["layer", "head", "source", "granularity"]) byId(name).addEventListener("change", updateView);
for (const name of inputNames) byId(name).addEventListener("input", () => status("Inputs edited. Run the comparison to update the results."));
byId("alternative").addEventListener("input", (event) => {
  byId("swap").disabled = !event.target.value.trim();
});

async function start() {
  try {
    presets = await request("/api/presets");
    showCaseOptions();
    updateActions();
    loadExample(0);
    await compare();
  } catch (error) {
    status(error.message, true);
  }
}

start();
