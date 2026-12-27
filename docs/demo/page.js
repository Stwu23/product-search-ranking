import { Index, Speller, Tokenizer, ndcg, rank } from "./search.js";

const RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const LABELS = { E: "Exact", S: "Substitute", C: "Complement", I: "Irrelevant" };
const SHOWN = 10;
const $ = (id) => document.getElementById(id);
const file = (name) => new URL(name, import.meta.url);

let data, index, speller, tokenizer, session, known;
let latest = 0; // a newer search cancels the ones still running

async function get(name) {
  const response = await fetch(file(name));
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return response;
}

async function loadModel(progress) {
  if (!globalThis.ort) throw new Error("the model runtime did not load");
  const [response, vocab] = await Promise.all([get("model.int8.onnx"), get("vocab.txt").then((r) => r.text())]);
  const total = 15.7e6, chunks = [];
  let done = 0;
  for (const reader = response.body.getReader(); ; ) {
    const { value, done: finished } = await reader.read();
    if (finished) break;
    chunks.push(value);
    done += value.length;
    progress(Math.min(99, Math.round((100 * done) / total)));
  }
  ort.env.wasm.wasmPaths = RUNTIME;
  ort.env.wasm.numThreads = 1; // threads need headers that GitHub Pages does not send
  tokenizer = new Tokenizer(vocab);
  session = await ort.InferenceSession.create(new Uint8Array(await new Blob(chunks).arrayBuffer()));
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function show(side, rows, labelOf, before) {
  $(side).replaceChildren(...rows.slice(0, SHOWN).map((row, place) => {
    const item = document.createElement("li"), aside = element("div", "side", "");
    const label = labelOf?.get(row);
    if (label) aside.append(element("span", `label ${label}`, LABELS[label]));
    if (before) {
      const moved = before.indexOf(row) - place;
      aside.append(element("span", "move", moved ? `${moved > 0 ? "up" : "down"} ${Math.abs(moved)}` : "same place"));
    }
    const title = element("span", "title", data.titles[row]);
    title.title = data.titles[row];
    item.append(element("span", "place", place + 1), title, aside);
    return item;
  }));
  const score = $(`${side}-score`);
  score.replaceChildren();
  if (labelOf) score.append("nDCG ", element("b", "", ndcg(rows.map((row) => labelOf.get(row))).toFixed(2)));
}

function message(side, text) {
  $(side).replaceChildren(element("li", "wait", text));
  $(`${side}-score`).replaceChildren();
}

function showSpelling(typed, used) {
  const line = $("spelling");
  line.hidden = typed === used;
  if (line.hidden) return;
  const undo = element("button", "", `Search for “${typed}” instead`);
  undo.type = "button";
  undo.onclick = () => search(typed, { correct: false });
  line.replaceChildren("Showing results for ", element("b", "", used), ". ", undo);
}

async function search(typed, { correct = true } = {}) {
  const mine = ++latest;
  typed = typed.trim();
  if (!typed || !index) return;
  $("query").value = typed;
  for (const button of $("examples").querySelectorAll("button")) button.setAttribute("aria-pressed", button.textContent === typed.toLowerCase());
  const judged = known.get(typed.toLowerCase());
  const labelOf = judged && new Map(judged.rows.map((row, i) => [row, judged.labels[i]]));
  const query = correct ? speller.correct(typed) : typed;
  showSpelling(typed, query);

  const keyword = index.search(query, { only: judged?.rows });
  if (!keyword.length) {
    $("status").textContent = "No product title contains any of these words.";
    message("left", "Nothing found. Try one of the examples.");
    message("right", "Nothing to reorder.");
    return;
  }
  show("left", keyword, labelOf);
  const set = judged ? `${keyword.length} judged products` : `the best ${keyword.length} keyword matches`;
  if (!session) {
    message("right", "The model is still loading. Results appear here when it is ready.");
    return;
  }
  $("status").textContent = `Ranking ${set}…`;
  await new Promise((done) => setTimeout(done)); // let the left list appear first
  if (mine !== latest) return;
  const start = performance.now();
  const scores = await rank(ort, session, tokenizer, query, keyword.map((row) => data.titles[row]));
  if (mine !== latest) return;
  const order = [...keyword.keys()].sort((a, b) => scores[b] - scores[a] || a - b).map((i) => keyword[i]);
  show("right", order, labelOf, keyword);
  $("status").textContent = `The model ranked ${set} in ${Math.round(performance.now() - start)} ms on your device. Top ${Math.min(SHOWN, order.length)} shown.`;
}

$("form").addEventListener("submit", (event) => { event.preventDefault(); search($("query").value); });

try {
  data = await (await get("data.json")).json();
  index = new Index(data.titles);
  speller = new Speller(data.words, data.catalogue, index);
  known = new Map(data.queries.map(([query, rows, labels]) => [query, { rows, labels }]));
  $("known").append(...data.queries.map(([query]) => new Option("", query)));
  $("examples").append(...data.queries.slice(0, data.featured).map(([query]) => {
    const item = document.createElement("li"), button = element("button", "", query);
    button.type = "button";
    button.onclick = () => search(query);
    item.append(button);
    return item;
  }));
  search(data.queries[0][0]);
  try {
    await loadModel((percent) => { $("status").textContent = `Downloading the model, 16 MB: ${percent}%`; });
    await search($("query").value || data.queries[0][0]);
  } catch (error) {
    console.error(error);
    $("status").textContent = "The model could not be loaded, so only keyword results are shown. Reload the page to try again.";
    message("right", "Model unavailable.");
  }
} catch (error) {
  console.error(error);
  $("status").textContent = "The product data could not be loaded. Reload the page to try again.";
}
