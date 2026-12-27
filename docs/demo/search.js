// Search logic of the demo page: BERT tokeniser, keyword match, spelling and nDCG.
// No page code here, so tests/test_demo.mjs can check it against the Python version.

const GAINS = { E: 1, S: 0.1, C: 0.01, I: 0 };
const tokens = (text) => text.toLowerCase().match(/[a-z0-9]+/g) ?? [];

// ---- WordPiece, as in the uncased BERT tokeniser ----
const PUNCTUATION = /[!-/:-@[-`{-~\p{P}]/u;
const CJK = /[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\u{20000}-\u{2ceaf}]/u;

export class Tokenizer {
  constructor(vocabText) {
    this.ids = new Map(vocabText.trimEnd().split("\n").map((piece, id) => [piece, id]));
    [this.cls, this.sep, this.unk, this.pad] = ["[CLS]", "[SEP]", "[UNK]", "[PAD]"].map((p) => this.ids.get(p));
  }

  encode(text) {
    let spaced = "";
    for (const c of text) {
      if (/\s/.test(c)) spaced += " ";
      else if (c === "\ufffd" || /[\p{Cc}\p{Cf}\p{Co}\p{Cn}]/u.test(c)) continue;
      else spaced += CJK.test(c) ? ` ${c} ` : c;
    }
    const plain = spaced.normalize("NFD").replace(/\p{Mn}/gu, "").toLowerCase();
    let split = "";
    for (const c of plain) split += PUNCTUATION.test(c) ? ` ${c} ` : c;
    return split.split(" ").filter(Boolean).flatMap((word) => this.pieces(word));
  }

  pieces(word) {
    const letters = [...word];
    if (letters.length > 100) return [this.unk];
    const out = [];
    for (let start = 0; start < letters.length; ) {
      let end = letters.length, id;
      for (; end > start; end--) {
        id = this.ids.get((start ? "##" : "") + letters.slice(start, end).join(""));
        if (id !== undefined) break;
      }
      if (end === start) return [this.unk];
      out.push(id);
      start = end;
    }
    return out;
  }

  // Only the title is cut when the pair is too long, never the query.
  pair(queryIds, titleIds, maxLength = 128) {
    const query = queryIds.slice(0, maxLength - 3);
    const title = titleIds.slice(0, maxLength - 3 - query.length);
    return { ids: [this.cls, ...query, this.sep, ...title, this.sep], firstTitle: query.length + 2 };
  }
}

// ---- Keyword match ----
export class Index {
  constructor(titles) {
    this.rows = new Map(); // word -> Map(product -> times in the title)
    this.lengths = titles.map((title, row) => {
      const words = tokens(title);
      for (const word of words) {
        if (!this.rows.has(word)) this.rows.set(word, new Map());
        const counts = this.rows.get(word);
        counts.set(row, (counts.get(row) ?? 0) + 1);
      }
      return words.length;
    });
    this.mean = this.lengths.reduce((a, b) => a + b, 0) / titles.length;
  }

  // BM25. With `only`, ranks exactly those products; otherwise returns the best `limit`.
  search(query, { only = null, limit = 40 } = {}) {
    const scores = new Map((only ?? []).map((row) => [row, 0]));
    for (const word of new Set(tokens(query))) {
      const counts = this.rows.get(word);
      if (!counts) continue;
      const idf = Math.log(1 + (this.lengths.length - counts.size + 0.5) / (counts.size + 0.5));
      for (const [row, n] of counts) {
        if (only && !scores.has(row)) continue;
        const gain = (idf * n * 2.5) / (n + 1.5 * (0.25 + (0.75 * this.lengths[row]) / this.mean));
        scores.set(row, (scores.get(row) ?? 0) + gain);
      }
    }
    const ranked = [...scores].sort((a, b) => b[1] - a[1] || a[0] - b[0]).map(([row]) => row);
    return only ? ranked : ranked.slice(0, limit);
  }
}

// ---- Spelling, the method of src/esci_rank/spelling.py ----
// How common a word is comes from all 1.2 million titles. Which words go together
// comes from the products on this page only, to keep the download small.
const deletions = (word) => new Set([word, ...[...word].map((_, i) => word.slice(0, i) + word.slice(i + 1))]);

export function oneEditApart(a, b) {
  if (a === b || Math.abs(a.length - b.length) > 1) return false;
  let i = 0;
  while (i < Math.min(a.length, b.length) && a[i] === b[i]) i++;
  if (a.length === b.length)
    return a.slice(i + 1) === b.slice(i + 1) || (a[i] === b[i + 1] && a[i + 1] === b[i] && a.slice(i + 2) === b.slice(i + 2));
  const [long, short] = a.length > b.length ? [a, b] : [b, a];
  return long.slice(i + 1) === short.slice(i);
}

export class Speller {
  constructor(words, catalogue, index, { typoRate = 0.2, ratio = 10, smoothing = 20 } = {}) {
    Object.assign(this, { catalogue, index, typoRate, ratio, smoothing });
    this.counts = new Map(Object.entries(words));
    this.near = new Map();
    for (const word of this.counts.keys()) {
      if (!/^[a-z]{4,}$/.test(word)) continue;
      for (const key of deletions(word)) this.near.has(key) ? this.near.get(key).push(word) : this.near.set(key, [word]);
    }
  }

  fit(word, context) {
    const rows = this.index.rows.get(word) ?? new Map();
    let fit = Math.log(((this.counts.get(word) ?? 0) + 0.5) / this.catalogue);
    for (const other of context) {
      if (!this.counts.has(other)) continue;
      let both = 0;
      for (const row of this.index.rows.get(other)?.keys() ?? []) if (rows.has(row)) both++;
      fit += Math.log((both + (this.smoothing * this.counts.get(other)) / this.catalogue) / (rows.size + this.smoothing));
    }
    return fit;
  }

  correct(query) {
    const all = [...new Set(tokens(query))];
    return query.replace(/(?<![a-z0-9])[a-z]{4,}(?![a-z0-9])/gi, (typed) => {
      const word = typed.toLowerCase();
      const context = all.filter((t) => t !== word);
      const least = this.ratio * (this.counts.get(word) ?? 0);
      const near = new Set([...deletions(word)].flatMap((key) => this.near.get(key) ?? []));
      let best = null, bestFit = -Infinity;
      for (const known of near) {
        if (!oneEditApart(word, known) || this.counts.get(known) < least || known === word + "s" || word === known + "s") continue;
        const fit = this.fit(known, context);
        if (fit > bestFit) [best, bestFit] = [known, fit];
      }
      const change = Math.log(this.typoRate / (54 * word.length));
      return best && bestFit + change > Math.log(1 - this.typoRate) + this.fit(word, context) ? best : typed;
    });
  }
}

// ---- Model ----
// Sorted by length in batches of 10, because padding is wasted work.
export async function rank(ort, session, tokenizer, query, titles, batch = 10) {
  const queryIds = tokenizer.encode(query);
  const pairs = titles.map((title, at) => ({ at, ...tokenizer.pair(queryIds, tokenizer.encode(title)) }));
  pairs.sort((a, b) => a.ids.length - b.ids.length || a.at - b.at);
  const scores = new Array(titles.length);
  for (let start = 0; start < pairs.length; start += batch) {
    const part = pairs.slice(start, start + batch);
    const width = part.at(-1).ids.length;
    const make = (value) => {
      const data = new BigInt64Array(part.length * width);
      part.forEach((pair, r) => { for (let i = 0; i < width; i++) data[r * width + i] = BigInt(value(pair, i)); });
      return new ort.Tensor("int64", data, [part.length, width]);
    };
    const { logits } = await session.run({
      input_ids: make((p, i) => p.ids[i] ?? tokenizer.pad),
      token_type_ids: make((p, i) => +(i >= p.firstTitle && i < p.ids.length)),
      attention_mask: make((p, i) => +(i < p.ids.length)),
    });
    part.forEach((pair, r) => { scores[pair.at] = logits.data[r]; });
  }
  return scores;
}

export function ndcg(labels) {
  const dcg = (gains) => gains.reduce((sum, gain, i) => sum + gain / Math.log2(i + 2), 0);
  const gains = [...labels].map((label) => GAINS[label]);
  return dcg(gains) / dcg([...gains].sort((a, b) => b - a));
}
