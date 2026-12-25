"""BM25 keyword search over the LawBot corpus (no PyTorch, fits free hosting)."""
import json, math, re
from collections import Counter, defaultdict

STOP = set("a an the of to in is are was were be by for on and or what which who whom how does do did can under with this that it its as at from".split())


def tokenize(text):
    text = text.lower()
    words = [t for t in re.findall(r"[a-z0-9]+", text) if t not in STOP]
    # "article 21" also becomes one token, so it does not match stray 21s (dates, form numbers)
    refs = [f"{kind}_{num}" for kind, num in re.findall(r"\b(article|section)\s+(\d+[a-z]*)", text)]
    return words + refs * 3


class BM25Index:
    def __init__(self, path, k1=1.5, b=0.75):
        with open(path, encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        self.k1, self.b = k1, b
        self.postings, self.lengths = defaultdict(list), []
        for i, row in enumerate(self.rows):
            tokens = tokenize(f"{row['source']} {row['instruction']} {row['output']}")
            self.lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term].append((i, tf))
        self.avg = sum(self.lengths) / len(self.lengths)

    def search(self, query, top_k=4):
        scores, n = defaultdict(float), len(self.rows)
        for term in set(tokenize(query)):
            hits = self.postings.get(term, [])
            idf = math.log(1 + (n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        best = sorted(scores, key=scores.get, reverse=True)[:top_k]
        return [{**self.rows[i], "score": round(scores[i], 2)} for i in best]
