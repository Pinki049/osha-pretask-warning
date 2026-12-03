import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval import BM25, ranks_from_scores, tokenize
from schema import clean_text

MODELS = {
    "english_only_MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
    "multilingual_MiniLM": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}
LANGS = ["en", "hi", "mr", "hinglish"]


class FakeEncoder:
    def encode(self, texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False):
        out = np.zeros((len(texts), 512))
        for i, t in enumerate(texts):
            t = f"  {t.lower()}  "
            for j in range(len(t) - 2):
                out[i, hash(t[j:j + 3]) % 512] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def load_encoder(model_name, selftest):
    if selftest:
        return FakeEncoder()
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(model_name)
    except Exception as exc:
        print(f"could not load {model_name}: {type(exc).__name__}: {exc}")
        return None


def doc_embeddings(enc, key, texts, ids, cache_dir, selftest):
    cache = Path(cache_dir) / f"emb_{key}.npz"
    if cache.exists() and not selftest:
        saved = np.load(cache, allow_pickle=False)
        if np.array_equal(saved["ids"], ids):
            return saved["emb"]
    emb = np.asarray(enc.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=not selftest))
    if not selftest:
        np.savez(cache, ids=ids, emb=emb)
    return emb


def pessimistic_rank(scores, target):
    return int((scores >= scores[target]).sum())


def summarise(model, lang, ranks):
    r = np.array(ranks, dtype=float)
    return {"method": model, "query_language": lang, "queries": len(r),
            "top1": round(float((r == 1).mean()), 3), "top3": round(float((r <= 3).mean()), 3),
            "mrr": round(float((1 / r).mean()), 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/all_clean.csv")
    parser.add_argument("--test", default="data/near_miss_test.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--cache", default="data/processed")
    parser.add_argument("--selftest", action="store_true", help="use a stand-in encoder to check the script runs; results are meaningless")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data)
    osha = data[data["is_construction_coded"]].reset_index(drop=True)
    osha_texts = [clean_text(t) for t in osha["abstract"]]
    test = pd.read_csv(args.test, encoding="utf-8")
    n_osha, n_nm = len(osha_texts), len(test)
    doc_texts = osha_texts + test["en"].tolist()
    ids = np.array([str(r) for r in osha["record_id"]] + test["id"].tolist())
    targets = [n_osha + i for i in range(n_nm)]

    rows, details, overlaps = [], [], []

    bm = BM25([tokenize(t) for t in doc_texts])
    for lang in LANGS:
        ranks = [pessimistic_rank(bm.scores(tokenize(q)), targets[i]) for i, q in enumerate(test[lang])]
        rows.append(summarise("keywords_BM25", lang, ranks))
        details += [{"method": "keywords_BM25", "query_language": lang, "id": test["id"][i], "rank": r} for i, r in enumerate(ranks)]

    for key, model_name in MODELS.items():
        enc = load_encoder(model_name, args.selftest)
        if enc is None:
            print(f"skipping {key}")
            continue
        print(f"encoding {n_osha + n_nm} documents with {key} ...")
        docs = doc_embeddings(enc, key, doc_texts, ids, args.cache, args.selftest)
        en_top = []
        for i, q in enumerate(test["en"]):
            sims = docs[:n_osha] @ np.asarray(enc.encode([q], normalize_embeddings=True))[0]
            en_top.append(set(np.argsort(-sims)[:3]))
        for lang in LANGS:
            qs = np.asarray(enc.encode(test[lang].tolist(), normalize_embeddings=True))
            ranks, ov = [], []
            for i in range(n_nm):
                sims = docs @ qs[i]
                ranks.append(pessimistic_rank(sims, targets[i]))
                top = set(np.argsort(-sims[:n_osha])[:3])
                ov.append(len(top & en_top[i]) / 3)
            rows.append(summarise(key, lang, ranks))
            if key == "multilingual_MiniLM":
                hy = []
                for i in range(n_nm):
                    bm_scores = bm.scores(tokenize(test[lang][i]))
                    fused = 1.0 / (60 + ranks_from_scores(docs @ qs[i]))
                    if bm_scores.max() > 0:
                        fused = fused + 1.0 / (60 + ranks_from_scores(bm_scores))
                    hy.append(pessimistic_rank(fused, targets[i]))
                rows.append(summarise("hybrid_BM25+multilingual", lang, hy))
                details += [{"method": "hybrid_BM25+multilingual", "query_language": lang, "id": test["id"][i], "rank": r} for i, r in enumerate(hy)]
            overlaps.append({"method": key, "query_language": lang, "mean_top3_overlap_with_english_query": round(float(np.mean(ov)), 3)})
            details += [{"method": key, "query_language": lang, "id": test["id"][i], "rank": r} for i, r in enumerate(ranks)]

    table = pd.DataFrame(rows)
    table.to_csv(out / "multilingual_retrieval.csv", index=False)
    pd.DataFrame(details).to_csv(out / "multilingual_details.csv", index=False)
    ov = pd.DataFrame(overlaps)
    ov.to_csv(out / "multilingual_overlap.csv", index=False)
    if args.selftest:
        print("\nSELFTEST: stand-in encoder, the numbers below are meaningless\n")
    print(f"=== finding the English version of each near-miss among {n_osha + n_nm} documents ===")
    print("(en is the identical sentence, a sanity check; hinglish is Hindi in Roman script)")
    print(table.to_string(index=False))
    print("\n=== do Hindi and Marathi queries return the same OSHA reports as the English query? (top 3) ===")
    print(ov[ov["query_language"] != "en"].to_string(index=False))


if __name__ == "__main__":
    main()