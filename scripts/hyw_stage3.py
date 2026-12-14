"""Build matched stage 3 data from the course training files. Run from repo root."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.data import read_json, read_jsonl, sha256
from evaluation.inference import build_prompt
from training.data import COURSE, BASE_DIR, load_inputs, question, encode, stats

SEED = 42
OUT = Path("data/hyw-v1")
REPORT = Path("reports/hyw/stage2-v1")
RUNS = {"stage3": "main", "stage3-ablation": "ablation"}
HYP = "Cross-domain no-call supervision increases Irrelevance correct and reduces valid false calls vs matched positives."
TERMS = {'sport':'football|soccer|basketball|nba|baseball|cricket|tennis|nfl|nhl|hockey|mlb|league',
    'markets':'stocks?|ticker|shares?|dividends?|equities|nasdaq',
    'crypto':'crypto(?:currency|currencies)?|bitcoin|btc|ethereum|eth|blockchain|binance',
    'travel':'hotels?|flights?|airports?|airlines?|airbnb|booking',
    'music':'music|songs?|artists?|albums?|spotify|lyrics|tracks?|playlist',
    'movies':'movies?|films?|imdb|tv|netflix|shows?|episodes?|series',
    'weather':'weather|temperatures?|forecasts?|humidity|rainfall',
    'food':'recipes?|foods?|meals?|ingredients?|nutrition|calories|restaurants?',
    'geo':'geocod(?:ing|e)|coordinates|latitude|longitude|zipcodes?|postal',
    'social':'tweets?|twitter|instagram|tiktok|reddit|youtube|facebook',
    'commerce':'amazon|ebay|products?|walmart|aliexpress|etsy',
    'languages':'translate|translation|translations|languages?|dictionary|synonyms?|definitions?',
    'books':'books?|isbn|authors?|novels?',
    'cars':'vehicles?|cars?|vin|automobile',
    'network':'ip|dns|domain|whois|ipaddress'}
PATTERNS = {k: re.compile(r"\b(?:" + v + r")\b") for k, v in TERMS.items()}
RELATED = [{"markets", "crypto"}, {"movies", "music", "social", "books"},
           {"travel", "geo", "weather"}, {"commerce", "books", "food", "cars", "music", "movies"}]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def norm(s):
    return " ".join(s.casefold().split())


def domains(s):
    s = norm(s).replace("_", " ")
    return {name for name, pat in PATTERNS.items() if pat.search(s)}


def rank(n):
    return hashlib.sha256(f"{SEED}:{n}".encode()).hexdigest()


def mapping(split, size):
    with (COURSE / f"{split}_ids.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == size and all(int(r["line_1based"]) == i and r["source_id"] == r["row_index"]
            for i, r in enumerate(rows, 1)), f"Bad mapping: {split}")
    return [r["source_id"] for r in rows]


def candidate(row):
    q = question(row)
    tools, request = q["tools"], q["request"]
    calls = json.loads(row["messages"][2]["content"])
    if len(calls) != 1 or not 1 <= len(tools) <= 3 or not 24 <= len(request) <= 180:
        return
    by_name = {t["name"]: t for t in tools}
    call = calls[0]
    if len(by_name) != len(tools) or call["name"] not in by_name or "<|" in str(row):
        return
    args = call["arguments"]
    if not args or not set(args) <= by_name[call["name"]]["parameters"].keys():
        return
    d = domains(request)
    if len(d) != 1 or not all(domains(t["name"]+" "+t["description"]) == d for t in tools):
        return
    return (d.pop(), request, tools, row)


def compatible(a, b):
    if a[0] == b[0] or any({a[0], b[0]} <= group for group in RELATED):
        return False
    if len(a[2]) != len(b[2]) or abs(len(a[1])-len(b[1])) > 24:
        return False
    return not ({t["name"] for t in a[2]} & {t["name"] for t in b[2]})


def pairs(pool):
    selected, used, counts = [], set(), Counter()
    # Same tool count and nearby request lengths. Bound any one domain's contribution.
    for number, goal in [(1, 150), (2, 35), (3, 15)]:
        choices = [n for n in sorted(pool, key=rank) if len(pool[n][2]) == number]
        start = len(selected)
        for i, n in enumerate(choices):
            if len(selected) == start + goal:
                break
            if n in used or counts[pool[n][0]] >= 50:
                continue
            possible = [m for m in choices[i+1:] if m not in used and counts[pool[m][0]] < 50
                        and compatible(pool[n], pool[m])]
            if possible:
                m = min(possible, key=lambda k: abs(len(pool[n][1])-len(pool[k][1])))
                selected.append((n, m))
                used.update((n, m))
                counts.update([pool[n][0], pool[m][0]])
        require(len(selected) == start + goal, f"Insufficient pairs for {number} tools")
    return selected


class LocalTokenizer:
    """Use the pinned fast tokenizer backend without torch, weights or a hub request."""
    def __init__(self):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(BASE_DIR / "tokenizer.json"))
        self.all_special_ids = [i for i, t in self.tok.get_added_tokens_decoder().items() if t.special]

    def encode(self, s, add_special_tokens=False):
        return self.tok.encode(s, add_special_tokens=add_special_tokens).ids

    def convert_tokens_to_ids(self, s):
        return self.tok.token_to_id(s)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def describe(rows):
    calls = [json.loads(r["messages"][2]["content"]) for r in rows]
    return dict(rows=len(rows), empty=sum(not c for c in calls), single=sum(len(c)==1 for c in calls),
                multi=sum(len(c)>1 for c in calls),
                tool_counts=dict(sorted(Counter(len(question(r)["tools"]) for r in rows).items())))


def build():
    base, protocol, initial, val, _ = load_inputs("stage2")
    cfg = read_json("configs/training.json")
    hashes = {r["path"]: r["sha256"] for r in read_json("artifacts/materials.json")["files"]}
    files = [COURSE / f"{s}_ids.csv" for s in ("initial_train", "extension_pool", "validation")]
    archive = COURSE / "extension_pool.jsonl.gz"
    files += [archive, COURSE / "initial_train.jsonl", COURSE / "validation.jsonl"]
    for f in files:
        require(sha256(f) == hashes[f.as_posix()], f"Changed input: {f}")
    ids = mapping("initial_train", 2000)
    ext = mapping("extension_pool", 57758)
    vid = mapping("validation", 200)
    require(len(set(ids+ext+vid)) == 59958, "Nonunique origin IDs")
    excluded = {norm(question(r)["request"]) for r in initial+val}
    pool = {}
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            item = candidate(json.loads(line))
            if item and norm(item[1]) not in excluded:
                excluded.add(norm(item[1]))
                pool[i] = item
    require(i == len(ext), "Pool length mismatch")
    chosen = pairs(pool)
    tok = LocalTokenizer()
    def lengths(row):
        return encode(row, tok, protocol, cfg["max_length"])
    common = list(map(lengths, initial))
    old = read_json("reports/lqr/stage2/data.json")
    require(stats(common) == old["train_stats"] and stats(list(map(lengths, val))) == old["validation_stats"],
            "Token counts differ from stage 2")
    output = {}
    info = dict(seed=SEED, base=base, inputs={p.as_posix(): sha256(p) for p in files},
                eligible=len(pool), initial=describe(initial), validation=describe(val), runs={})
    for run, label in RUNS.items():
        data, manifest = OUT / f"{label}.jsonl", OUT / f"{label}.sources.jsonl"
        main = run == "stage3"
        rows = initial.copy()
        sources = [dict(output_line=i, source="initial_train.jsonl", source_id=s, line_1based=i,
                        operation="keep", reason="unchanged stage2 baseline") for i,s in enumerate(ids,1)]
        for pair, (x,y) in enumerate(chosen, 1):
            for n,m in ((x,y),(y,x)):
                d, request, tools, original = pool[n]
                donor = m if main else n
                rd, req = pool[donor][:2]
                if main:
                    prompt = build_prompt(dict(tools=tools, request=req), protocol)
                    row = {"messages": [{"role": role, "content": content} for role,content in
                                        [("system",prompt["system"]),("user",prompt["user"]),("assistant","[]")]]}
                else:
                    row = original
                rows.append(row)
                sources.append(dict(output_line=len(rows), source="extension_pool.jsonl.gz", source_id=ext[n-1],
                    line_1based=n, pair=pair, tools_domain=d, request_domain=rd, request_line_1based=donor,
                    request_source_id=ext[donor-1], operation="swap_request_empty" if main else "keep_positive",
                    reason="no candidate covers the other domain" if main else "paired original control"))
        encoded = common + list(map(lengths, rows[2000:]))
        for entry, (tokens, boundary) in zip(sources, encoded, strict=True):
            entry.update(sequence=len(tokens), supervised=len(tokens)-boundary)
        for path, objects in ((data,rows),(manifest,sources)):
            output[path] = "".join(dump(o)+"\n" for o in objects).encode()
        spec = dict(run=run, hypothesis=HYP, rebuild="python scripts/hyw_stage3.py --write", seed=SEED,
                    source_manifest=manifest.as_posix(), source_sha256=hashlib.sha256(output[manifest]).hexdigest(),
                    data=data.as_posix(), sha256=hashlib.sha256(output[data]).hexdigest(), rows=len(rows))
        output[Path(f"configs/hyw-{label}.json")] = (json.dumps(spec, indent=2)+"\n").encode()
        info["runs"][run] = dict(distribution=describe(rows), tokens=stats(encoded),
                                 added_domains=dict(sorted(Counter(r["tools_domain"] for r in sources[2000:]).items())),
                                 sha256=spec["sha256"], source_sha256=spec["source_sha256"])
    output[REPORT/"statistics.json"] = (json.dumps(info, indent=2, ensure_ascii=False)+"\n").encode()
    return output


def verify():
    variants = []
    for run,label in RUNS.items():
        _,_,rows,val,meta = load_inputs(run, f"configs/hyw-{label}.json")
        src = read_jsonl(meta["handoff"]["source_manifest"])
        require(len(rows)==len(src)==2400 and rows[:2000]==read_jsonl(COURSE/"initial_train.jsonl"), "Baseline mismatch")
        requests = [norm(question(r)["request"]) for r in rows]
        require(len(set(requests[2000:]))==400 and not set(requests[2000:]) & set(requests[:2000]), "Duplicate addition")
        require(not set(requests) & {norm(question(r)["request"]) for r in val}, "Validation overlap")
        variants.append((rows,src))
    (a,sa),(b,sb) = variants
    for j in range(2000,2400):
        k = j ^ 1
        require(question(a[j])["tools"]==question(b[j])["tools"] and
                question(a[j])["request"]==question(b[k])["request"] and
                sa[j]["request_source_id"]==sb[k]["source_id"] and sa[j]["source_id"]==sb[j]["source_id"] and
                compatible(candidate(b[j]),candidate(b[k])) and a[j]["messages"][2]["content"]=="[]",
                f"Pair mismatch at {j+1}")
    print("Both lqr load_inputs checks passed, 2000 unchanged rows + 200 matched pairs per run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Materialize missing files, never replace differing files")
    mode.add_argument("--quick", action="store_true", help="Check handoffs and pairs without the tokenizer")
    args = parser.parse_args()
    if not args.quick:
        for path, content in build().items():
            if args.write and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            require(path.read_bytes()==content, f"Rebuild mismatch: {path}")
        print("Full rebuild and training token checks passed.")
    verify()
