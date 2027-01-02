"""Compare intent classifiers on the golden sentences of the OVOS skills.

    python tests/bench/compare_models.py collect <skill clones> <corpus> <out>
    python tests/bench/compare_models.py run <out>
    python tests/bench/compare_models.py table <out>

``collect`` reads ``golden_utterances_<lang>.jsonl`` from ``origin/dev`` of each
clone and marks the sentences that ``<corpus>/<lang>.jsonl`` also holds.
``run`` adds the prediction of each model, and ``table`` prints the scores.
``<out>.tsv`` holds one row per sentence, and ``<out>.json`` the versions, the
commits and the registered intents, so ``run`` and ``table`` need no clones.
``run`` needs the ``legacy`` extra. The corpus files are
``<lang>/train_templates.jsonl`` of the ``OpenVoiceOS/ovos-intents`` dataset,
revision ``v7-preview2``.
"""
import csv
import json
import os
import re
import subprocess
import sys
import unicodedata
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

LANGS = ["en-US", "pt-PT", "pt-BR", "es-ES", "ca-ES", "gl-ES", "eu-ES", "da-DK", "de-DE", "nl-NL", "it-IT", "fr-FR"]
MULTI = ("OpenVoiceOS/ovos-m2v-intents-multilingual", "42f773fc40c21503cc63ea6483c2add1c32793d1")
CURRENT = {lang: (*MULTI, lang[:2]) for lang in LANGS}
CURRENT |= {"en-US": ("OpenVoiceOS/ovos-m2v-intents-en", "5f92f59b2f79a1cf763fb1d1e1fde605394537b9", "int8"),
            "it-IT": (*MULTI, "int8"), "fr-FR": (*MULTI, "int8")}
LEGACY = {lang: ("OpenVoiceOS/ovos-model2vec-intents-LaBSE",
                 "0e7909bbedc1bde5274477c3b2ded7f93e3a4685", "") for lang in LANGS}
MODELS = {"legacy": LEGACY, "current": CURRENT}
CONF_HIGH = 0.7
FIELDS = ["lang", "in_corpus", "utterance", "intent"]


def norm(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def write(out, meta, rows):
    Path(f"{out}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    with open(f"{out}.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(out):
    with open(f"{out}.tsv", newline="") as f:
        return json.loads(Path(f"{out}.json").read_text()), list(csv.DictReader(f, delimiter="\t"))


def git(repo, *args):
    """A folder with no ``origin/dev`` gives no output, so ``collect`` skips it."""
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=False).stdout


def collect(clones, corpus, out):
    meta, rows = {"skills": {}}, []
    for repo in sorted(Path(clones).iterdir()):
        paths = [p for p in git(repo, "ls-tree", "-r", "--name-only", "origin/dev").splitlines()
                 if re.search(r"/golden_utterances_([\w-]+)\.jsonl$", p)]
        for path in paths:
            lang = path.rsplit("_", 1)[1][:-6]
            if lang not in LANGS:
                continue
            meta["skills"][repo.name] = git(repo, "rev-parse", "origin/dev").strip()
            for line in filter(str.strip, git(repo, "show", f"origin/dev:{path}").splitlines()):
                r = json.loads(line)
                intent = r["intent_label"].split(":")[-1].removesuffix(".intent")
                rows.append(dict(zip(FIELDS, (lang, 0, " ".join(r["utterance"].split()),
                                              f"{r['skill_id']}:{intent}"))))
    for lang in LANGS:
        golden = defaultdict(list)
        for r in rows:
            if r["lang"] == lang:
                golden[norm(r["utterance"])].append(r)
        with open(Path(corpus) / f"{lang}.jsonl") as f:
            for line in f:
                for r in golden.get(norm(json.loads(line)["utterance"]), ()):
                    r["in_corpus"] = 1
    meta["intents"] = sorted({r["intent"] for r in rows})
    write(out, meta, sorted(rows, key=lambda r: LANGS.index(r["lang"])))
    print(f"{len(meta['skills'])} skills, {len(rows)} sentences, {len(meta['intents'])} intents")


def predict(name, model, langs, rows, intents):
    """Fill the columns of one model. ``legacy_no_suffix`` lets a label that ends
    in ``.intent`` count as its intent, which the plugin itself does not do."""
    from ovos_utils.fakebus import FakeBus

    from ovos_m2v_pipeline import Model2VecIntentPipeline
    from ovos_m2v_pipeline.renames import RENAMED_LABELS
    repo, revision, subfolder = model
    pipe = Model2VecIntentPipeline(FakeBus(), {
        "model": repo, "revision": revision, "subfolder": subfolder, "low_tier": "classifier",
        "model_load_budget": 600, "conf_high": CONF_HIGH, "conf_medium": 0.5, "conf_low": 0.15})
    pipe._ensure_model()
    assert pipe.model is not None, model
    strict = set(intents)
    old = {k for k, v in RENAMED_LABELS.items() if v in strict}
    loose = strict | old | {f"{i}.intent" for i in strict | old}
    columns = {name: strict}
    if name == "legacy":
        columns["legacy_no_suffix"] = loose
    for r in rows:
        if r["lang"] not in langs:
            continue
        for column, registered in columns.items():
            pipe.intents = registered
            m = pipe.match_low([r["utterance"]], r["lang"], None)
            label = m.match_type.removesuffix(".intent") if m else ""
            r[column] = RENAMED_LABELS.get(label, label)
            r[f"{column}_conf"] = round(m.match_data["confidence"], 6) if m else 0


def run(out):
    meta, rows = read(out)
    meta["versions"] = {p: version(p) for p in ("ovos-m2v-pipeline", "model2vec", "scikit-learn", "skops")}
    meta["models"] = MODELS
    for name, by_lang in MODELS.items():
        langs = defaultdict(list)
        for lang, model in by_lang.items():
            langs[model].append(lang)
        for model, group in langs.items():
            predict(name, model, group, rows, meta["intents"])
            print(name, *model, *group, flush=True)
    write(out, meta, rows)


def table(out):
    _, rows = read(out)
    print("| Language | Sentences | Model | Right | Wrong | No answer |\n| --- | --- | --- | --- | --- | --- |")
    for lang in LANGS:
        kept = [r for r in rows if r["lang"] == lang and r["in_corpus"] == "0"]
        for column in ("legacy", "legacy_no_suffix", "current"):
            answered = [r for r in kept if float(r[f"{column}_conf"]) >= CONF_HIGH]
            right = sum(r[column] == r["intent"] for r in answered)
            shares = (right, len(answered) - right, len(kept) - len(answered))
            print(f"| {lang} | {len(kept)} | {column} | "
                  + " | ".join(f"{100 * n / len(kept):.1f}%" for n in shares) + " |")


if __name__ == "__main__":
    {"collect": collect, "run": run, "table": table}[sys.argv[1]](*sys.argv[2:])
    sys.stdout.flush()
    os._exit(0)
