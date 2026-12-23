"""Classify word units with the study tagger and script rules for Figure 4b."""

import collections
import unicodedata
from pathlib import Path

import regex
from lingua import Language, LanguageDetectorBuilder
from ufal.udpipe import Model, Pipeline, ProcessingError

from src.experiments.core import CONFIG, read

MODELS = read(CONFIG / "upos.json")
CONTENT = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}
FUNCTION = {"DET", "AUX", "ADP", "PRON", "CCONJ", "SCONJ", "PART"}
LATIN = {"en", "fr", "es", "de", "pt", "it", "nl", "tr", "id", "pl"}
det = None
loaders = {}
graphemes = regex.compile(r"\X")
mark = regex.compile(r"\p{Extended_Pictographic}|\p{Regional_Indicator}|\u20e3")
runs = regex.compile(
    r"(?P<cjk>[\p{Han}\p{Hiragana}\p{Katakana}ー]+)|(?P<latin>\p{Latin}[\p{Latin}\p{M}]*)|(?P<ru>\p{Cyrillic}+)|(?P<ar>\p{Arabic}[\p{Arabic}\p{M}]*)|(?P<ko>\p{Hangul}+)|(?P<he>\p{Hebrew}+)|(?P<hi>\p{Devanagari}+)|(?P<el>\p{Greek}+)|(?P<unknown>\p{L}+)|(?P<rest>[^\p{L}]+)"
)
kana = regex.compile(r"[\p{Hiragana}\p{Katakana}]")
lookup = {x.iso_code_639_1.name.lower(): x for x in Language.all() if x.iso_code_639_1}


def latin_lang(t, fallback):
    global det
    if len(regex.findall(r"\p{Latin}+", t)) < 6:
        return fallback
    if det is None:
        det = (
            LanguageDetectorBuilder.from_languages(*(lookup[k] for k in sorted(LATIN)))
            .with_low_accuracy_mode()
            .with_minimum_relative_distance(0.18)
            .build()
        )
    chosen = det.detect_language_of(t[:1800])
    return chosen.iso_code_639_1.name.lower() if chosen else fallback


def spans(text):
    for block in text.splitlines():
        if not block.strip():
            continue
        jap = bool(kana.search(block))
        fallback = latin_lang(block, "en")
        buff = []
        last = None
        for m in runs.finditer(block):
            typ = m.lastgroup
            if typ == "rest":
                buff.append(m[0])
                continue
            lang = "ja" if jap and typ == "cjk" else "zh" if typ == "cjk" else typ
            if last and last != lang:
                yield (latin_lang("".join(buff), fallback) if last == "latin" else last), "".join(buff)
                buff = []
            last = lang
            buff.append(m[0])
        if buff:
            yield (
                (latin_lang("".join(buff), fallback) if last == "latin" else last or fallback),
                "".join(buff),
            )


def counts(text, model_dir):
    model_dir = Path(model_dir)
    pipes = loaders.setdefault(model_dir, {})
    out = collections.Counter()
    langs = collections.Counter()

    def mask(m):
        t = m[0]
        if mark.search(t):
            out["emoji"] += 1
            return " "
        if any(unicodedata.category(c).startswith("S") or c in "%‰‱" for c in t):
            out["other_symbol"] += 1
            return " "
        return t

    text = graphemes.sub(mask, text)
    for lang, chunk in spans(text):
        if not regex.search(r"[\p{L}\p{N}]", chunk):
            continue
        if lang not in MODELS:
            out["unsupported_script_graphemes"] += len(regex.findall(r"\p{L}", chunk))
            continue
        if lang not in pipes:
            model = Model.load(str(model_dir / (lang + ".udpipe")))
            if model is None:
                raise RuntimeError("missing UDPipe " + lang)
            pipes[lang] = (model, Pipeline(model, "tokenize", "", "none", "conllu"))
        err = ProcessingError()
        parsed = pipes[lang][1].process(chunk, err)
        if err.occurred():
            raise ValueError(err.message)
        for line in parsed.splitlines():
            parts = line.split("\t")
            if len(parts) != 10 or not parts[0].isdigit():
                continue
            tag = parts[3]
            langs[lang] += 1
            out["upos_" + tag] += 1
            if tag in CONTENT:
                out["word_content"] += 1
            elif tag in FUNCTION:
                out["word_function"] += 1
    out["content"] = out["word_content"] + out["emoji"] + out["other_symbol"]
    out["function"] = out["word_function"]
    return dict(counts=dict(out), tagger_tokens_by_language=dict(langs))
