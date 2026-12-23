"""Count literal marks, Markdown constructs and emoji concentration in the Figure 2a cohort."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import sys

import emoji
import regex
from markdown_it import MarkdownIt

LANGS = ("English", "Chinese", "Japanese", "Spanish", "Arabic", "French")
MODELS = ("Gemini", "GPT", "DeepSeek", "Qwen", "GLM", "MiniMax", "Hunyuan", "Doubao")
CATS = ("Emoji", "Punctuation", "Math and relations", "List markers", "Markdown")
md = MarkdownIt("commonmark").enable("strikethrough")
clusters = regex.compile(r"\X")
leaders = regex.compile(r"(?m)^[^\S\r\n]*(?P<tag>[-+*•‣◦▪▫●○]|\d{1,9}[.)、]|[①-⑳])(?=[^\S\r\n]|\p{L}(?<=[①-⑳]\p{L})|$)")
circled = regex.compile(r"(?m)^[^\S\r\n]*([①-⑳])")
ascii_rel = regex.compile(r"<=>|<->|-->|==>|->|<-|=>|<=|>=|!=|==|~=|:=|\+/-")
sequences = regex.compile(r"[!?！？]{2,}|([.,。，…⋯—–-])\1+")
args = argparse.ArgumentParser()
args.add_argument("--nature-output", type=Path, required=True)
args.add_argument("--out", type=Path, required=True)
args.add_argument("--combined-symbols", action="store_true", help="Pool all non-emoji writing marks for panel c.")
args.add_argument("--exclude-punctuation", action="store_true", help="With --combined-symbols, count punctuation-shaped marks only in recognized structural uses.")
args=args.parse_args()
if args.exclude_punctuation and not args.combined_symbols:
    raise SystemExit("--exclude-punctuation requires --combined-symbols")
root=args.nature_output
sys.path.insert(0,str(root/"analysis-20260914/dependencies"))
import unicodedataplus as ud
sys.path.insert(0,str(root.parents[1]/"scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import analyze_nature_context_languages as context
context.regex=regex


def family(name):
    name=name.rsplit("/",1)[-1]
    return "Hunyuan" if name.lower()=="hy4" else next(m for m in MODELS if name.lower().startswith(m.lower()))


def lang(dataset):
    code=dataset.split("-")[-1]
    return {"cnn":"English","simplified":"Chinese","japanese":"Japanese","spanish":"Spanish",
            "arabic":"Arabic","french":"French","dailymail":"English"}[code]


def cohort():
    fr=root/"fig2-fr-es-ar-six-models-20261119"
    folders=[(root/"generation-pilot-20260910-default-v2/generations","cnn-dailymail-*.json"),
             (root/"xlsum-zh-ja-luna-20260914/generations","xlsum-*.json"),
             (fr/"figures/sources/raw-zh-ja","xlsum-*.json")]
    for folder,pattern in folders:
        for file in sorted(folder.glob(pattern)):
            for r in json.loads(file.read_text())["records"]:
                if r["status"]=="ok" and r.get("bt","").strip():
                    yield (lang(r["id"].split(":")[0]),family(r["requested_model"])),r["id"],r["bt"]
    for folder in (fr,fr/"zh-ja-supplement"):
        for file in sorted((folder/"composition").glob("*/*/*.json")):
            c=json.loads(file.read_text())
            if c["status"]!="ok":
                continue
            r=json.loads((folder/"records"/file.relative_to(folder/"composition")).read_text())
            assert r["id"]==c["id"] and hashlib.sha256(r["bt"].encode()).hexdigest()==c["output_sha256"]
            yield (lang(c["dataset"]),family(c["requested_model"])),c["id"],r["bt"]


@lru_cache(maxsize=40000)
def classify(g):
    is_emoji=emoji.is_emoji(g) and ("\ufe0f" in g or "\u200d" in g or "\u20e3" in g or any(ud.is_emoji_presentation(c) for c in g))
    if is_emoji:
        return True,"Emoji"
    base=[ud.category(c) for c in g if ud.category(c)[0] in "LNSP"]
    if not base:
        return False,None
    if "Sm" in base or any(0x2190<=ord(c)<=0x21ff or 0x27f0<=ord(c)<=0x27ff or 0x2900<=ord(c)<=0x297f for c in g):
        return True,"Math and relations"
    if any(x.startswith("P") for x in base):
        return True,"Punctuation"
    return True,None


def markdown(text, counts):
    code_lines=set()
    for t in md.parse(text):
        if t.type in ("fence","code_block"):
            code_lines.update(range(*t.map))
        if t.type=="fence":
            counts["Markdown","Fenced code "+t.markup[0]*3]+=1
        elif t.type=="heading_open":
            counts["Markdown","Heading "+t.tag[1:]]+=1
        elif t.type in ("blockquote_open","hr","code_block"):
            counts["Markdown",{"blockquote_open":"Block quote","hr":"Thematic break","code_block":"Indented code"}[t.type]]+=1
        for c in t.children or ():
            if c.type in ("strong_open","em_open","s_open"):
                counts["Markdown",{"strong_open":"Bold ","em_open":"Italic ","s_open":"Strike "}[c.type]+c.markup]+=1
            elif c.type in ("code_inline","link_open","image","hardbreak"):
                counts["Markdown",{"code_inline":"Inline code","link_open":"Link","image":"Image","hardbreak":"Hard break"}[c.type]]+=1
    return code_lines


def tally(text):
    counts=Counter()
    comparable=Counter()
    mask,_=context.protection(text)
    no_lists=markdown(text,counts)
    reserved={}
    offset=0
    for line_no,line in enumerate(text.splitlines(keepends=True)):
        match=leaders.match(line) or circled.match(line)
        if match and line_no not in no_lists:
            start,end=match.span(1)
            reserved[offset+start]=(offset+end,"List markers",match.group(1))
        offset+=len(line)
    for pat,category in [(ascii_rel,"Math and relations"),(sequences,"Punctuation")]:
        for m in pat.finditer(text):
            reserved.setdefault(m.start(),(m.end(),category,m.group()))
    skip=0
    visible=0
    for m in clusters.finditer(text):
        g=m.group()
        vis,cat=classify(g)
        visible+=vis
        if cat=="Emoji":
            counts[cat,g.replace("\ufe0f","")]+=1
            if not mask[m.start()]:
                comparable[g.replace("\ufe0f","")]+=1
        elif m.start()>=skip:
            if m.start() in reserved and m.end()<=reserved[m.start()][0]:
                skip,cat,mark=reserved[m.start()]
                counts[cat,mark]+=1
            elif cat:
                counts[cat,g]+=1
    return visible,counts,comparable


def write(name,rows):
    with (args.out/name).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


def main():
    summary=defaultdict(Counter); hits=defaultdict(Counter); ids=defaultdict(set)
    visible=Counter(); emoji_parts=defaultdict(Counter)
    for key,uid,text in cohort():
        assert uid not in ids[key];ids[key].add(uid)
        n,c,parts=tally(text);assert n
        visible[key]+=n;summary[key].update(c);hits[key].update(c.keys())
        emoji_parts[key].update({mark:count/n for mark,count in parts.items()})
    expected={}
    src=root/"fig2-character-composition-heatmap/figure/character-composition-data.csv"
    for row in csv.DictReader(src.open(encoding="utf-8-sig")):
        if row["character_category"]=="Emoji":
            expected[row["input_language"],row["model_family"]]=(int(row["valid_outputs"]),float(row["mean_document_share_pct"]))
    assert set(ids)==set(expected)
    args.out.mkdir(parents=True,exist_ok=True)
    overview=[]; details=[]; ranks=[]; breakdown=[]
    tokens=Counter()
    for c in summary.values():tokens.update(c)
    for k in sorted(ids,key=lambda k:(LANGS.index(k[0]),MODELS.index(k[1]))):
        n=len(ids[k]); assert n==expected[k][0],(k,n,expected[k])
        cp=100*sum(emoji_parts[k].values())/n
        for mark,part in emoji_parts[k].items():
            breakdown.append(dict(input_language=k[0],model=k[1],emoji=mark,percentage_points=100*part/n))
        assert abs(cp-expected[k][1])<0.055,(k,cp,expected[k][1])
        e=sorted(((v,s) for (cat,s),v in summary[k].items() if cat=="Emoji"),key=lambda x:(-x[0],x[1]))
        total=sum(v for v,_ in e);top=sum(v for v,_ in e[:3])
        common=dict(input_language=k[0],model=k[1],n=n,visible=visible[k])
        overview.append(dict(**common,emoji_events=total,emoji_per_10k=10000*total/visible[k],emoji_types=len(e),
            top3_count=top,top3_pct=100*top/total if total else "",top3=" | ".join(f"{s} {v}" for v,s in e[:3]),fig_a_emoji_pct=cp))
        peers=[p for p in ids if p!=k and p[0]==k[0]]
        for (cat,mark),v in summary[k].items():
            rate=v*10000/visible[k]
            peer=sum(10000*summary[p][cat,mark]/visible[p] for p in peers)/len(peers)
            details.append(dict(**common,category=cat,mark=mark,count=v,documents=hits[k][cat,mark],
                rate=rate,peer_rate=peer,log2_ratio=math.log2((rate+1)/(peer+1))))
    for cat in CATS:
        order=sorted((m for c,m in tokens if c==cat),key=lambda m:(-tokens[cat,m],m))
        for i,m in enumerate(order):
            ranks.append(dict(category=cat,rank=i+1,mark=m,count=tokens[cat,m]))
    write("counts.csv",details);write("global-ranks.csv",ranks);write("emoji-concentration.csv",overview)
    write("figure-a-emoji-breakdown.csv",breakdown)
    for r in overview:
        if r["input_language"]=="Chinese" and r["model"]=="Qwen": print(r,flush=True)
    print("Groups, outputs, visible",len(ids),sum(map(len,ids.values())),sum(visible.values()),flush=True)
    print([(c,[(r["mark"],r["count"]) for r in ranks if r["category"]==c][:10]) for c in CATS],flush=True)


if __name__=="__main__":
    if args.combined_symbols:
        from combined_symbols import count_combined
        count_combined(root, args.out, cohort(), MODELS, classify, md, exclude_punctuation=args.exclude_punctuation)
    else:
        main()
