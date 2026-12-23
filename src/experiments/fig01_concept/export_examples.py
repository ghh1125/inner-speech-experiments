"""Check and export the three recorded cross-model exchanges in Figure 1b."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "results/fig01-concept"


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def examples():
    en = read("english-wedding.json")
    multi = read("multilingual-examples.json")
    if multi["protocol"] != json.loads((ROOT / "src/config/fig01b.json").read_text()):
        raise ValueError("The recorded multilingual protocol changed")
    for key, field in (("original", "original_utf8_bits"), ("bt", "bt_utf8_bits")):
        if len(en[key].encode("utf-8")) * 8 != en[field]:
            raise ValueError("Unmatched English case length")
    cases = [dict(language="en", source=en["original"], message=en["bt"],
                  producer=en["compressor"], reader=en["receiver"],
                  qa=[(q["question"], en["answers"][q["id"]]) for q in en["questions"]])]
    protocol = multi["protocol"]
    for item in multi["cases"]:
        if (item["producer_response_model"] != protocol["producer"]
                or item["reader_response_model"] != protocol["reader"]):
            raise ValueError("Model identities disagree with the recorded protocol")
        answers = re.split(r"(?m)^\s*[1-3][.、]\s*", item["reader_answers"].strip())
        if len(answers) != 4 or answers[0]:
            raise ValueError("Expected three numbered answers")
        cases.append(dict(language=item["language"], source=item["source"], message=item["bt"],
                          producer=item["producer_response_model"], reader=item["reader_response_model"],
                          qa=list(zip(item["questions"], (a.strip() for a in answers[1:]), strict=True))))
    if [c["language"] for c in cases] != ["en", "zh", "es"]:
        raise ValueError("Expected English, Chinese and Spanish cases")
    for case in cases:
        if not case["source"] or not case["message"] or len(case["qa"]) != 3 or not all(q and a for q, a in case["qa"]):
            raise ValueError("Incomplete recorded example")
    return dict(recorded=cases)


if __name__ == "__main__":
    target = ROOT / "build/calculations/fig01/examples.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(examples(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Figure 1b verified. Three messages and nine recorded answers.")
