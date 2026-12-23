"""Fill and outline pairs shared by the manuscript plots."""

MODELS = {
    "Gemini": ("#D1A04C", "#96641F"),
    "GPT 5.6 Luna": ("#647A9A", "#3A526F"),
    "DeepSeek": ("#4E94A7", "#22667D"),
    "Qwen": ("#C27759", "#98492D"),
    "GLM": ("#85A76A", "#4A733F"),
    "MiniMax": ("#9981B0", "#6C518B"),
    "Hunyuan": ("#348878", "#105F54"),
    "Doubao": ("#B66781", "#883C59"),
    "GPT 6.1 Terra": ("#364C64", "#223A53"),
}

ALIASES = {
    "GPT": "GPT 5.6 Luna",
    "DeepSeek V4.1 Flash": "DeepSeek",
    "Qwen3.8-Flash": "Qwen",
    "GLM 5.3 Flash": "GLM",
    "MiniMax M3": "MiniMax",
    "Doubao Seed 2.1 Pro": "Doubao",
}

FILLS = ("#C77C59", "#469682")
CONTRAST_FILLS = ("#D4865C", "#258878")
EDGES = ("#9E492A", "#095F53")
SYMBOL = "#71568D"


def model_color(name):
    return MODELS[ALIASES.get(name, name)]
