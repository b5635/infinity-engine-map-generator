"""Turns what the user typed into the prompt the model was trained on."""
from __future__ import annotations

import re

# Every training caption had this right after the trigger word. Without it the
# model drifts to a normal side-on fantasy picture.
VIEW = "isometric pre-rendered game background seen from above at an angle"
FINISH = "painted shadows"


def compose(description: str, trigger: str = "", light: str = "",
            palette: str = "") -> str:
    """Trigger word, camera, description, light and colours in one line."""
    text = " ".join(description.split()).strip(" ,.")
    # Old prompts carry their own trigger word and camera.
    text = re.sub(r"^pst-?sigil\s*,\s*", "", text, flags=re.IGNORECASE)
    if VIEW in text:
        text = text.replace(VIEW, "").strip(" ,")
    parts = [trigger, VIEW, text, light, FINISH, palette]
    return ", ".join(p for p in parts if p)
