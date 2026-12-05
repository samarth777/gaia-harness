"""Example adapter for a local or hosted chat-completions-compatible endpoint."""

import json
import os
import sys
from urllib.request import Request, urlopen


def messages(state, vision):
    # Keep the evidence reference next to its corresponding image in the user message.
    images = []

    def clean(value, location):
        if isinstance(value, dict):
            if value.get("mime") == "image/png" and "base64" in value:
                if vision:
                    images.extend(
                        [
                            {"type": "text", "text": location},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/png;base64," + value["base64"]
                                },
                            },
                        ]
                    )
                return {"mime": "image/png", "image_attached": vision}
            return {k: clean(v, location + "/" + k) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v, location + "/" + str(i)) for i, v in enumerate(value)]
        return value

    payload = json.dumps(clean(state, "packet"), allow_nan=False)
    content = [{"type": "text", "text": payload}, *images] if images else payload
    return [
        {"role": "system", "content": state["task"] + " Return one JSON object."},
        {"role": "user", "content": content},
    ]


def main():
    state = json.load(sys.stdin)
    headers = {"Content-Type": "application/json"}
    if token := os.environ.get("GAIA_MODEL_TOKEN"):
        headers["Authorization"] = "Bearer " + token
    body = {
        "model": os.environ["GAIA_MODEL_NAME"],
        "messages": messages(state, os.environ.get("GAIA_MODEL_VISION") == "1"),
    }
    req = Request(
        os.environ["GAIA_MODEL_URL"], data=json.dumps(body).encode(), headers=headers
    )
    with urlopen(
        req, timeout=float(os.environ.get("GAIA_MODEL_TIMEOUT", "50"))
    ) as response:
        reply = json.load(response)["choices"][0]["message"]["content"]
    print(json.dumps(parse(reply), allow_nan=False))


def parse(reply):
    """Accept a bare JSON object, or one wrapped in a code fence or surrounded by prose."""
    try:
        return json.loads(reply)
    except json.JSONDecodeError:
        start = reply.find("{")
        if start < 0:
            raise
        return json.JSONDecoder().raw_decode(reply[start:])[0]


if __name__ == "__main__":
    main()
