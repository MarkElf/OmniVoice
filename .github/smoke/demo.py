"""Drive the running web demo: saved voices and the audiobook tab."""

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from gradio_client import Client, handle_file

URL = "http://127.0.0.1:7861"
cmd = "import sys; from omnivoice.cli.demo import main; sys.exit(main(sys.argv[1:]))"
args = ["--ip", "127.0.0.1", "--port", "7861", "--device", "cpu", "--no-asr"]
server = subprocess.Popen([sys.executable, "-c", cmd, *args, "--output-dir", "books"])
try:
    for _ in range(120):
        assert server.poll() is None, "demo exited early"
        try:
            client = Client(URL, verbose=False)
            break
        except Exception:
            time.sleep(5)
    else:
        raise SystemExit("demo did not start")

    tone = 0.2 * np.sin(np.linspace(0, 4000, 72000, dtype=np.float32))
    sf.write("tone.wav", tone, 24000)
    print(client.predict("Clip", handle_file("tone.wav"), "Hello.", "Auto",
                         api_name="/_save_voice_from_clip"))
    # Fails if Gradio may not serve files from the default voices folder.
    clip, text = client.predict("Clip", api_name="/_load_saved_clip")
    print("loaded saved voice:", os.path.basename(clip), text)
    assert text == "Hello."
    print(client.predict("Narrator", "female, british accent", "Auto",
                         api_name="/_save_voice_from_design"))

    Path("tiny.txt").write_text("The lamp was lit.\n\nNobody came home.", "utf-8")
    result = client.predict(
        [handle_file("tiny.txt")], "Saved voice", "Narrator", None, "", "", "Auto",
        300, 8, 1.0, 0.3, "mp3", 0, api_name="/_generate_audiobooks",
    )
    print(result[-1])
    book = Path("books/tiny.mp3")
    assert book.exists() and sf.info(str(book)).duration > 1
    print(client.predict("Clip", api_name="/_delete_saved_voice"))
finally:
    server.kill()
