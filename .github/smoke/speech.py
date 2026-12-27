"""End-to-end speech check on CPU. Usage: speech.py {new,old} OUT_DIR"""

import os
import subprocess
import sys
import time

import soundfile as sf
import torch

import omnivoice
from omnivoice import OmniVoice

tag, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
print(tag, omnivoice.__file__)

sentence = (
    "She packed the lantern, checked the map twice, and followed the narrow path "
    "along the river until the lights of the village disappeared behind her. "
)
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32
)

rates = []
original = model._generate_iterative


def spy(task, config):
    rates.append(task.target_lens[0] / len(task.texts[0]))
    return original(task, config)


# Long text without a reference: only chunk timing matters, so few steps.
model._generate_iterative = spy
torch.manual_seed(0)
start = time.time()
audio = model.generate(
    text=(sentence * 6).strip(), speed=1.5, instruct="female, british accent", num_step=4
)[0]
model._generate_iterative = original
print(f"long text at 1.5x: {audio.size / 24000:.1f}s audio, {time.time() - start:.0f}s")
print("frames per character, by chunk:", [round(r, 3) for r in rates])
sf.write(f"{out}/{tag}_long.wav", audio.squeeze(), 24000)
if tag == "old":
    sys.exit()

assert len(rates) > 1, "text was not chunked"
assert max(rates) / min(rates) < 1.25, "speed drifts between chunks"

said = "Hello there, this is a short reference recording for the cloning test."
ref = model.generate(text=said, instruct="female, british accent", num_step=16)[0]
sf.write(f"{out}/ref.wav", ref.squeeze(), 24000)
cmd = ["ffmpeg", "-y", "-v", "error", "-i", f"{out}/ref.wav", "-c:a", "aac"]
subprocess.run(cmd + [f"{out}/ref.m4a"], check=True)

model.load_asr_model("openai/whisper-base.en")
prompt = model.create_voice_clone_prompt(f"{out}/ref.m4a", ref_text="   ")
print("M4A reference, blank transcript ->", repr(prompt.ref_text))
assert "reference" in prompt.ref_text.lower()

clips = model.generate(
    text=["The clone should say this sentence clearly.", "This one is a little faster."],
    voice_clone_prompt=[prompt, prompt],
    speed=[None, 1.3],
    num_step=16,
)
for i, (clip, word) in enumerate(zip(clips, ["sentence", "faster"])):
    path = f"{out}/clone{i}.wav"
    sf.write(path, clip.squeeze(), 24000)
    heard = model.transcribe(path)
    print(f"clone {i}: {clip.size / 24000:.2f}s, heard {heard!r}")
    assert word in heard.lower()
