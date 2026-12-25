"""Check the browser tokenizer against Hugging Face tokenizers (requires Node.js)."""
import json
import subprocess
from pathlib import Path
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
tokenizer = Tokenizer.from_file(str(HERE / "public/models/tokenizer.json"))
samples = ["Once upon a time, a little girl", "The dog ran home.", "Hello  world!\nA story.",
           "Café in the forest 🌳", "I'm happy, she's here."]
script = """
const fs=require('fs');
const {StoryTokenizer}=require('./public/app.js');
const tok=new StoryTokenizer(JSON.parse(fs.readFileSync('./public/models/tokenizer.json')));
const samples=JSON.parse(fs.readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(samples.map(s=>tok.encode(s))));
"""
output = subprocess.run(["node", "-e", script], cwd=HERE, input=json.dumps(samples),
                        text=True, capture_output=True, check=True)
for sample, actual in zip(samples, json.loads(output.stdout)):
    expected = tokenizer.encode(sample, add_special_tokens=False).ids
    if actual != expected:
        raise AssertionError(f"Mismatch for {sample!r}: {actual} != {expected}")
    print("OK", repr(sample))
