# =====================================================================
# DuckTalk — QUANTIZE CELL (run in a new cell; works whether or not the demo app is running)
#   1) merge LoRA into Qwen3-4B on CPU (doesn't touch the GPU / running app)
#   2) convert to GGUF (f16) and quantize to Q4_K_M with llama.cpp
#   3) benchmark CPU tok/s with llama-bench (your "modest hardware" number)
#   4) score the quantized model on the 38 hand-written questions (CPU, llama-server)
# Output: /kaggle/working/ducktalk/gguf/ducktalk-qwen3-4b-Q4_K_M.gguf  (~2.5 GB)
# Time: ~25–35 min for steps 1–3, + ~10–20 min for step 4. Files are saved before step 4,
#       so if you're short on time you can stop the cell during step 4 without losing anything.
# =====================================================================
import os, sys, re, json, time, shutil, subprocess, urllib.request

OUT    = "/kaggle/working/ducktalk"
LORA   = f"{OUT}/lora_ft_4b_v2"
BASE   = "Qwen/Qwen3-4B"
QUANTS = ["Q4_K_M"]              # add "Q8_0" if you also want a higher-quality file (~4.3 GB)
RUN_GGUF_EVAL = True             # step 4
MERGED, LC, GG = "/tmp/ducktalk_merged", "/tmp/llama.cpp", f"{OUT}/gguf"
F16 = "/tmp/ducktalk-f16.gguf"
os.makedirs(GG, exist_ok=True)
NCPU = os.cpu_count()

def sh(cmd, check=True):
    print("$", cmd[:160], flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if check and r.returncode != 0:
        print(r.stdout[-2000:]); print(r.stderr[-4000:]); raise RuntimeError(f"failed: {cmd[:100]}")
    return r

print("Disk free in /tmp:", shutil.disk_usage("/tmp").free // 2**30, "GB | in /kaggle/working:",
      shutil.disk_usage("/kaggle/working").free // 2**30, "GB")
assert os.path.exists(f"{LORA}/adapter_config.json"), f"adapter not found at {LORA}"

# ---------- 1) merge LoRA on CPU ----------
t0 = time.time()
if not os.path.exists(f"{MERGED}/config.json"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    print("Loading base on CPU and merging adapter...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(base, LORA).merge_and_unload()
    merged.save_pretrained(MERGED, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(LORA).save_pretrained(MERGED)
    del base, merged
    import gc; gc.collect()
print(f"[1/4] merged model at {MERGED} ({time.time() - t0:.0f}s)")

# ---------- 2) llama.cpp: build + convert + quantize ----------
t0 = time.time()
if not os.path.isdir(LC):
    sh(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp {LC}")
sh(f"{sys.executable} -m pip install -q {LC}/gguf-py sentencepiece")
if not os.path.exists(f"{LC}/build/bin/llama-quantize"):
    sh(f"cmake -S {LC} -B {LC}/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release")
    sh(f"cmake --build {LC}/build --target llama-quantize llama-bench llama-server -j {NCPU}")
print(f"llama.cpp ready ({time.time() - t0:.0f}s)")

if not os.path.exists(F16):
    for attempt in range(4):              # install any missing python module the converter asks for, then retry
        r = sh(f"{sys.executable} {LC}/convert_hf_to_gguf.py {MERGED} --outtype f16 --outfile {F16}", check=False)
        if r.returncode == 0: break
        m = re.search(r"No module named '([\w\.]+)'", r.stderr)
        if not m: print(r.stderr[-4000:]); raise RuntimeError("GGUF conversion failed")
        sh(f"{sys.executable} -m pip install -q {m.group(1).split('.')[0].replace('_', '-')}")
    else:
        raise RuntimeError("GGUF conversion failed after installing dependencies")
shutil.rmtree(MERGED, ignore_errors=True)          # free 8 GB
print(f"[2/4] f16 GGUF written ({os.path.getsize(F16) / 1e9:.2f} GB)")

FINAL = {}
for q in QUANTS:
    path = f"{GG}/ducktalk-qwen3-4b-{q}.gguf"
    if not os.path.exists(path):
        sh(f"{LC}/build/bin/llama-quantize {F16} {path} {q} {NCPU}")
    FINAL[q] = path
    print(f"      {q}: {path} ({os.path.getsize(path) / 1e9:.2f} GB)")
os.remove(F16)

# ---------- 3) CPU speed ----------
bench = {}
for q, path in FINAL.items():
    r = sh(f"{LC}/build/bin/llama-bench -m {path} -p 512 -n 64 -t {NCPU} -o json")
    rows = json.loads(r.stdout)
    for row in rows:
        kind = "prompt" if row.get("n_prompt", 0) > 0 else "generation"
        bench.setdefault(q, {})[kind] = round(row["avg_ts"], 1)
    print(f"[3/4] {q} on {NCPU} CPU threads (no GPU): prompt {bench[q].get('prompt')} tok/s · "
          f"generation {bench[q].get('generation')} tok/s")
json.dump(dict(cpu_threads=NCPU, bench=bench, files={q: os.path.basename(p) for q, p in FINAL.items()}),
          open(f"{OUT}/results/gguf_bench.json", "w"), indent=2)

# ---------- 4) accuracy of the quantized model (CPU) ----------
if RUN_GGUF_EVAL:
    sys.path.insert(0, OUT)
    import importlib, ducktalk_eval as E
    importlib.reload(E)
    for q, path in FINAL.items():
        port = 8089
        srv = subprocess.Popen([f"{LC}/build/bin/llama-server", "-m", path, "--port", str(port), "-c", "4096",
                                "-t", str(NCPU), "--jinja", "--temp", "0"],
                               stdout=open("/tmp/llama-server.log", "w"), stderr=subprocess.STDOUT)
        for _ in range(120):                      # wait for the model to load
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
            except Exception: time.sleep(2)
        try:
            print(f"[4/4] scoring {q} on the 38 hand-written questions (CPU)...", flush=True)
            E.evaluate(E.openai_generate_fn(f"http://127.0.0.1:{port}"), [f"{OUT}/data/test_handwritten.jsonl"],
                       f"{OUT}/results", f"gguf_{q.lower()}", batch_size=4)
        finally:
            srv.terminate(); srv.wait()

print("\nDONE. Download this folder now:", GG)
for q, p in FINAL.items(): print("  ", p)
