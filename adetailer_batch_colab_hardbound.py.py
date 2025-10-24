# /content/adetailer_batch_colab_hardbound.py
# Без GUI. Жёсткая привязка к 4tyzap/city96 репозиториям. Все HF-операции выполняются С ВАШИМ ТОКЕНОМ.
# Примечание: формы #@param не поддерживают динамические radio/checkbox → эмулируем текстовыми списками.

# ============================ ФОРМЫ ============================

#@title 🔐 Авторизация HF
HF_TOKEN = ""  #@param {type:"string"}

#@title ⚙️ Режим: FLUX (GGUF) или SDXL (safetensors)
MODEL_FAMILY = "FLUX"  #@param ["FLUX", "SDXL"] {type:"string"}

#@title 📥 Источник изображений (HF Dataset)
IMAGES_REPO_ID = "4tyzap/FluxUltimateBimbo"  #@param {type:"string"}
IMAGES_SUBPATH = "2025-04-14/Sora-GPT-5/2025-10-15"      #@param {type:"string"}

#@title 🧠 Выбор моделей (см. напечатанные списки ниже и введите имена)
SELECTED_CKPT_NAME = ""  #@param {type:"string"}
# Пример LoRA: "lora1.safetensors,lora2.safetensors" (можно пусто)
SELECTED_LORAS = ""  #@param {type:"string"}
# Пример YOLO: "face_yolov8n_v2.pt,hand_yolov8n.pt,person_yolov8n-seg.pt"
SELECTED_YOLO = ""  #@param {type:"string"}

#@title 🎛️ Параметры FaceDetailer (ADetailer-аналог)
FD_STEPS = 20           #@param {type:"integer"}
FD_CFG   = 5.0          #@param {type:"number"}
FD_DENOISE = 0.35       #@param {type:"number"}
FD_GUIDE_SIZE = 512     #@param {type:"integer"}
FD_MAX_SIZE   = 1024    #@param {type:"integer"}
FD_THRESHOLD  = 0.30    #@param {type:"number"}
FD_MASK_BLUR  = 8       #@param {type:"integer"}
FD_DILATE     = 4       #@param {type:"integer"}
FD_SEED       = 5654684846      #@param {type:"integer"}
FD_POSITIVE   = ""      #@param {type:"string"}
FD_NEGATIVE   = "bad hands, deformed, blurry"  #@param {type:"string"}

#@title 📤 Куда выгружать результаты (HF Dataset)
UPLOAD_REPO_ID = "4tyzap/first"  #@param {type:"string"}
UPLOAD_SUBPATH = "images/processed"  #@param {type:"string"}


# ============================ КОНСТАНТЫ (жёсткая привязка) ============================

# Модели и пути (НЕ В ФОРМАХ)
CKPT_FLUX = ("4tyzap/FluxUltimateBimbo", "CKPT/FLUX/GGUF")
CKPT_SDXL = ("4tyzap/FluxUltimateBimbo", "CKPT/Illustrious")
LORA_FLUX = ("4tyzap/FluxUltimateBimbo", "LoRA/FLUX")
LORA_SDXL = ("4tyzap/FluxUltimateBimbo", "LoRA/SDXL-Pony-Illustrious")
YOLO_REPO = ("4tyzap/FluxUltimateBimbo", "adetailer_collection")
T5_REPO   = ("city96/t5-v1_1-xxl-encoder-gguf", "")  # берём любой *.gguf
VAE_REPO  = ("4tyzap/RF", "RuinedFooocus/models/vae") # файл ae.safetensors

# ============================ УТИЛИТЫ ============================

import os, sys, json, time, shutil, subprocess, socket, pathlib, re
from typing import List, Tuple

def run(cmd, cwd=None, env=None, check=True):
    print(">", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    return proc

def pip_install(pkgs: List[str], extra: List[str] = None, index_url: str = None, check=True):
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location"]
    if index_url: cmd += ["--index-url", index_url]
    if extra: cmd += extra
    cmd += pkgs
    return run(cmd, check=check)

def ensure_dir(p: str): pathlib.Path(p).mkdir(parents=True, exist_ok=True)
def file_exists(p: str) -> bool: return pathlib.Path(p).exists()
def is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5);  return s.connect_ex(("127.0.0.1", port)) == 0
def safe_str(s: str) -> str: return re.sub(r"[^a-zA-Z0-9_.-]+", "_", s).strip("_")
def infer_cuda_index() -> str: return "https://download.pytorch.org/whl/cu121"

ROOT = "/content"
COMFY = f"{ROOT}/ComfyUI"
MODELS = f"{COMFY}/models"
INPUT_DIR = f"{COMFY}/input/batch_in"
OUTPUT_DIR = f"{COMFY}/output/batch_out"
UNET_DIR = f"{MODELS}/unet"
VAE_DIR = f"{MODELS}/vae"
CLIP_DIR = f"{MODELS}/clip"
CKPT_DIR = f"{MODELS}/checkpoints"
LORA_DIR = f"{MODELS}/loras"
ULTRA_BBOX = f"{MODELS}/ultralytics/bbox"
ULTRA_SEGM = f"{MODELS}/ultralytics/segm"
for d in [INPUT_DIR, OUTPUT_DIR, UNET_DIR, VAE_DIR, CLIP_DIR, CKPT_DIR, LORA_DIR, ULTRA_BBOX, ULTRA_SEGM]:
    ensure_dir(d)

# ============================ УСТАНОВКА БАЗЫ ============================

print("Installing base deps ...")
pip_install(["--upgrade", "pip", "wheel", "setuptools"])
# numpy<2 для onnx совместимости (Py3.12)
pip_install(["numpy<2.0,>=1.26.4"])
pip_install(["huggingface_hub>=0.24.6", "requests>=2.31.0", "tqdm>=4.66.3"])

# Torch (GPU если есть)
try:
    if "COLAB_GPU" in os.environ:
        pip_install(["torch", "torchvision", "torchaudio"], index_url=infer_cuda_index())
    else:
        pip_install(["torch", "torchvision", "torchaudio"])
except Exception as e:
    print("Torch GPU install failed, falling back to CPU:", e)
    pip_install(["torch", "torchvision", "torchaudio"])

# ============================ COMFYUI + ПАТЧ ЗАВИСИМОСТЕЙ ============================

# --- DROP-IN REPLACEMENT: безопасное клонирование + патч requirements ---

import os, sys, time, subprocess, pathlib

# если у тебя уже есть run()/file_exists(), можешь убрать эти дубли:
def run(cmd, cwd=None, env=None, check=True):
    print(">", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    return proc

def file_exists(p: str) -> bool:
    return pathlib.Path(p).exists()

ROOT = "/content"
COMFY = f"{ROOT}/ComfyUI"

def clone_or_refresh(repo_url: str, dst_dir: str, retries: int = 3, delay: float = 2.0):
    """Жёстко гарантируем наличие рабочей копии ComfyUI перед чтением файлов."""
    for attempt in range(1, retries + 1):
        if not file_exists(dst_dir) or not file_exists(os.path.join(dst_dir, ".git")):
            # чистим полусломанную папку
            if file_exists(dst_dir):
                try:
                    run(["rm", "-rf", dst_dir])
                except Exception:
                    pass
            try:
                run(["git", "clone", "--depth", "1", repo_url, dst_dir])
            except Exception as e:
                print(f"clone failed (try {attempt}/{retries}): {e}")
                time.sleep(delay)
                continue
        else:
            # уже есть repo: попытка обновить на свежий depth=1
            try:
                run(["git", "fetch", "--depth", "1"], cwd=dst_dir)
                run(["git", "reset", "--hard", "FETCH_HEAD"], cwd=dst_dir)
            except Exception as e:
                print(f"refresh failed (try {attempt}/{retries}): {e}")
                # если не удалось — попробуем заново клонировать
                try:
                    run(["rm", "-rf", dst_dir])
                except Exception:
                    pass
                time.sleep(delay)
                continue
        # проверка requirements.txt
        req_path = os.path.join(dst_dir, "requirements.txt")
        if os.path.isfile(req_path):
            return req_path
        # иначе повторить заново
        print(f"requirements.txt not found after clone/refresh (try {attempt}/{retries}), retrying ...")
        try:
            run(["rm", "-rf", dst_dir])
        except Exception:
            pass
        time.sleep(delay)
    raise RuntimeError("Не удалось подготовить ComfyUI (нет requirements.txt после нескольких попыток).")

# 1) Клонируем/обновляем ComfyUI и гарантируем наличие requirements.txt
req_path = clone_or_refresh("https://github.com/comfyanonymous/ComfyUI", COMFY)

# 2) Патчим requirements под Colab
patched = os.path.join(COMFY, "requirements_colab.txt")
with open(req_path, "r") as f:
    lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

filtered = []
for ln in lines:
    l = ln.lower()
    if l.startswith("torch") or "xformers" in l:
        continue  # torch/xformers ставим отдельно
    if l.startswith("onnxruntime"):
        filtered.append("onnxruntime==1.18.1");  continue
    if l.startswith("onnx"):
        filtered.append("onnx==1.16.0");         continue
    if l.startswith("numpy"):
        filtered.append("numpy<2.0,>=1.26.4");   continue
    filtered.append(ln)

with open(patched, "w") as f:
    f.write("\n".join(filtered) + "\n")

# 3) Устанавливаем пропатченные зависимости с предпочтением бинарников
env = os.environ.copy()
env["PIP_PREFER_BINARY"] = "1"
# сначала без deps, потом с deps — так быстрее и стабильнее
run([sys.executable, "-m", "pip", "install", "-r", patched, "--no-deps"], env=env)
run([sys.executable, "-m", "pip", "install", "-r", patched], env=env)


# ============================ CUSTOM NODES ============================

CUSTOM_NODES = f"{COMFY}/custom_nodes"; ensure_dir(CUSTOM_NODES)

IMPACT = f"{CUSTOM_NODES}/ComfyUI-Impact-Pack"
if not file_exists(IMPACT):
    run(["git", "clone", "--depth", "1", "https://github.com/ltdrdata/ComfyUI-Impact-Pack", IMPACT])
run([sys.executable, "-m", "pip", "install", "-r", f"{IMPACT}/requirements.txt"])

IMP_SUB = f"{CUSTOM_NODES}/ComfyUI-Impact-Subpack"
if not file_exists(IMP_SUB):
    run(["git", "clone", "--depth", "1", "https://github.com/ltdrdata/ComfyUI-Impact-Subpack", IMP_SUB])
run([sys.executable, "-m", "pip", "install", "-r", f"{IMP_SUB}/requirements.txt"])

GGUF_NODE = f"{CUSTOM_NODES}/ComfyUI-GGUF"
if not file_exists(GGUF_NODE):
    run(["git", "clone", "--depth", "1", "https://github.com/city96/ComfyUI-GGUF", GGUF_NODE])
run([sys.executable, "-m", "pip", "install", "-r", f"{GGUF_NODE}/requirements.txt"])
run([sys.executable, "-m", "pip", "install", "--upgrade", "gguf"])

# Указать пути для ultralytics
USER_DIR = f"{COMFY}/user"; ensure_dir(USER_DIR)
with open(f"{USER_DIR}/extra_model_paths.yaml", "w") as f:
    f.write(f"ultralytics: {MODELS}/ultralytics\nultralytics_bbox: {ULTRA_BBOX}\nultralytics_segm: {ULTRA_SEGM}\n")

# ============================ HF АВТОРИЗАЦИЯ ============================

from huggingface_hub import HfApi, snapshot_download, login
assert HF_TOKEN.strip(), "HF_TOKEN пуст. Укажите токен."
login(token=HF_TOKEN, add_to_git_credential=False)
api = HfApi(token=HF_TOKEN)

# robust: auto-detect repo_type (model/dataset) with fallback
try:
    from huggingface_hub.errors import RepositoryNotFoundError
except Exception:
    try:
        from huggingface_hub.utils import RepositoryNotFoundError  # backward compat
    except Exception:
        RepositoryNotFoundError = Exception  # last-resort fallback

def snapshot_dl(repo_id: str, subpath: str, allow_patterns: List[str], repo_type: str | None = "model") -> str:
    allow_patterns = [(p if not subpath else f"{subpath.rstrip('/')}/{p}") for p in allow_patterns]

    def _attempt(rt: str) -> str:
        return snapshot_download(
            repo_id=repo_id,
            repo_type=rt,
            allow_patterns=allow_patterns,
            local_dir=None,
            local_dir_use_symlinks=False,
            token=HF_TOKEN,
        )

    # If repo_type explicitly provided, try it first; on 404 switch to the other kind.
    if repo_type in ("model", "dataset"):
        try:
            return _attempt(repo_type)
        except RepositoryNotFoundError:
            alt = "dataset" if repo_type == "model" else "model"
            print(f"[snapshot_dl] '{repo_id}' not found as {repo_type}, retrying as {alt} ...")
            return _attempt(alt)

    # Auto-detect when repo_type is None
    try:
        return _attempt("model")
    except RepositoryNotFoundError:
        return _attempt("dataset")

def list_files(repo_id: str, subpath: str, patterns: List[str], repo_type: str | None = "model") -> List[str]:
    cache = snapshot_dl(repo_id, subpath, patterns, repo_type=repo_type)
    out: List[str] = []
    for root, _, files in os.walk(cache):
        for n in files:
            out.append(n)
    return sorted(set(out), key=str.lower)

def copy_matching(src_root: str, patterns: List[str], dst_dir: str):
    import fnmatch
    for root, _, files in os.walk(src_root):
        for name in files:
            rel = os.path.relpath(os.path.join(root, name), src_root)
            if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(name, pat) for pat in patterns):
                src = os.path.join(root, name); dst = os.path.join(dst_dir, os.path.basename(name))
                if not file_exists(dst):
                    shutil.copy2(src, dst)

# ============================ СКАЧКА МОДЕЛЕЙ ПО ЖЁСТКИМ ПУТЯМ ============================

if MODEL_FAMILY == "FLUX":
    ckpt_repo, ckpt_sub = CKPT_FLUX
    lora_repo, lora_sub = LORA_FLUX
    ckpt_patterns = ["**/*.gguf"]
else:
    ckpt_repo, ckpt_sub = CKPT_SDXL
    lora_repo, lora_sub = LORA_SDXL
    ckpt_patterns = ["**/*.safetensors"]

print("\n== Доступные чекпоинты ==")
CKPTS = list_files(ckpt_repo, ckpt_sub, ckpt_patterns, repo_type="model")
for i, n in enumerate(CKPTS, 1): print(f"{i:>2}. {n}")

print("\n== Доступные LoRA ==")
LORAS = list_files(lora_repo, lora_sub, ["**/*.safetensors"], repo_type="model")
for i, n in enumerate(LORAS, 1): print(f"{i:>2}. {n}")

print("\n== Доступные YOLO (adetailer_collection) ==")
YOLOS = list_files(YOLO_REPO[0], YOLO_REPO[1], ["**/*.pt"], repo_type="model")
for i, n in enumerate(YOLOS, 1): print(f"{i:>2}. {n}")

# Раскладка
print("\n== Загрузка и раскладка моделей ==")
ckpt_cache = snapshot_dl(ckpt_repo, ckpt_sub, ckpt_patterns, repo_type="model")
if MODEL_FAMILY == "FLUX":
    copy_matching(ckpt_cache, ["*.gguf"], UNET_DIR)
else:
    copy_matching(ckpt_cache, ["*.safetensors"], CKPT_DIR)

lora_cache = snapshot_dl(lora_repo, lora_sub, ["**/*.safetensors"], repo_type="model")
copy_matching(lora_cache, ["*.safetensors"], LORA_DIR)

yolo_cache = snapshot_dl(YOLO_REPO[0], YOLO_REPO[1], ["**/*.pt"], repo_type="model")
for root, _, files in os.walk(yolo_cache):
    for name in files:
        if not name.endswith(".pt"): continue
        dst_dir = ULTRA_SEGM if ("seg" in name.lower()) else ULTRA_BBOX
        src = os.path.join(root, name); dst = os.path.join(dst_dir, name)
        if not file_exists(dst): shutil.copy2(src, dst)

t5_cache = snapshot_dl(T5_REPO[0], T5_REPO[1], ["**/*.gguf"], repo_type="model")
copy_matching(t5_cache, ["*.gguf"], CLIP_DIR)
vae_cache = snapshot_dl(VAE_REPO[0], VAE_REPO[1], ["ae.safetensors"], repo_type="model")
copy_matching(vae_cache, ["ae.safetensors"], VAE_DIR)

# ============================ СКАЧКА ИЗОБРАЖЕНИЙ ============================

print("\n== Скачивание входных изображений ==")
try:
    img_cache = snapshot_dl(
        IMAGES_REPO_ID,
        IMAGES_SUBPATH,
        ["**/*.png","**/*.jpg","**/*.jpeg","**/*.webp","**/*.bmp"],
        repo_type="dataset",  # ожидаем датасет
    )
except RepositoryNotFoundError:
    # если пользователь по ошибке указал model-репо, попробуем как model (не падаем)
    print(f"[images] '{IMAGES_REPO_ID}' не найден как dataset, пробуем как model ...")
    img_cache = snapshot_dl(
        IMAGES_REPO_ID,
        IMAGES_SUBPATH,
        ["**/*.png","**/*.jpg","**/*.jpeg","**/*.webp","**/*.bmp"],
        repo_type="model",
    )
copy_matching(img_cache, ["*.png","*.jpg","*.jpeg","*.webp","*.bmp"], INPUT_DIR)

# ============================ ВАЛИДАЦИЯ ВЫБОРА ============================

def require_nonempty(name, value, choices=None):
    if not value.strip():
        raise RuntimeError(f"Поле '{name}' пусто.")
    if choices is not None and value not in choices:
        raise RuntimeError(f"Поле '{name}'='{value}' не найдено в списке.")

if not SELECTED_CKPT_NAME.strip():
    SELECTED_CKPT_NAME = CKPTS[0] if CKPTS else ""
require_nonempty("SELECTED_CKPT_NAME", SELECTED_CKPT_NAME, choices=set(CKPTS))

selected_loras = [x.strip() for x in re.split(r"[;,]", SELECTED_LORAS) if x.strip()]
for l in selected_loras:
    if l not in LORAS: raise RuntimeError(f"LoRA '{l}' не найдена.")

selected_yolos = [x.strip() for x in re.split(r"[;,]", SELECTED_YOLO) if x.strip()]
if not selected_yolos: raise RuntimeError("Нужно выбрать минимум одну YOLO модель.")
for y in selected_yolos:
    if y not in YOLOS: raise RuntimeError(f"YOLO '{y}' не найдена.")

print(f"\n✔ Используем чекпоинт: {SELECTED_CKPT_NAME}")
print(f"✔ LoRA: {selected_loras if selected_loras else '—'}")
print(f"✔ YOLO: {selected_yolos}")

# ============================ ЗАПУСК COMFYUI ============================

def start_comfy():
    if is_port_open(8188):
        print("ComfyUI уже запущен на :8188"); return
    print("Стартуем ComfyUI (headless) ...")
    cmd = [sys.executable, "main.py", "--listen", "0.0.0.0", "--port", "8188", "--disable-cuda-malloc"]
    subprocess.Popen(cmd, cwd=COMFY, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for _ in range(120):
        if is_port_open(8188): return
        time.sleep(1)
    raise RuntimeError("ComfyUI не стартовал.")
start_comfy()

# ============================ API HELPERS ============================

import urllib.request
CLIENT_ID = "colab-batch-runner"

def queue_prompt(prompt: dict) -> str:
    payload = {"prompt": prompt, "client_id": CLIENT_ID}
    req = urllib.request.Request("http://127.0.0.1:8188/prompt", data=json.dumps(payload).encode("utf-8"),
                                 headers={'Content-Type':'application/json'})
    return json.loads(urllib.request.urlopen(req).read())["prompt_id"]

def get_history(pid: str) -> dict:
    return json.loads(urllib.request.urlopen(f"http://127.0.0.1:8188/history/{pid}").read())

# ============================ WORKFLOW ============================

def build_workflow_api(image_filename: str, detector_file: str) -> dict:
    # Почему так: классы нод именуем консервативно; FLUX через GGUF-лоадеры плагина, SDXL — стандартный loader.
    nid = 1
    def N(): nonlocal nid; nid += 1; return str(nid)
    nodes = {}

    # LoadImage
    id_load = N()
    nodes[id_load] = {"class_type":"LoadImage","inputs":{"image": image_filename}}

    # Модель
    if MODEL_FAMILY == "SDXL":
        id_ckpt = N()
        nodes[id_ckpt] = {"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name": SELECTED_CKPT_NAME}}
        current_model = [id_ckpt, 0]
        current_clip  = [id_ckpt, 1]
    else:
        id_unet = N()
        nodes[id_unet] = {"class_type":"UnetLoaderGGUF","inputs":{"gguf_name": SELECTED_CKPT_NAME}}
        current_model = [id_unet, 0]
        t5_files = [f for f in os.listdir(CLIP_DIR) if f.endswith(".gguf")]
        if not t5_files:
            raise RuntimeError("Нет T5 *.gguf (ожидался из city96/t5-v1_1-xxl-encoder-gguf).")
        id_clip = N()
        nodes[id_clip] = {"class_type":"CLIPLoaderGGUF","inputs":{"clip_name": t5_files[0], "type":"pixart"}}
        current_clip = [id_clip, 0]

    # VAE общий
    id_vae = N()
    nodes[id_vae] = {"class_type":"VAELoader","inputs":{"vae_name": "ae.safetensors"}}
    current_vae = [id_vae, 0]

    # LoRA chain
    for lora_name in [x for x in selected_loras]:
        id_lora = N()
        nodes[id_lora] = {"class_type":"LoraLoader","inputs":{
            "model": current_model, "clip": current_clip,
            "lora_name": lora_name, "strength_model": 1.0, "strength_clip": 1.0
        }}
        current_model = [id_lora, 0]; current_clip = [id_lora, 1]

    # Detector
    det_prefix = "segm" if ("seg" in detector_file.lower()) else "bbox"
    id_det = N()
    nodes[id_det] = {"class_type":"UltralyticsDetectorProvider","inputs":{"model_name": f"{det_prefix}/{detector_file}"}}

    # FaceDetailer
    id_fd = N()
    nodes[id_fd] = {"class_type":"FaceDetailer","inputs":{
        "image": [id_load, 0],
        "model": current_model,
        "clip":  current_clip,
        "vae":   current_vae,
        "positive": FD_POSITIVE,
        "negative": FD_NEGATIVE,
        "guide_size": FD_GUIDE_SIZE,
        "max_size":   FD_MAX_SIZE,
        "seed": FD_SEED,
        "steps": FD_STEPS,
        "cfg":   FD_CFG,
        "denoise": FD_DENOISE,
        "sampler_name": "euler",
        "scheduler": "normal",
        "bbox_threshold": FD_THRESHOLD,
        "mask_blur": FD_MASK_BLUR,
        "dilate_erode": FD_DILATE,
        "detector": [id_det, 0]
    }}

    # SaveImage
    id_save = N()
    nodes[id_save] = {"class_type":"SaveImage","inputs":{
        "images":[id_fd, 0],
        "filename_prefix": f"adetailer_{safe_str(detector_file)}"
    }}
    return nodes

# ============================ БАТЧ-ПРОГОН ============================

images = sorted([f for f in os.listdir(INPUT_DIR) if re.search(r"\.(png|jpe?g|webp|bmp)$", f, re.I)])
if not images: raise RuntimeError("Нет входных изображений в ComfyUI/input/batch_in")

print(f"\n== Найдено изображений: {len(images)} ==")
selected_loras = [x.strip() for x in re.split(r"[;,]", SELECTED_LORAS) if x.strip()]
selected_yolos = [x.strip() for x in re.split(r"[;,]", SELECTED_YOLO) if x.strip()]

for idx, img in enumerate(images, 1):
    print(f"[{idx}/{len(images)}] {img}")
    current_file = img
    for det in selected_yolos:
        prompt = build_workflow_api(current_file, det)
        pid = queue_prompt(prompt)
        # Ждём выполнения
        for _ in range(600):
            hist = get_history(pid)
            if pid in hist and hist[pid].get("outputs"): break
            time.sleep(1)
        # Берём последний сохранённый PNG
        out_dir = f"{COMFY}/output"
        newest = None; newest_t = -1
        for f in os.listdir(out_dir):
            if f.lower().startswith("adetailer_") and f.lower().endswith(".png"):
                t = os.path.getmtime(os.path.join(out_dir, f))
                if t > newest_t: newest_t, newest = t, f
        if newest:
            tmp_name = f"tmp_{safe_str(pathlib.Path(current_file).stem)}_{safe_str(det)}.png"
            shutil.copy2(os.path.join(out_dir, newest), os.path.join(INPUT_DIR, tmp_name))
            current_file = tmp_name
    final_src = os.path.join(INPUT_DIR, current_file)
    final_dst = os.path.join(OUTPUT_DIR, f"{pathlib.Path(img).stem}_adetailer.png")
    shutil.copy2(final_src, final_dst)

print("\n== Выгрузка результатов на HF ==")
api.upload_folder(
    repo_id=UPLOAD_REPO_ID,
    folder_path=OUTPUT_DIR,
    path_in_repo=UPLOAD_SUBPATH,
    repo_type="dataset",
    commit_message="Upload processed images (ComfyUI FaceDetailer batch, headless)"
)
print("\n✅ Готово. Загружено в:", f"{UPLOAD_REPO_ID}/{UPLOAD_SUBPATH}")
