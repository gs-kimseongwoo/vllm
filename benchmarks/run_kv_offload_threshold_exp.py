import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

import wandb

# =========================
# Experiment config
# =========================

REPO_DIR = Path("/home/hyomin3/workspace/gpu-vllm")
MODEL = "Qwen/Qwen2-1.5B-Instruct"

GPU_ID = "3"
HOST = "127.0.0.1"
PORT = 4682

PREFIX_REPETITION_PREFIX_LEN = 512
PREFIX_REPETITION_SUFFIX_LEN = 128
PREFIX_REPETITION_NUM_PREFIXES = 5
PREFIX_REPETITION_OUTPUT_LEN = 1
NUM_PROMPTS = 100
MAX_TOKENS_LIST = [1]
REQUEST_RATES = [1.5, 2, 4]
THRESHOLDS = [2,5,8]

CPU_BYTES_TO_USE = 8 * 1024 * 1024 * 1024  # 8 GiB

DATASET_PATH = REPO_DIR / "datasets" / "ShareGPT_V3_unfiltered_cleaned_split.json"
RESULT_DIR = Path("/home/hyomin3/workspace/results/sharegpt_threshold")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

WANDB_PROJECT = "vllm-kv-offload-threshold"
WANDB_RUN_NAME = "sharegpt-qwen2-1p5b-reqrate-threshold-debug1"


def safe_name(value) -> str:
    return str(value).replace(".", "p")


def wait_for_server(timeout_sec: int = 1800) -> None:
    url = f"http://{HOST}:{PORT}/v1/models"
    start = time.time()

    while time.time() - start < timeout_sec:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                body = response.read().decode("utf-8")
                if response.status == 200 and MODEL in body:
                    print("[INFO] vLLM server is ready.", flush=True)
                    return
        except Exception:
            pass

        time.sleep(5)

    raise TimeoutError("vLLM server did not become ready in time.")


def make_kv_config(threshold: int) -> dict:
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": CPU_BYTES_TO_USE,
            "store_threshold": threshold,
        },
    }


def start_vllm_server(threshold: int, max_tokens: int, request_rate: float) -> subprocess.Popen:
    cmd = [
        "vllm",
        "serve",
        MODEL,
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "float16",
        "--enable-prefix-caching",
        "--block-size",
        "32",
        "--num-gpu-blocks-override",
        "128",
        "--max-model-len",
        "4096",
        "--port",
        str(PORT),
        "--gpu-memory-utilization",
        "0.9",
        "--kv-transfer-config",
        json.dumps(make_kv_config(threshold)),
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU_ID
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    log_path = (
        RESULT_DIR
        / f"server_maxtok_{max_tokens}_reqrate_{safe_name(request_rate)}_threshold_{threshold}.log"
    )
    log_file = open(log_path, "w")

    print(
        f"\n[INFO] Starting vLLM server: "
        f"max_tokens={max_tokens}, request_rate={request_rate}, threshold={threshold}",
        flush=True,
    )
    print(f"[INFO] Server log: {log_path}", flush=True)
    print("[CMD]", " ".join(cmd), flush=True)

    return subprocess.Popen(
        cmd,
        cwd=str(REPO_DIR),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )


def stop_vllm_server(proc: subprocess.Popen) -> None:
    print("[INFO] Stopping vLLM server...", flush=True)

    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=30)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def run_benchmark(threshold: int, max_tokens: int, request_rate: float) -> Path:
    result_file = (
        RESULT_DIR
        / f"prefix_repetition_qwen2_1p5b_prompts_{NUM_PROMPTS}"
          f"_prefix_{PREFIX_REPETITION_PREFIX_LEN}"
          f"_suffix_{PREFIX_REPETITION_SUFFIX_LEN}"
          f"_num_prefixes_{PREFIX_REPETITION_NUM_PREFIXES}"
          f"_reqrate_{safe_name(request_rate)}"
          f"_threshold_{threshold}.json"   )

    cmd = [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai-chat",
        "--base-url",
        f"http://{HOST}:{PORT}",
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        MODEL,
        "--dataset-name",
        "prefix_repetition",
        "--num-prompts",
        str(NUM_PROMPTS),
        "--prefix-repetition-prefix-len",
        str(PREFIX_REPETITION_PREFIX_LEN),
        "--prefix-repetition-suffix-len",
        str(PREFIX_REPETITION_SUFFIX_LEN),
        "--prefix-repetition-num-prefixes",
        str(PREFIX_REPETITION_NUM_PREFIXES),
        "--prefix-repetition-output-len",
        str(PREFIX_REPETITION_OUTPUT_LEN),
        "--ignore-eos",
        "--temperature",
        "0",
        "--max-concurrency",
        "1",
        "--request-rate",
        str(request_rate),
        "--save-result",
        "--save-detailed",
        "--result-filename",
        str(result_file),
    ]

    print(
        f"[INFO] Running benchmark: "
        f"max_tokens={max_tokens}, request_rate={request_rate}, threshold={threshold}",
        flush=True,
    )
    print(f"[INFO] Result file: {result_file}", flush=True)
    print("[CMD]", " ".join(cmd), flush=True)

    subprocess.run(cmd, cwd=str(REPO_DIR), check=True)
    return result_file


def get_metric(data: dict, *keys):
    for key in keys:
        if key in data:
            return data[key]
    return None


def log_result_to_wandb(
    run,
    threshold: int,
    max_tokens: int,
    request_rate: float,
    result_file: Path,
) -> None:
    data = json.loads(result_file.read_text())

    mean_ttft_ms = get_metric(data, "mean_ttft_ms")
    request_throughput = get_metric(data, "request_throughput")
    failed_requests = get_metric(data, "failed_requests")

    run.log({
        "request_rate": request_rate,
        f"mean_ttft_ms/threshold_{threshold}": mean_ttft_ms,
        f"request_throughput/threshold_{threshold}": request_throughput,
        f"failed_requests/threshold_{threshold}": failed_requests,
        "max_tokens": max_tokens,
    })

    print(
        f"[W&B] Logged: request_rate={request_rate}, "
        f"threshold={threshold}, mean_ttft_ms={mean_ttft_ms}",
        flush=True,
    )


def main() -> None:


    run = wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "model": MODEL,
            "dataset": "prefix_repetition",
            "prefix_repetition_prefix_len": PREFIX_REPETITION_PREFIX_LEN,
            "prefix_repetition_suffix_len": PREFIX_REPETITION_SUFFIX_LEN,
            "prefix_repetition_num_prefixes": PREFIX_REPETITION_NUM_PREFIXES,
            "prefix_repetition_output_len": PREFIX_REPETITION_OUTPUT_LEN,
            "gpu_id": GPU_ID,
            "port": PORT,
            "num_prompts": NUM_PROMPTS,
            "max_tokens_list": MAX_TOKENS_LIST,
            "request_rates": REQUEST_RATES,
            "thresholds": THRESHOLDS,
            "max_concurrency": 1,
            "cpu_bytes_to_use": CPU_BYTES_TO_USE,
            "cpu_bytes_to_use_gib": CPU_BYTES_TO_USE / (1024 ** 3),
            "prefix_caching": True,
            "block_size": 32,
            "num_gpu_blocks_override": 32,
            "max_model_len": 4096,
            "gpu_memory_utilization": 0.9,
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "result_dir": str(RESULT_DIR),
        },
    )
    run.define_metric("request_rate")
    run.define_metric("mean_ttft_ms/*", step_metric="request_rate")
    run.define_metric("request_throughput/*", step_metric="request_rate")
    run.define_metric("failed_requests/*", step_metric="request_rate")
    step = 0

    try:
        for max_tokens in MAX_TOKENS_LIST:
            for request_rate in REQUEST_RATES:
                for threshold in THRESHOLDS:
                    step += 1
                    proc = start_vllm_server(threshold, max_tokens, request_rate)

                    try:
                        wait_for_server()
                        result_file = run_benchmark(threshold, max_tokens, request_rate)
                        log_result_to_wandb(
                            run=run,
                            threshold=threshold,
                            max_tokens=max_tokens,
                            request_rate=request_rate,
                            result_file=result_file,
                        )
                    finally:
                        stop_vllm_server(proc)
                        time.sleep(10)

        print("\n[DONE] All experiments finished.", flush=True)

    finally:
        run.finish()


if __name__ == "__main__":
    main()
