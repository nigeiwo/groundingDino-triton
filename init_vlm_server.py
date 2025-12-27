import logging
import subprocess
import os
from utils.logger import log_msg


VLM_SERVER_LOG = "vlm-server.log"
RUN_TRITON_SERVER_CMD = f"nohup tritonserver --model-repository=arg0 --disable-auto-complete-config --grpc-port=8007 --http-port=8005 --metrics-port=8009 > {VLM_SERVER_LOG} 2>&1 &"
CHECK_TRITON_SERVER_CMD = f"tail -n 3 {VLM_SERVER_LOG} | grep 'arg0'"
SERVER_PROCESS_CMD = "ps -ef | grep triton"

# 可配置路径
TENSORRT_DIR = "/home/xxx/TensorRT-8.6.1.6"  # 根据实际环境调整
CUDA_HOME = "/home/xxx/gd_triton/gd_triton/cuda_dir"
ONNX_PATH = "/home/xxx/gd_triton/gd_triton/onnx_path/grounded.onnx"
TRT_ENGINE_PATH = "./triton_server_config/grounding_dino_swint_ogc/1/model.plan"

env = os.environ.copy()
env["LD_LIBRARY_PATH"] = f"{CUDA_HOME}/lib64:{TENSORRT_DIR}/lib:" + env.get("LD_LIBRARY_PATH", "")

def kill_triton_server(logger):
    log_msg("Kill vim triton server process...", logger)
    ret = runCmd(SERVER_PROCESS_CMD)
    if ret.stdout != "":
        os.system("kill -9 $(ps -ef | grep 'tritonserver' | grep -v grep | awk '{print $2}')")
    if os.path.exists(VLM_SERVER_LOG):
        os.remove(VLM_SERVER_LOG)
    return True


def check_triton_server(logger):
    ret = runCmd(SERVER_PROCESS_CMD)
    if ret.stdout != "" and os.path.exists(VLM_SERVER_LOG):
        cmd_success = CHECK_TRITON_SERVER_CMD.replace("arg0", "0.0.0.0:8007")
        res_success = runCmd(cmd_success)
        if res_success.stdout != "":
            log_msg("Triton server is running: " + res_success.stdout, logger)
            return True
    log_msg("Triton server is not running", logger)
    return False


def runCmd(command):
    ret = subprocess.run(
        command,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        timeout=180
    )
    return ret


def convert_onnx_to_trt_if_needed(logger=None):
    trt_dir = os.path.dirname(TRT_ENGINE_PATH)
    os.makedirs(trt_dir, exist_ok=True)

    if os.path.exists(TRT_ENGINE_PATH):
        log_msg(f"TRT engine already exists at {TRT_ENGINE_PATH}, skipping conversion.", logger)
        return True

    log_msg(f"TRT engine not found. Converting ONNX model from {ONNX_PATH} to {TRT_ENGINE_PATH}...", logger)

    # 假设你的 TensorRT 根目录是 ./TensorRT-8.6.1.6（相对于当前工作目录）
    TENSORRT_ROOT = os.path.abspath(TENSORRT_DIR)
    TENSORRT_BIN = os.path.join(TENSORRT_ROOT, "bin")
    TENSORRT_LIB = os.path.join(TENSORRT_ROOT, "lib")

    # 构建命令：先设置 LD_LIBRARY_PATH，再运行 trtexec
    trtexec_cmd = (
        f"cd {TENSORRT_BIN} && ./trtexec "
        f"--onnx={os.path.abspath(ONNX_PATH)} "
        f"--saveEngine={os.path.abspath(TRT_ENGINE_PATH)} "
        f"--minShapes=img:1x3x800x1200,input_ids:1x1,attention_mask:1x1,position_ids:1x1,token_type_ids:1x1,text_token_mask:1x1x1 "
        f"--optShapes=img:1x3x800x1200,input_ids:1x6,attention_mask:1x6,position_ids:1x6,token_type_ids:1x6,text_token_mask:1x6x6 "
        f"--maxShapes=img:1x3x800x1200,input_ids:1x25,attention_mask:1x25,position_ids:1x25,token_type_ids:1x25,text_token_mask:1x25x25"
    )

    log_msg(f"Running command: {trtexec_cmd}", logger)
    result = subprocess.run(
        trtexec_cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        env=env,
        timeout=600
    )

    if result.returncode != 0:
        error_msg = f"Failed to convert ONNX to TRT:\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}"
        log_msg(error_msg, logger, level=logging.ERROR)
        return False
    else:
        log_msg("ONNX to TRT conversion succeeded.", logger)
        return True

def start_vlm_server(logger=None):
    # Step 1: Convert ONNX to TRT if needed
    if not convert_onnx_to_trt_if_needed(logger):
        log_msg("Failed to prepare TRT model. Aborting server start.", logger, level=logging.ERROR)
        return False

    # Step 2: Start Triton server
    start_cmd = RUN_TRITON_SERVER_CMD.replace("arg0", "./triton_server_config")
    runCmd(start_cmd)

    # Wait for server to start or fail
    while True:
        cmd_check = CHECK_TRITON_SERVER_CMD.replace("arg0", "error")
        res_error = runCmd(cmd_check)
        if res_error.stdout != "":
            log_msg("Failed to start triton server: " + res_error.stdout, logger, logging.ERROR)
            return False
        cmd_success = CHECK_TRITON_SERVER_CMD.replace("arg0", "0.0.0.0:8007")
        res_success = runCmd(cmd_success)
        if res_success.stdout != "":
            log_msg("Succeeded to start triton server: " + res_success.stdout, logger)
            return True


if __name__ == "__main__":
    start_vlm_server()