import time
import multiprocessing
from multiprocessing import shared_memory, Value, Condition, Array
import os
import sys
import ctypes
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import gc
import numpy as np
import argparse

# --- NVTX SETUP ---
try:
    import nvtx
    NVTX_AVAILABLE = True
except ImportError:
    NVTX_AVAILABLE = False
    # print("[System] nvtx not found. Proceeding with file logging only.")

class NvtxAnnotate:
    def __init__(self, message, color="green"):
        self.message = message
        self.color = color
    def __enter__(self):
        if NVTX_AVAILABLE:
            self.range = nvtx.start_range(message=self.message, color=self.color)
    def __exit__(self, exc_type, exc_value, traceback):
        if NVTX_AVAILABLE:
            nvtx.end_range(self.range)

# --- LIBRARY STUBS ---
BUILD_LIB_PATH = "/home/hpf/projects/mujoco/mujoco/build/lib"
if os.path.exists(BUILD_LIB_PATH):
    sys.path.append(BUILD_LIB_PATH)

try:
    import mjb
except ImportError:
    class mjb_stub:
        class BatchRendererConfig: pass
        class BatchRenderer:
            def __init__(self, *args): pass
            def render_from_shm(self, *args): time.sleep(0.005)
            def get_image(self, *args): time.sleep(0.0005)
    mjb = mjb_stub()

import robosuite
from robosuite.utils.binding_utils_mjb import get_render_packet_dtype

# --- CONSTANTS DEFINITIONS (Defaults) ---
BUF_FREE    = 0
BUF_WRITING = 1
BUF_READY   = 2
BUF_READING = 3

# --- LOGGING ---
class EventLogger:
    def __init__(self, filename, lock):
        self.filename = filename
        self.lock = lock
        # Only initialize file in the first process that creates it, 
        # but here we rely on Main to create it first.
        pass

    def init_file(self):
        with self.lock:
            with open(self.filename, 'w') as f:
                f.write("process,event,start_time,end_time,step,buffer_id\n")

    def log(self, process_name, event_name, start, end, step=-1, buffer_id=-1):
        if self.lock:
            with self.lock:
                with open(self.filename, 'a') as f:
                    f.write(f"{process_name},{event_name},{start:.9f},{end:.9f},{step},{buffer_id}\n")

# --- CPU AFFINITY ---
def allocate_worker_cores(env_id, total_workers, start_core, end_core):
    available_cores = end_core - start_core + 1
    if available_cores <= 0: 
        return set()

    # 因为 MuJoCo step 是单核逻辑，强制每个 Worker 只用 1 个逻辑核
    # 这样可以最大程度利用 L1/L2 缓存，减少内核调度开销
    cores_per_worker = 1
    # 使用 env_id 线性平铺到可用核心上
    # 比如 8 核跑 64 env，那么 env_0, env_8, env_16... 会共享第 0 个核
    # 这样分配比把前 8 个 env 全部塞进第 0, 1 核要科学得多
    assigned_core = start_core + (env_id % available_cores)
    
    return {assigned_core}

def get_mujoco_address(model_obj):
    if hasattr(model_obj, "get_model"): model_obj = model_obj.get_model()
    if hasattr(model_obj, "_model"): model_obj = model_obj._model
    if hasattr(model_obj, "_address"): return model_obj._address
    if hasattr(model_obj, "_model_ptr"):
        ptr = model_obj._model_ptr
        return int(ptr) if isinstance(ptr, int) else ctypes.cast(ptr, ctypes.c_void_p).value
    raise ValueError("Could not extract address")

# --- WORKER ---
def worker_fn(env_idx, log_lock, step_counter, 
              buffer_state, buffer_done_count, stop_flag, buffer_cond, 
              cfg):
    
    # cfg is a dictionary containing all necessary config
    total_envs = cfg['total_envs']
    frame_width = cfg['frame_width']
    frame_height = cfg['frame_height']
    shm_name = cfg['shm_name']
    num_buffers = cfg['num_buffers']
    max_geoms = cfg['max_geoms']
    log_file = cfg['log_file']
    cpu_start = cfg['worker_cpu_start']
    cpu_end = cfg['worker_cpu_end']
    cold_start = cfg['cold_start_steps']

    os.environ["OMP_NUM_THREADS"] = "1"
    
    worker_cores = allocate_worker_cores(env_idx, total_envs, cpu_start, cpu_end)
    try:
        if worker_cores:
            os.sched_setaffinity(0, worker_cores)
    except Exception:
        pass

    gc.disable()
    logger = EventLogger(log_file, log_lock)
    
    env = robosuite.make(
        env_name='TwoArmLift', robots=['UR5e','UR5e'],
        camera_names=['frontview','robot0_eye_in_hand','robot1_eye_in_hand'],
        camera_heights=frame_height, camera_widths=frame_width,
        has_offscreen_renderer=True, ignore_done=True, use_camera_obs=False,
        shared_memory_name=shm_name, env_index=env_idx,
        num_buffers=num_buffers, total_envs=total_envs, max_geoms=max_geoms
    )
    env.reset()
    low, high = env.action_spec

    local_last_step = -1

    try:
        while not stop_flag.value:
            target_step = local_last_step + 1
            target_buf_idx = target_step % num_buffers

            # 等待
            with buffer_cond:
                while True:
                    if stop_flag.value: return
                    
                    if (step_counter.value >= target_step and 
                        buffer_state[target_buf_idx] == BUF_WRITING):
                        break
                    
                    buffer_cond.wait(timeout=0.001)

            # 设置 Buffer ID
            env.sim._render_context_offscreen.set_buffer_id(target_buf_idx)

            t_phys_start = time.perf_counter()
            with NvtxAnnotate(f"[W{env_idx}] Physics", color="green"):
                action = np.random.uniform(low, high)
                env.step(action)
            t_phys_end = time.perf_counter()

            if target_step > cold_start:
                logger.log(f"Worker_{env_idx}", "Physics", t_phys_start, t_phys_end, target_step, target_buf_idx)

            # 完成任务
            with buffer_done_count.get_lock():
                buffer_done_count[target_buf_idx] += 1
                done = buffer_done_count[target_buf_idx]

            # 最后一个 Worker 唤醒 Main
            if done == total_envs:
                buffer_state[target_buf_idx] = BUF_READY
                with buffer_cond:
                    buffer_cond.notify_all()
            
            local_last_step = target_step

    finally:
        env.close()

def plot_triple_buffer_timeline_by_buffer(csv_file, output_image="timeline.png"):
    # print(f"[Analysis] Generating timeline from {csv_file}...")
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        # print(f"[Error] Could not read CSV: {e}")
        return

    if df.empty: return

    # Filter
    df = df[df['step'].between(200,230)].copy()
    df = df[~df['event'].str.contains('Wait_Render', na=False)].copy()
    if df.empty: return

    start_offset = df['start_time'].min()
    df['start_time'] -= start_offset
    df['end_time'] -= start_offset

    colors_worker = { 0: '#2ecc71', 1: '#f1c40f', 2: '#e67e22' }
    colors_main = { 0: '#3498db', 1: '#9b59b6', 2: '#1abc9c' }
    colors_wait = '#95a5a6'

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(20, 12))

    def get_sort_order(proc_name):
        if proc_name == "Main": return -1
        if "Worker" in proc_name: return int(proc_name.split('_')[1])
        return 999
    processes = sorted(df['process'].unique(), key=get_sort_order, reverse=True)

    for i, proc in enumerate(processes):
        proc_data = df[df['process'] == proc]
        for idx, row in proc_data.iterrows():
            buf_id = int(row['buffer_id']) if 'buffer_id' in row else -1
            evt = row['event']

            if "Worker" in proc:
                c = colors_worker.get(buf_id, colors_wait)
            elif proc == "Main" and "Render" in evt:
                c = colors_main.get(buf_id, colors_wait)
            else:
                c = colors_wait

            ax.broken_barh(
                [(row['start_time'], row['end_time'] - row['start_time'])],
                (i - 0.4, 0.8),
                facecolors=c, edgecolor='white', linewidth=0.5
            )

    ax.set_yticks(range(len(processes)))
    ax.set_yticklabels(processes, fontsize=8)
    ax.set_xlabel("Time (seconds)")
    ax.set_title("Timeline", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_image, dpi=100)
    # print(f"[Analysis] Saved timeline image to {output_image}")

# --- MAIN ---
def parse_args():
    parser = argparse.ArgumentParser(description="Triple Buffer Benchmark")
    parser.add_argument("--num_envs", type=int, default=64, help="Total number of environments")
    parser.add_argument("--width", type=int, default=640, help="Frame width")
    parser.add_argument("--height", type=int, default=480, help="Frame height")
    parser.add_argument("--steps", type=int, default=100, help="Total profiling steps")
    parser.add_argument("--cold_start", type=int, default=5, help="Steps to ignore for cold start")
    parser.add_argument("--log_file", type=str, default="benchmark_triple_buffer_lockfree.csv")
    parser.add_argument("--plot", action="store_true", help="Generate timeline plot at the end")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # --- DYNAMIC CONFIG ---
    TOTAL_ENVS = args.num_envs
    FRAME_WIDTH = args.width
    FRAME_HEIGHT = args.height
    PROFILING_STEPS = args.steps
    COLD_START_STEPS = args.cold_start
    # --- 动态路径生成 ---
    # 假设你已经通过 argparse 或变量获取了以下值
    folder_name = f"results_env{TOTAL_ENVS}_{FRAME_WIDTH}x{FRAME_HEIGHT}"
    os.makedirs(folder_name, exist_ok=True) # 创建文件夹
    
    # 修改 LOG_FILE 命名
    LOG_FILE = os.path.join(folder_name, f"benchmark_triple_buffer_lockfree.csv")
    # 修改图片命名（传递给绘图函数）
    OUTPUT_IMAGE = os.path.join(folder_name, f"timeline_env{TOTAL_ENVS}_{FRAME_WIDTH}x{FRAME_HEIGHT}.png")
    
    MAX_GEOMS = 1000
    MAX_LIGHTS = 10
    NUM_BUFFERS = 3
    SHM_NAME = "robosuite_triple_buffer_lockfree"

    # CPU Setup
    TOTAL_SYSTEM_CORES = multiprocessing.cpu_count()
    MAIN_CPU_CORES = {x for x in range(max(0, TOTAL_SYSTEM_CORES - 4), TOTAL_SYSTEM_CORES)}
    WORKER_CPU_START = 0
    WORKER_CPU_END = max(0, TOTAL_SYSTEM_CORES - 5)

    # Config dict to pass to workers (safe for spawn)
    cfg = {
        'total_envs': TOTAL_ENVS,
        'frame_width': FRAME_WIDTH,
        'frame_height': FRAME_HEIGHT,
        'shm_name': SHM_NAME,
        'num_buffers': NUM_BUFFERS,
        'max_geoms': MAX_GEOMS,
        'log_file': LOG_FILE,
        'worker_cpu_start': WORKER_CPU_START,
        'worker_cpu_end': WORKER_CPU_END,
        'cold_start_steps': COLD_START_STEPS
    }

    multiprocessing.set_start_method("spawn", force=True)

    # print(f"[Main] Envs: {TOTAL_ENVS}, Res: {FRAME_WIDTH}x{FRAME_HEIGHT}, Steps: {PROFILING_STEPS}")
    os.sched_setaffinity(0, MAIN_CPU_CORES)

    log_lock = multiprocessing.Lock()
    # Init log file header
    EventLogger(LOG_FILE, log_lock).init_file()

    step_counter = multiprocessing.Value('i',0)
    stop_flag = multiprocessing.Value('i',0)

    # --- Buffer States ---
    buffer_state = Array('i', [BUF_FREE]*NUM_BUFFERS)
    buffer_done_count = Array('i', [0]*NUM_BUFFERS)
    buffer_cond = Condition()
    buffer_state[0] = BUF_WRITING

    # --- Shared Memory ---
    packet_dtype = get_render_packet_dtype(MAX_GEOMS, MAX_LIGHTS)
    packet_size = packet_dtype.itemsize
    total_shm_size = NUM_BUFFERS * TOTAL_ENVS * packet_size

    try:
        old = shared_memory.SharedMemory(name=SHM_NAME)
        old.close()
        old.unlink()
    except:
        pass

    shm = shared_memory.SharedMemory(create=True, size=total_shm_size, name=SHM_NAME)
    
    buf_addrs = []
    for buf_idx in range(NUM_BUFFERS):
        offset = buf_idx * TOTAL_ENVS * packet_size
        buf_arr = np.ndarray((TOTAL_ENVS, packet_dtype.itemsize),
                             dtype=np.uint8, buffer=shm.buf, offset=offset)
        buf_addrs.append(buf_arr.ctypes.data)

    # --- Dummy Envs for Model Pointers ---
    model_ptrs=[]
    kept_envs=[]
    for i in range(TOTAL_ENVS):
        dummy = robosuite.make(
            env_name='TwoArmLift', robots=['UR5e','UR5e'],
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        kept_envs.append(dummy)
        ptr = get_mujoco_address(dummy.sim.model)
        model_ptrs.append(ptr)

    mjb_cfg = mjb.BatchRendererConfig()
    mjb_cfg.batch_size = TOTAL_ENVS
    mjb_cfg.frame_width = FRAME_WIDTH
    mjb_cfg.frame_height = FRAME_HEIGHT
    mjb_cfg.gpu_id = 0
    renderer = mjb.BatchRenderer(model_ptrs, mjb_cfg)

    # --- Spawn Workers ---
    workers=[]
    for i in range(TOTAL_ENVS):
        p = multiprocessing.Process(
            target=worker_fn,
            args=(i, log_lock, step_counter, 
                  buffer_state, buffer_done_count, stop_flag, buffer_cond, 
                  cfg)
        )
        p.start()
        workers.append(p)

    logger = EventLogger(LOG_FILE, log_lock)
    
    # --- TIMING VARIABLES ---
    profiling_start_time = None
    
    try:
        current_step_dispatched = 0 
        rendered_step = -1
        
        while rendered_step < PROFILING_STEPS:

            did_work = False
            
            # --- 1. RENDER STAGE ---
            read_buf = -1
            for i in range(NUM_BUFFERS):
                if buffer_state[i] == BUF_READY:
                    buffer_state[i] = BUF_READING
                    read_buf = i
                    break
            
            if read_buf != -1:
                t_rend_start = time.perf_counter()
                with NvtxAnnotate("Render_Batch", color="blue"):
                    renderer.render_from_shm(buf_addrs[read_buf], 0, MAX_GEOMS, MAX_LIGHTS)
                    # _ = renderer.get_image(0, 0)
                t_rend_end = time.perf_counter()
                
                if current_step_dispatched > COLD_START_STEPS:
                    logger.log("Main", "Render_Batch", t_rend_start, t_rend_end, rendered_step, read_buf)
                
                buffer_state[read_buf] = BUF_FREE
                rendered_step += 1
                
                # Check for Profiling Start
                if rendered_step == COLD_START_STEPS:
                    profiling_start_time = time.perf_counter()
                    # print(f"[Main] Cold start finished at step {rendered_step}. Profiling started.")

                with buffer_cond:
                    buffer_cond.notify_all()
                did_work = True

            # --- 2. PHYSICS DISPATCH STAGE ---
            next_step = current_step_dispatched + 1
            next_buf_idx = next_step % NUM_BUFFERS

            if next_step <= PROFILING_STEPS:
                if buffer_state[next_buf_idx] == BUF_FREE:
                    buffer_done_count[next_buf_idx] = 0
                    buffer_state[next_buf_idx] = BUF_WRITING
                    
                    current_step_dispatched = next_step
                    step_counter.value = current_step_dispatched
                    
                    with buffer_cond:
                        buffer_cond.notify_all()
                    did_work = True

            if not did_work:
                 time.sleep(0.0001)

        # --- END OF LOOP ---
        profiling_end_time = time.perf_counter()
        
        # --- STATS CALCULATION ---
        if profiling_start_time is not None:
            total_duration = profiling_end_time - profiling_start_time
            valid_steps = PROFILING_STEPS - COLD_START_STEPS
            if valid_steps > 0:
                avg_time = total_duration / valid_steps
                fps = valid_steps / total_duration
                # 1. 准备打印信息
                result_str = f"[Result] Steps: {valid_steps} | Duration: {total_duration:.4f}s | Avg Time: {avg_time:.6f}s | FPS: {fps:.2f}"
                
                # 2. 依然在终端打印
                print(result_str)
                
                # 3. 将信息写入目录下的 result.txt
                summary_file = os.path.join(folder_name, "result.txt")
                with open(summary_file, "w") as f:
                    f.write(result_str + "\n")
                    # 可选：额外记录一些配置信息，方便日后查阅
                    f.write(f"Config: Envs={TOTAL_ENVS}, Res={FRAME_WIDTH}x{FRAME_HEIGHT}, Steps={PROFILING_STEPS}\n")
        else:
            print("[Result] Profiling did not start (check cold_start vs total_steps).")

        if args.plot:
            plot_triple_buffer_timeline_by_buffer(LOG_FILE, output_image=OUTPUT_IMAGE)

    finally:
        stop_flag.value = 1
        for p in workers:
            p.terminate()
            p.join()
        shm.close()
        shm.unlink()

if __name__=="__main__":
    main()