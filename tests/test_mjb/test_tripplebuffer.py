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

# --- NVTX SETUP ---
try:
    import nvtx
    NVTX_AVAILABLE = True
except ImportError:
    NVTX_AVAILABLE = False
    print("[System] nvtx not found. Proceeding with file logging only.")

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

# --- CONFIG ---
TOTAL_ENVS = 64
MAX_GEOMS = 1000
MAX_LIGHTS = 10
FRAME_WIDTH = 1024
FRAME_HEIGHT = 1024
PROFILING_STEPS = 100
COLD_START_STEPS = 5
LOG_FILE = "benchmark_triple_buffer_lockfree.csv"

NUM_BUFFERS = 3
SHM_NAME = "robosuite_triple_buffer_lockfree"

BUF_FREE    = 0
BUF_WRITING = 1
BUF_READY   = 2
BUF_READING = 3

TOTAL_SYSTEM_CORES = multiprocessing.cpu_count()
MAIN_CPU_CORES = {x for x in range(max(0, TOTAL_SYSTEM_CORES - 4), TOTAL_SYSTEM_CORES)}
WORKER_CPU_START = 0
WORKER_CPU_END = max(0, TOTAL_SYSTEM_CORES - 5)

# --- LOGGING ---
class EventLogger:
    def __init__(self, filename, lock):
        self.filename = filename
        self.lock = lock
        if lock:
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
    cores_per_worker = 2
    base_idx = (env_id * cores_per_worker) % available_cores
    core1 = start_core + base_idx
    core2 = start_core + (base_idx + 1) % available_cores
    return {core1, core2}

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
              buffer_state, buffer_done_count, stop_flag, buffer_cond):
    
    # 简单的 Worker 只需要知道 Step，不需要 write_buffer_id
    os.environ["OMP_NUM_THREADS"] = "1"
    
    worker_cores = allocate_worker_cores(env_idx, TOTAL_ENVS, WORKER_CPU_START, WORKER_CPU_END)
    try:
        os.sched_setaffinity(0, worker_cores)
    except Exception:
        pass

    gc.disable()
    logger = EventLogger(LOG_FILE, log_lock)
    
    env = robosuite.make(
        env_name='TwoArmLift', robots=['UR5e','UR5e'],
        camera_names=['frontview','robot0_eye_in_hand','robot1_eye_in_hand'],
        camera_heights=FRAME_HEIGHT, camera_widths=FRAME_WIDTH,
        has_offscreen_renderer=True, ignore_done=True, use_camera_obs=False,
        shared_memory_name=SHM_NAME, env_index=env_idx,
        num_buffers=NUM_BUFFERS, total_envs=TOTAL_ENVS, max_geoms=MAX_GEOMS
    )
    env.reset()
    low, high = env.action_spec

    # --- 关键修改：本地维护 last_step，确保不跳帧 ---
    local_last_step = -1

    try:
        while not stop_flag.value:
            target_step = local_last_step + 1
            
            # 1. 计算目标 Buffer (确定性映射)
            target_buf_idx = target_step % NUM_BUFFERS

            # 2. 等待全局 step_counter 允许我们执行这一步
            # 同时也等待该 Buffer 变为 WRITING 状态
            with buffer_cond:
                while True:
                    if stop_flag.value: return
                    
                    # 只有当全局计数器 >= 我的目标步数，且 Buffer 处于 WRITING 状态时，才开始工作
                    # (Buffer 状态检查是为了防止追尾)
                    if (step_counter.value >= target_step and 
                        buffer_state[target_buf_idx] == BUF_WRITING):
                        break
                    
                    buffer_cond.wait(timeout=0.001)

            # 3. 设置 Buffer ID 并计算
            env.sim._render_context_offscreen.set_buffer_id(target_buf_idx)

            t_phys_start = time.perf_counter()
            with NvtxAnnotate(f"[W{env_idx}] Physics", color="green"):
                action = np.random.uniform(low, high)
                env.step(action)
            t_phys_end = time.perf_counter()

            if target_step > COLD_START_STEPS:
                logger.log(f"Worker_{env_idx}", "Physics", t_phys_start, t_phys_end, target_step, target_buf_idx)

            # 4. 完成任务
            with buffer_done_count.get_lock():
                buffer_done_count[target_buf_idx] += 1
                done = buffer_done_count[target_buf_idx]

            # 5. 最后一个 Worker 负责将 Buffer 标记为 READY
            if done == TOTAL_ENVS:
                buffer_state[target_buf_idx] = BUF_READY
                with buffer_cond:
                    buffer_cond.notify_all()
            
            local_last_step = target_step

    finally:
        env.close()

def plot_triple_buffer_timeline_by_buffer(csv_file, output_image="timeline_triple_buffer_by_buffer.png"):
    print(f"[Analysis] Generating timeline from {csv_file}...")
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        print(f"[Error] Could not read CSV: {e}")
        return

    if df.empty:
        print("[Analysis] CSV is empty, nothing to plot.")
        return

    # 可选：筛选 step 或去掉无意义事件
    df = df[df['step'].between(0, df['step'].max())].copy()
    df = df[~df['event'].str.contains('Wait_Render', na=False)].copy()
    if df.empty:
        print("[Analysis] No relevant events after filtering.")
        return

    # 对齐时间从 0 开始
    start_offset = df['start_time'].min()
    df['start_time'] -= start_offset
    df['end_time'] -= start_offset

    # --- 配色：根据事件类型 + Buffer ---
    colors_worker = {
        0: '#2ecc71',  # Buffer 0 → Green
        1: '#f1c40f',  # Buffer 1 → Yellow
        2: '#e67e22',  # Buffer 2 → Orange
    }
    colors_main = {
        0: '#3498db',  # Buffer 0 → Blue
        1: '#9b59b6',  # Buffer 1 → Purple
        2: '#1abc9c',  # Buffer 2 → Cyan
    }
    colors_wait = '#95a5a6'  # 灰色

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(20, 12))

    # 排序进程：Main 在底部，Worker0~N 在上
    def get_sort_order(proc_name):
        if proc_name == "Main": return -1
        if "Worker" in proc_name:
            return int(proc_name.split('_')[1])
        return 999
    processes = sorted(df['process'].unique(), key=get_sort_order, reverse=True)

    for i, proc in enumerate(processes):
        proc_data = df[df['process'] == proc]
        for idx, row in proc_data.iterrows():
            buf_id = int(row['buffer_id']) if 'buffer_id' in row else -1
            evt = row['event']

            # 区分 Worker / Main / Wait
            if "Worker" in proc:
                c = colors_worker.get(buf_id, colors_wait)
            elif proc == "Main" and "Render" in evt:
                c = colors_main.get(buf_id, colors_wait)
            else:
                c = colors_wait

            ax.broken_barh(
                [(row['start_time'], row['end_time'] - row['start_time'])],
                (i - 0.4, 0.8),
                facecolors=c,
                edgecolor='white',
                linewidth=0.5
            )

    # y 轴标签
    ax.set_yticks(range(len(processes)))
    ax.set_yticklabels(processes, fontsize=8)
    ax.set_xlabel("Time (seconds)")
    
    ax.set_title("Triple-Buffer Lock-Free Timeline by Buffer", fontsize=14, fontweight='bold')

    # 图例
    patches = [
        mpatches.Patch(color=c, label=f"Worker Buf {k}") for k, c in colors_worker.items()
    ] + [
        mpatches.Patch(color=c, label=f"Main Buf {k}") for k, c in colors_main.items()
    ] + [
        mpatches.Patch(color=colors_wait, label="Wait / Other")
    ]
    ax.legend(handles=patches, loc='upper right')

    plt.tight_layout()
    plt.savefig(output_image, dpi=150)
    print(f"[Analysis] Saved timeline image to {output_image}")

# --- MAIN ---
def main():
    multiprocessing.set_start_method("spawn")

    print(f"[Main] Affinity: {MAIN_CPU_CORES}")
    os.sched_setaffinity(0, MAIN_CPU_CORES)

    log_lock = multiprocessing.Lock()
    step_counter = multiprocessing.Value('i',0)
    stop_flag = multiprocessing.Value('i',0)

    # --- Buffer States & Condition ---
    buffer_state = Array('i', [BUF_FREE]*NUM_BUFFERS)
    buffer_done_count = Array('i', [0]*NUM_BUFFERS)
    buffer_cond = Condition()

    # Init first buffer for writing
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
                            dtype=np.uint8,
                            buffer=shm.buf,
                            offset=offset)
        buf_addrs.append(buf_arr.ctypes.data)

    print(f"[Main] Created {NUM_BUFFERS} buffers, total {total_shm_size/1024/1024:.1f} MB")

    # --- Dummy envs to get model pointers ---
    model_ptrs=[]
    kept_envs=[]
    for i in range(TOTAL_ENVS):
        dummy = robosuite.make(
            env_name='TwoArmLift', robots=['UR5e','UR5e'],
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        kept_envs.append(dummy)
        ptr = get_mujoco_address(dummy.sim.model)
        model_ptrs.append(ptr)

    cfg = mjb.BatchRendererConfig()
    cfg.batch_size = TOTAL_ENVS
    cfg.frame_width = FRAME_WIDTH
    cfg.frame_height = FRAME_HEIGHT
    cfg.gpu_id = 0
    renderer = mjb.BatchRenderer(model_ptrs, cfg)

    # --- Spawn Workers ---
    workers=[]
    for i in range(TOTAL_ENVS):
        p = multiprocessing.Process(
            target=worker_fn,
            args=(i, log_lock, step_counter, 
                  buffer_state, buffer_done_count, stop_flag, buffer_cond)
        )
        p.start()
        workers.append(p)

    logger = EventLogger(LOG_FILE, log_lock)
    print("[Main] Starting Triple-Buffer Lock-Free Loop...")

    try:
        current_step_dispatched = 0 
        
        # rendered_step 代表"已完成渲染的最新 Step"
        rendered_step = -1
        # 改用 while 循环，直到完成指定步数
        while rendered_step < PROFILING_STEPS:

            did_work = False
            # --- 1. RENDER STAGE (Consumer) ---
            # 尝试找到 READY 的 buffer 进行渲染并释放
            read_buf = -1
            for i in range(NUM_BUFFERS):
                if buffer_state[i] == BUF_READY:
                    buffer_state[i] = BUF_READING
                    read_buf = i
                    break
            
            if read_buf != -1:
                t_rend_start = time.perf_counter()
                with NvtxAnnotate("Render_Batch", color="blue"):
                    # 注意：step 参数这里仅用于 logging，可以传 current_step 或者由 buffer 携带的 step
                    renderer.render_from_shm(buf_addrs[read_buf], 0, MAX_GEOMS, MAX_LIGHTS)
                    _ = renderer.get_image(0, 0)
                t_rend_end = time.perf_counter()
                
                # 只有预热后才记录
                if current_step_dispatched > COLD_START_STEPS:
                    logger.log("Main", "Render_Batch", t_rend_start, t_rend_end, rendered_step, read_buf)
                
                # 渲染完成，释放 Buffer
                buffer_state[read_buf] = BUF_FREE
                rendered_step += 1
                with buffer_cond:
                    buffer_cond.notify_all()
                did_work = True # 标记我们做了工作

            # --- 2. PHYSICS DISPATCH STAGE (Producer) ---
            # 尝试找到 FREE 的 buffer 分配给 Worker
            next_step = current_step_dispatched + 1
            next_buf_idx = next_step % NUM_BUFFERS

            if next_step <= PROFILING_STEPS: # 限制总步数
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
    
        plot_triple_buffer_timeline_by_buffer(LOG_FILE)

    finally:
        print(f"[Main] Finished {PROFILING_STEPS} steps. Terminating...")
        stop_flag.value = 1
        for p in workers:
            p.terminate()
            p.join()
        shm.close()
        shm.unlink()

if __name__=="__main__":
    main()
