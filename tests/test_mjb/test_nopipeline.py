import time
import multiprocessing
from multiprocessing import shared_memory, Barrier, Lock
import threading
import os
import sys
import ctypes
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import gc

# --- 1. NVTX SETUP (性能分析工具) ---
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

# --- 2. LIBRARY SETUP ---
# 确保 mjb 库路径正确
BUILD_LIB_PATH = "/home/hpf/projects/mujoco/mujoco/build/lib"
if os.path.exists(BUILD_LIB_PATH):
    sys.path.append(BUILD_LIB_PATH)

try:
    import mjb
    print(f"[System] Profiling mode active. Library: {mjb.__file__}")
except ImportError:
    print("[System] Warning: 'mjb' library not found. Using dummy stub.")
    class mjb_stub:
        class BatchRendererConfig: pass
        class BatchRenderer:
            def __init__(self, *args): pass
            def render_from_shm(self, *args): time.sleep(0.005) 
            def get_image(self, *args): time.sleep(0.0005)
    mjb = mjb_stub()

import robosuite
from robosuite.utils.binding_utils_mjb import get_render_packet_dtype

# --- 3. CONFIGURATION ---
TOTAL_ENVS = 64
MAX_GEOMS = 1000
MAX_LIGHTS = 10
FRAME_WIDTH = 1024
FRAME_HEIGHT = 1024
PROFILING_STEPS = 20
COLD_START_STEPS = 5
LOG_FILE = "benchmark_unified_128core.csv"
SHM_NAME = "robosuite_buffer_unified_all"

# --- CPU 配置 ---
TOTAL_CPU_CORES = 128 
# Main 进程使用最后 4 个核
MAIN_CPU_AFFINITY = {124, 125, 126, 127}

# --- 4. 日志工具 ---
class EventLogger:
    def __init__(self, filename, lock):
        self.filename = filename
        self.lock = lock
        if lock: 
            with self.lock:
                with open(self.filename, 'w') as f:
                    f.write("process,event,start_time,end_time,step\n")

    def log(self, process_name, event_name, start, end, step=-1):
        if self.lock:
            with self.lock:
                with open(self.filename, 'a') as f:
                    f.write(f"{process_name},{event_name},{start:.9f},{end:.9f},{step}\n")

def get_mujoco_address(model_obj):
    if hasattr(model_obj, "get_model"): model_obj = model_obj.get_model()
    if hasattr(model_obj, "_model"): model_obj = model_obj._model
    if hasattr(model_obj, "_address"): return model_obj._address
    if hasattr(model_obj, "_model_ptr"):
        ptr = model_obj._model_ptr
        return int(ptr) if isinstance(ptr, int) else ctypes.cast(ptr, ctypes.c_void_p).value
    raise ValueError("Could not extract address")

# --- 5. WORKER PROCESS (优化版) ---
def worker_fn(env_global_idx, shm_name, barrier_start, barrier_end, log_lock, step_counter):
    # [A] 强制单线程 (必须在 import numpy 之前)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    
    # [B] CPU 亲和性：每个 Worker 独占 2 个核 (Strided)
    base_core = env_global_idx * 2
    worker_cores = {base_core % TOTAL_CPU_CORES, (base_core + 1) % TOTAL_CPU_CORES}
    
    try:
        os.sched_setaffinity(0, worker_cores)
    except Exception: pass

    # 现在可以安全导入 numpy
    import numpy as np
    
    # [C] 禁用 GC
    gc.disable()

    logger = EventLogger(LOG_FILE, log_lock)
    
    # 计算 Shared Memory 偏移量
    packet_dtype = get_render_packet_dtype(MAX_GEOMS)
    packet_size = packet_dtype.itemsize
    shm_offset = env_global_idx * packet_size # 每个 Worker 写入自己的区块

    # 创建环境
    env = robosuite.make(
        env_name='TwoArmLift',
        robots=['UR5e', 'UR5e'],
        camera_names=['frontview', 'robot0_eye_in_hand', 'robot1_eye_in_hand'],
        camera_heights=FRAME_HEIGHT,
        camera_widths=FRAME_WIDTH,
        has_offscreen_renderer=True,
        ignore_done=True,
        use_camera_obs=False,
        shared_memory_name=shm_name, 
        env_index=env_global_idx,   # 这里的 index 是全局唯一的
        max_geoms=MAX_GEOMS
    )
    env.reset()
    low, high = env.action_spec

    try:
        while True:
            # 1. 等待开始信号 (Main 准备好让大家跑了)
            try:
                barrier_start.wait()
            except threading.BrokenBarrierError:
                break
            
            step = step_counter.value
            
            # 2. 物理计算 (全力全速)
            t_phys_start = time.perf_counter()
            with NvtxAnnotate(f"[W{env_global_idx}] Physics", color="green"):
                action = np.random.uniform(low, high)
                env.step(action)
            t_phys_end = time.perf_counter()
            
            # 记录日志 (仅在非预热阶段)
            if step > COLD_START_STEPS:
                logger.log(f"Worker_{env_global_idx}", "Physics", t_phys_start, t_phys_end, step)

            # 3. 汇报完成 (通知 Main 可以开始渲染了)
            try:
                barrier_end.wait()
            except threading.BrokenBarrierError:
                break
                
            # 定期清理一点内存，防止泄漏堆积
            if step % 100 == 0: gc.collect()

    except KeyboardInterrupt:
        pass
    finally:
        env.close()

# --- 6. PLOTTING FUNCTION (Waterfall) ---
def plot_timeline(csv_file, output_image="timeline_unified.png"):
    print(f"[Analysis] Generating plot from {csv_file}...")
    try:
        df = pd.read_csv(csv_file)
    except: return

    if df.empty: return
    # 筛选稳定阶段的数据
    df = df[df['step'].between(COLD_START_STEPS + 6, COLD_START_STEPS + 14)].copy()
    
    start_offset = df['start_time'].min()
    df['start_time'] -= start_offset
    df['end_time'] -= start_offset

    colors = {'Physics': '#2ecc71', 'Render_Batch': '#3498db'}

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(20, 10))

    # 排序：Main 在最上面，Worker 按 ID 排列
    def sort_key(x):
        if x == "Main": return -1
        return int(x.split('_')[1])
    
    processes = sorted(df['process'].unique(), key=sort_key)
    
    for i, proc in enumerate(processes):
        proc_data = df[df['process'] == proc]
        for _, row in proc_data.iterrows():
            evt = row['event']
            c = colors.get(evt, '#95a5a6')
            ax.broken_barh([(row['start_time'], row['end_time'] - row['start_time'])],
                           (i - 0.4, 0.8), facecolors=c, edgecolor='white')

    ax.set_yticks(range(len(processes)))
    ax.set_yticklabels(processes, fontsize=8)
    ax.set_xlabel("Time (seconds)")
    ax.set_title("Unified Parallel Architecture (All Physics -> All Render)", fontsize=14, fontweight='bold')
    
    # 翻转 Y 轴，让 Main 在顶部
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_image, dpi=150)
    print(f"[Analysis] Saved {output_image}")


# --- 7. MAIN FUNCTION ---
def main():
    import numpy as np 
    multiprocessing.set_start_method("spawn")

    print(f"[Main] Affinity: {MAIN_CPU_AFFINITY}")
    os.sched_setaffinity(0, MAIN_CPU_AFFINITY)
    
    log_lock = multiprocessing.Lock()
    step_counter = multiprocessing.Value('i', 0)
    EventLogger(LOG_FILE, log_lock) 
    
    # 计算总内存大小 (所有 64 个环境的数据在一个大 Buffer 里)
    packet_dtype = get_render_packet_dtype(MAX_GEOMS)
    total_shm_size = packet_dtype.itemsize * TOTAL_ENVS

    # 清理旧内存
    try:
        shm = shared_memory.SharedMemory(name=SHM_NAME)
        shm.close(); shm.unlink()
    except: pass

    # 创建新的大块共享内存
    shm = shared_memory.SharedMemory(create=True, size=total_shm_size, name=SHM_NAME)
    shm_addr = np.frombuffer(shm.buf, dtype=np.uint8).ctypes.data

    print(f"[Main] Initializing {TOTAL_ENVS} Environments & 1 BatchRenderer...")
    
    model_ptrs = []
    kept_envs = [] # [关键修复] 防止野指针
    
    for i in range(TOTAL_ENVS):
        # 创建 Dummy 环境用于获取指针
        dummy = robosuite.make(env_name='TwoArmLift', robots=['UR5e', 'UR5e'],
             has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        
        kept_envs.append(dummy) # 保持引用
        ptr = get_mujoco_address(dummy.sim.model)
        model_ptrs.append(ptr)

    # 初始化单个 BatchRenderer 处理所有环境
    cfg = mjb.BatchRendererConfig()
    cfg.batch_size = TOTAL_ENVS
    cfg.frame_width = FRAME_WIDTH
    cfg.frame_height = FRAME_HEIGHT
    cfg.gpu_id = 0
    renderer = mjb.BatchRenderer(model_ptrs, cfg)

    # Barrier: 容量 = 64 Workers + 1 Main
    bar_start = Barrier(TOTAL_ENVS + 1)
    bar_end = Barrier(TOTAL_ENVS + 1)

    workers = []
    print("[Main] Spawning Workers...")
    for i in range(TOTAL_ENVS):
        p = multiprocessing.Process(
            target=worker_fn,
            args=(i, SHM_NAME, bar_start, bar_end, log_lock, step_counter)
        )
        p.start()
        workers.append(p)

    print("[Main] Warming up...")
    # 简单的预热同步
    bar_start.wait() # 让 Worker 开始跑
    bar_end.wait()   # 等 Worker 跑完

    logger = EventLogger(LOG_FILE, log_lock)
    print(f"[Main] Starting Unified Loop for {PROFILING_STEPS} steps...")

    try:
        for step in range(PROFILING_STEPS):
            current_step = step + 1
            step_counter.value = current_step
            should_log = (current_step > COLD_START_STEPS)

            with NvtxAnnotate(f"Step_{current_step}", color="white"):
                
                # --- Phase 1: 物理全并行 ---
                # 释放 Barrier，所有 64 个核瞬间满载进行物理计算
                bar_start.wait() 
                
                # Main 进程在此等待，直到最慢的一个 Worker 完成
                # 这段时间 CPU 主要由 Worker 占用
                bar_end.wait()

                # --- Phase 2: 渲染全批量 ---
                # 此时所有 Workers 都在等待下一轮 bar_start，CPU 空闲
                # Main 进程全速运行渲染，甚至可以使用多线程来加速数据的拷贝
                t_rend_start = time.perf_counter()
                with NvtxAnnotate("Render_Batch", color="blue"):
                    # 渲染所有 64 个环境的数据
                    renderer.render_from_shm(shm_addr, 0, MAX_GEOMS, MAX_LIGHTS)
                    # 触发 GPU 同步
                    _ = renderer.get_image(0, 0)
                t_rend_end = time.perf_counter()

                if should_log:
                    logger.log("Main", "Render_Batch", t_rend_start, t_rend_end, current_step)
            
            print(f"✓ Step {current_step} done. (Render time: {(t_rend_end - t_rend_start)*1000:.2f}ms)")

    except KeyboardInterrupt:
        print("[Main] Interrupted.")
    except Exception as e:
        print(f"[Main] Error: {e}")
        import traceback; traceback.print_exc()
    finally:
        print("[Main] Cleaning up...")
        for b in [bar_start, bar_end]:
            try: b.abort()
            except: pass
        
        for p in workers:
            p.terminate()
            p.join()
            
        shm.close(); shm.unlink()
        
        plot_timeline(LOG_FILE)

if __name__ == "__main__":
    main()