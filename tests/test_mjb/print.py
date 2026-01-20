import time
import multiprocessing
from multiprocessing import shared_memory, Barrier, Lock
import threading
import os
import sys
import ctypes
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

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

# --- LIBRARY SETUP ---
BUILD_LIB_PATH = "/home/hpf/projects/mujoco/mujoco/build/lib"
if os.path.exists(BUILD_LIB_PATH):
    sys.path.append(BUILD_LIB_PATH)

try:
    import mjb
    print(f"[System] Profiling mode active. Library: {mjb.__file__}")
except ImportError:
    print("[System] Warning: 'mjb' library not found. Using dummy stub.")
    class mjb_stub:
        class BatchRendererConfig:
            pass
        class BatchRenderer:
            def __init__(self, *args): pass
            def render_from_shm(self, *args): time.sleep(0.002) 
            def get_image(self, *args): time.sleep(0.0005)
    mjb = mjb_stub()

import robosuite
from robosuite.utils.binding_utils_mjb import get_render_packet_dtype

# --- CONFIGURATION ---
TOTAL_ENVS = 32 
GROUP_SIZE = TOTAL_ENVS // 2
MAX_GEOMS = 1000
MAX_LIGHTS = 10
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PROFILING_STEPS = 20
COLD_START_STEPS = 10
LOG_FILE = "benchmark_pipelined_affinity_optimized.csv"

# Shared Memory Names
SHM_NAME_A = "robosuite_buffer_group_A"
SHM_NAME_B = "robosuite_buffer_group_B"

# --- CPU AFFINITY STRATEGY ---
# 系统总核心数
TOTAL_CPU_CORES = 128 
# Main 进程预留核心 (放在最后，减少对低号物理核的干扰)
MAIN_CPU_AFFINITY = {124, 125, 126, 127}

# --- CUSTOM LOGGER ---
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
    if hasattr(model_obj, "get_model"):
        model_obj = model_obj.get_model()
    if hasattr(model_obj, "_model"):
        model_obj = model_obj._model
    if hasattr(model_obj, "_address"):
        return model_obj._address
    if hasattr(model_obj, "_model_ptr"):
        ptr = model_obj._model_ptr
        return int(ptr) if isinstance(ptr, int) else ctypes.cast(ptr, ctypes.c_void_p).value
    raise ValueError("Could not extract address")

# --- WORKER FUNCTION (Complete Rewrite) ---
def worker_fn(env_global_idx, group_local_idx, group_name, shm_name, 
              barrier_phys, barrier_rend, log_lock, step_counter):
    
    # [关键优化 1] 禁止隐式多线程
    # 必须在导入任何数学库之前设置，防止 OpenBLAS/MKL 启动线程池
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    
    # [关键优化 2] 独立的 CPU 亲和性设置
    # 策略：每个 Env 分配 2 个核心 (i*2, i*2+1)
    # 这样通常能覆盖一个物理核及其超线程 (取决于 BIOS 设置，但通常相邻 ID 是相关的)
    # 即使 Main 占用了 124-127，Worker 62, 63 与其重叠也是可接受的，
    # 因为 Main 大部分时间在等待 Barrier。
    base_core = env_global_idx * 2
    # 防止溢出系统最大核心数
    core_1 = base_core % TOTAL_CPU_CORES
    core_2 = (base_core + 1) % TOTAL_CPU_CORES
    worker_cores = {core_1, core_2}
    
    try:
        os.sched_setaffinity(0, worker_cores)
        if env_global_idx == 0:
            print(f"[Worker {env_global_idx}] Optimized Affinity: {worker_cores} (Single-Threaded Mode)")
    except Exception as e:
        print(f"[Worker {env_global_idx}] Failed to set affinity: {e}")

    # 现在安全导入 numpy
    import numpy as np
    import gc
    
    # [关键优化 3] 禁用 GC，防止物理步进中的随机延迟
    gc.disable()

    logger = EventLogger(LOG_FILE, log_lock)
    
    packet_dtype = get_render_packet_dtype(MAX_GEOMS)
    packet_size = packet_dtype.itemsize
    shm_offset = group_local_idx * packet_size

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
        env_index=group_local_idx,   
        max_geoms=MAX_GEOMS
    )
    env.reset()
    low, high = env.action_spec

    try:
        while True:
            # A. WAIT FOR PERMISSION (Rendering is happening elsewhere)
            t_wait_start = time.perf_counter()
            try:
                barrier_rend.wait()
            except threading.BrokenBarrierError:
                break
            t_wait_end = time.perf_counter()
            
            step = step_counter.value
            logger.log(f"Worker_{env_global_idx}", f"Wait_Render_{group_name}", t_wait_start, t_wait_end, step)

            # B. PHYSICS COMPUTATION
            t_phys_start = time.perf_counter()
            with NvtxAnnotate(f"[{group_name} W{env_global_idx}] Physics", color="green"):
                action = np.random.uniform(low, high)
                env.step(action)
            t_phys_end = time.perf_counter()
            logger.log(f"Worker_{env_global_idx}", f"Physics_{group_name}", t_phys_start, t_phys_end, step)

            # C. SYNC COMPLETION
            t_sync_start = time.perf_counter()
            try:
                barrier_phys.wait()
            except threading.BrokenBarrierError:
                break
            t_sync_end = time.perf_counter()
            logger.log(f"Worker_{env_global_idx}", f"Wait_Barrier_{group_name}", t_sync_start, t_sync_end, step)
            
            if step % 100 == 0:
                gc.collect()

    except KeyboardInterrupt:
        pass
    finally:
        env.close()

# --- PLOTTING FUNCTION ---
def plot_pipelined_timeline(csv_file, output_image="timeline_pipelined_optimized.png"):
    print(f"[Analysis] Generating timeline from {csv_file}...")
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        print(f"[Error] Could not read CSV: {e}")
        return

    if df.empty: return

    df = df[df['step'].between(11, 18)].copy()
    df = df[~df['event'].str.contains('Wait_Render', na=False)].copy()
    if df.empty: return
    
    start_offset = df['start_time'].min()
    df['start_time'] -= start_offset
    df['end_time'] -= start_offset

    colors = {
        'Physics_A': '#2ecc71',      # Green
        'Wait_Barrier_A': '#27ae60', # Dark Green
        'Physics_B': '#e67e22',      # Orange
        'Wait_Barrier_B': '#d35400', # Dark Orange
        'Render_A': '#3498db',       # Blue
        'Render_B': '#9b59b6',       # Purple
    }

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(20, 12))

    def get_sort_order(proc_name):
        if proc_name == "Main": return -1
        idx = int(proc_name.split('_')[1])
        return idx
    
    processes = sorted(df['process'].unique(), key=get_sort_order, reverse=True)

    for i, proc in enumerate(processes):
        proc_data = df[df['process'] == proc]
        for idx, row in proc_data.iterrows():
            evt = row['event']
            
            # 颜色匹配逻辑
            c = '#95a5a6' # Default gray
            for key, val in colors.items():
                if key == evt: # 精确匹配 (Main events)
                    c = val
                    break
                if key in evt and "Worker" in proc: # 模糊匹配 (Worker events)
                    c = val
                    break
            
            ax.broken_barh([(row['start_time'], row['end_time'] - row['start_time'])],
                           (i - 0.4, 0.8), facecolors=c, edgecolor='white', linewidth=0.5)

    ax.set_yticks(range(len(processes)))
    ax.set_yticklabels(processes, fontsize=8)
    ax.set_xlabel("Time (seconds)")
    
    title_text = f"Optimized 128-Core Pipeline\n(Main: Cores {list(MAIN_CPU_AFFINITY)}, Workers: Strided Pairs, OMP_NUM_THREADS=1)"
    ax.set_title(title_text, fontsize=14, fontweight='bold')
    
    patches = [mpatches.Patch(color=c, label=k) for k, c in colors.items()]
    ax.legend(handles=patches, loc='upper right')

    plt.tight_layout()
    plt.savefig(output_image, dpi=150)
    print(f"[Analysis] Saved {output_image}")

# --- MAIN ---
def main():
    multiprocessing.set_start_method("spawn")

    # [优化4] Main 进程亲和性设置
    print(f"[Main] Setting Main Process Affinity to Cores {MAIN_CPU_AFFINITY}")
    os.sched_setaffinity(0, MAIN_CPU_AFFINITY)
    
    log_lock = multiprocessing.Lock()
    step_counter = multiprocessing.Value('i', 0)
    EventLogger(LOG_FILE, log_lock) 
    
    packet_dtype = get_render_packet_dtype(MAX_GEOMS)
    shm_size = packet_dtype.itemsize * GROUP_SIZE

    # 创建共享内存
    try:
        shm_a = shared_memory.SharedMemory(create=True, size=shm_size, name=SHM_NAME_A)
        shm_b = shared_memory.SharedMemory(create=True, size=shm_size, name=SHM_NAME_B)
    except FileExistsError:
        print("[System] Shared memory already exists. Cleaning up first...")
        try:
            temp = shared_memory.SharedMemory(name=SHM_NAME_A); temp.unlink()
            temp = shared_memory.SharedMemory(name=SHM_NAME_B); temp.unlink()
        except: pass
        shm_a = shared_memory.SharedMemory(create=True, size=shm_size, name=SHM_NAME_A)
        shm_b = shared_memory.SharedMemory(create=True, size=shm_size, name=SHM_NAME_B)

    addr_a = np.frombuffer(shm_a.buf, dtype=np.uint8).ctypes.data
    addr_b = np.frombuffer(shm_b.buf, dtype=np.uint8).ctypes.data

    print(f"[Main] Initializing 2 Renderers and {TOTAL_ENVS} Environments...")
    
    models_a = []
    models_b = []
    
    # [修复] 必须保持这些环境对象的引用，防止 C++ 内存被 Python GC 回收
    kept_envs = [] 
    
    for i in range(TOTAL_ENVS):
        dummy = robosuite.make(env_name='TwoArmLift', robots=['UR5e', 'UR5e'],
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        
        # 将环境对象存入列表，"活着"直到程序结束
        kept_envs.append(dummy)
        
        ptr = get_mujoco_address(dummy.sim.model)
        if i < GROUP_SIZE:
            models_a.append(ptr)
        else:
            models_b.append(ptr)

    # 此时 models_a 中的指针是有效的，因为 kept_envs 还在引用它们
    cfg_a = mjb.BatchRendererConfig()
    cfg_a.batch_size = GROUP_SIZE
    cfg_a.frame_width = FRAME_WIDTH
    cfg_a.frame_height = FRAME_HEIGHT
    cfg_a.gpu_id = 0
    renderer_a = mjb.BatchRenderer(models_a, cfg_a)

    cfg_b = mjb.BatchRendererConfig()
    cfg_b.batch_size = GROUP_SIZE
    cfg_b.frame_width = FRAME_WIDTH
    cfg_b.frame_height = FRAME_HEIGHT
    cfg_b.gpu_id = 0
    renderer_b = mjb.BatchRenderer(models_b, cfg_b)

    # 同步屏障
    bar_phys_a = Barrier(GROUP_SIZE + 1)
    bar_rend_a = Barrier(GROUP_SIZE + 1)
    bar_phys_b = Barrier(GROUP_SIZE + 1)
    bar_rend_b = Barrier(GROUP_SIZE + 1)

    workers = []
    
    print("[Main] Spawning Workers...")
    # Group A
    for i in range(GROUP_SIZE):
        p = multiprocessing.Process(
            target=worker_fn,
            args=(i, i, "A", SHM_NAME_A, bar_phys_a, bar_rend_a, log_lock, step_counter)
        )
        p.start()
        workers.append(p)
    
    # Group B
    for i in range(GROUP_SIZE):
        global_idx = i + GROUP_SIZE
        p = multiprocessing.Process(
            target=worker_fn,
            args=(global_idx, i, "B", SHM_NAME_B, bar_phys_b, bar_rend_b, log_lock, step_counter)
        )
        p.start()
        workers.append(p)

    print("[Main] Warming up buffers (waiting for workers)...")
    # 必须按顺序等待，否则可能死锁
    bar_rend_a.wait(); bar_phys_a.wait()
    bar_rend_b.wait(); bar_phys_b.wait()

    logger = EventLogger(LOG_FILE, log_lock)
    print(f"[Main] Starting Pipelined Loop for {PROFILING_STEPS} steps...")

    try:
        for step in range(PROFILING_STEPS):
            current_logical_step = step + 1
            step_counter.value = current_logical_step
            should_log = (current_logical_step > COLD_START_STEPS)

            with NvtxAnnotate(f"Loop_Step_{step}", color="white"):
                
                # --- Pipeline Stage 1 ---
                # A 组: 渲染完成 -> 允许物理
                # B 组: 正在物理 -> 等待渲染
                bar_rend_a.wait() # 告诉 A 组 Workers: "渲染数据已取走，你们可以动了"
                
                # Main 此时渲染 B 组的数据 (B组 Workers 此时正在物理计算或已完成等待 barrier_phys)
                # 注意：这里逻辑上我们先渲染B，意味着 B 组上一帧的数据已经准备好了
                t_render_b_start = time.perf_counter()
                with NvtxAnnotate("Render_B", color="purple"):
                    renderer_b.render_from_shm(addr_b, 0, MAX_GEOMS, MAX_LIGHTS)
                    _ = renderer_b.get_image(0, 0) # 触发 GPU 同步
                t_render_b_end = time.perf_counter()
                if should_log:
                    logger.log("Main", "Render_B", t_render_b_start, t_render_b_end, step + 1)
                
                # 等待 A 组物理完成
                bar_phys_a.wait() 

                # --- Pipeline Stage 2 ---
                # B 组: 渲染完成 -> 允许物理
                bar_rend_b.wait()
                
                # Main 渲染 A 组数据
                t_render_a_start = time.perf_counter()
                with NvtxAnnotate("Render_A", color="blue"):
                    renderer_a.render_from_shm(addr_a, 0, MAX_GEOMS, MAX_LIGHTS)
                    _ = renderer_a.get_image(0, 0)
                t_render_a_end = time.perf_counter()
                if should_log:
                    logger.log("Main", "Render_A", t_render_a_start, t_render_a_end, step + 1)
                
                # 等待 B 组物理完成
                bar_phys_b.wait()

            print(f"✓ Pipeline Step {step+1} completed.")

    except KeyboardInterrupt:
        print("[Main] Interrupted.")
    except Exception as e:
        print(f"[Main] Error: {e}")
    finally:
        print("[Main] Cleaning up...")
        for b in [bar_phys_a, bar_rend_a, bar_phys_b, bar_rend_b]:
            try: b.abort()
            except: pass
        
        for p in workers:
            p.terminate()
            p.join()
            
        shm_a.close(); shm_a.unlink()
        shm_b.close(); shm_b.unlink()
        
        plot_pipelined_timeline(LOG_FILE)

if __name__ == "__main__":
    main()