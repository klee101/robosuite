import time
import multiprocessing
from multiprocessing import shared_memory, Barrier, Lock
import threading
import numpy as np
import os
import sys
import ctypes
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
# Adjust this path to your actual build location
BUILD_LIB_PATH = "/home/hpf/project/vulkan/mujoco/mujoco/build/lib"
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
TOTAL_ENVS = 8  
GROUP_SIZE = TOTAL_ENVS // 2
MAX_GEOMS = 1000
MAX_LIGHTS = 10
FRAME_WIDTH = 1024
FRAME_HEIGHT = 1024
PROFILING_STEPS = 10
LOG_FILE = "benchmark_pipelined_affinity.csv"

# Shared Memory Names
SHM_NAME_A = "robosuite_buffer_group_A"
SHM_NAME_B = "robosuite_buffer_group_B"

# --- CPU AFFINITY CONFIG ---
# Main process gets first 8 cores (0-7)
MAIN_CPU_AFFINITY = {0, 1, 2, 3, 4, 5, 6, 7}
# Workers start from core 8
WORKER_CPU_START_OFFSET = 8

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

# --- WORKER FUNCTION ---
def worker_fn(env_global_idx, group_local_idx, group_name, shm_name, 
              barrier_phys, barrier_rend, log_lock, step_counter):
    
    # [1] SET WORKER CPU AFFINITY
    # Assign a specific, unique core to this worker
    # Worker 0 -> Core 8, Worker 1 -> Core 9, etc.
    target_core = WORKER_CPU_START_OFFSET + env_global_idx
    try:
        os.sched_setaffinity(0, {target_core})
    except Exception as e:
        print(f"[Worker {env_global_idx}] Failed to set affinity: {e}")

    logger = EventLogger(LOG_FILE, log_lock)
    
    # Calculate offset within the group's shared memory
    packet_dtype = get_render_packet_dtype(MAX_GEOMS)
    packet_size = packet_dtype.itemsize
    shm_offset = group_local_idx * packet_size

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
            # A. WAIT FOR PERMISSION (Previous Render Finished)
            t_wait_start = time.perf_counter()
            try:
                barrier_rend.wait()
            except threading.BrokenBarrierError:
                break
            t_wait_end = time.perf_counter()
            
            step = step_counter.value
            logger.log(f"Worker_{env_global_idx}", f"Wait_Render_{group_name}", t_wait_start, t_wait_end, step)

            # B. PHYSICS COMPUTATION (CPU)
            t_phys_start = time.perf_counter()
            with NvtxAnnotate(f"[{group_name} W{env_global_idx}] Physics", color="green"):
                action = np.random.uniform(low, high)
                env.step(action)
            t_phys_end = time.perf_counter()
            logger.log(f"Worker_{env_global_idx}", f"Physics_{group_name}", t_phys_start, t_phys_end, step)

            # C. SYNC COMPLETION (Data Ready for Render)
            t_sync_start = time.perf_counter()
            try:
                barrier_phys.wait()
            except threading.BrokenBarrierError:
                break
            t_sync_end = time.perf_counter()
            logger.log(f"Worker_{env_global_idx}", f"Wait_Barrier_{group_name}", t_sync_start, t_sync_end, step)

    except KeyboardInterrupt:
        pass
    finally:
        env.close()

# --- PLOTTING FUNCTION ---
def plot_pipelined_timeline(csv_file, output_image="timeline_pipelined_fix.png"):
    print(f"[Analysis] Generating timeline from {csv_file}...")
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        print(f"[Error] Could not read CSV: {e}")
        return

    if df.empty: return

    # [FIX] 取步骤2-9（跳过warmup step 1 和最后的 step 10），共8个完整步骤
    df = df[df['step'].between(2, 9)].copy()

    df = df[~df['event'].str.contains('Wait_Render', na=False)].copy()

    if df.empty: return
    
    start_offset = df['start_time'].min()
    df['start_time'] -= start_offset
    df['end_time'] -= start_offset


    colors = {
        'Physics_A': '#2ecc71',      # Green
        'Wait_Barrier_A': '#27ae60',
        'Physics_B': '#e67e22',      # Orange
        'Wait_Barrier_B': '#d35400',
        'Render_A': '#3498db',       # Blue
        'Render_B': '#9b59b6',       # Purple
        'GPU_Sync': '#f1c40f',       # Yellow
    }

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(20, 10))

    def get_sort_order(proc_name):
        if proc_name == "Main": return 0
        idx = int(proc_name.split('_')[1])
        return idx + 1
    
    processes = sorted(df['process'].unique(), key=get_sort_order, reverse=True)

    for i, proc in enumerate(processes):
        proc_data = df[df['process'] == proc]
        for idx, row in proc_data.iterrows():
            evt = row['event']
            color_key = '#95a5a6' 
            if evt == "Render_A": color_key = "Render_A"
            elif evt == "Render_B": color_key = "Render_B"
            elif evt == "GPU_Sync": color_key = "GPU_Sync"
            elif "Physics_A" in evt: color_key = "Physics_A"
            elif "Physics_B" in evt: color_key = "Physics_B"
            elif "Wait_Barrier_A" in evt: color_key = "Wait_Barrier_A"
            elif "Wait_Barrier_B" in evt: color_key = "Wait_Barrier_B"
            
            c = colors.get(color_key, '#95a5a6')
            ax.broken_barh([(row['start_time'], row['end_time'] - row['start_time'])],
                           (i - 0.4, 0.8), facecolors=c, edgecolor='white', linewidth=0.5)

    ax.set_yticks(range(len(processes)))
    ax.set_yticklabels(processes)
    ax.set_xlabel("Time (seconds)")
    ax.set_title(f"Pipelined Batch Rendering (Affinity: Main=0-7, Workers={WORKER_CPU_START_OFFSET}-{WORKER_CPU_START_OFFSET+15})", 
                 fontsize=14, fontweight='bold')
    
    patches = [mpatches.Patch(color=c, label=k) for k, c in colors.items()]
    ax.legend(handles=patches, loc='upper right', bbox_to_anchor=(1, 1))

    plt.tight_layout()
    plt.savefig(output_image, dpi=150)
    print(f"[Analysis] Saved {output_image}")

# --- MAIN ---
def main():
    multiprocessing.set_start_method("spawn")

    # [1] SET MAIN PROCESS AFFINITY
    # Isolate Main process to first 8 cores. 
    # This prevents Main from jumping onto Worker cores and vice versa.
    print(f"[Main] Setting Main Process Affinity to Cores {MAIN_CPU_AFFINITY}")
    os.sched_setaffinity(0, MAIN_CPU_AFFINITY)
    
    # 2. SETUP
    log_lock = multiprocessing.Lock()
    step_counter = multiprocessing.Value('i', 0)
    EventLogger(LOG_FILE, log_lock) 
    
    packet_dtype = get_render_packet_dtype(MAX_GEOMS)
    shm_size = packet_dtype.itemsize * GROUP_SIZE

    # 3. CREATE SHARED MEMORY
    shm_a = shared_memory.SharedMemory(create=True, size=shm_size, name=SHM_NAME_A)
    shm_b = shared_memory.SharedMemory(create=True, size=shm_size, name=SHM_NAME_B)
    
    addr_a = np.frombuffer(shm_a.buf, dtype=np.uint8).ctypes.data
    addr_b = np.frombuffer(shm_b.buf, dtype=np.uint8).ctypes.data

    # 4. INITIALIZE ENVIRONMENTS & RENDERERS
    print(f"[Main] Initializing 2 Renderers and {TOTAL_ENVS} Environments...")
    
    models_a = []
    models_b = []
    kept_envs = []  # [FIX] Keep references to prevent GC/Segfault
    
    for i in range(TOTAL_ENVS):
        dummy = robosuite.make(env_name='TwoArmLift',
            robots=['UR5e', 'UR5e'],
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,)
        ptr = get_mujoco_address(dummy.sim.model)
        if i < GROUP_SIZE:
            models_a.append(ptr)
        else:
            models_b.append(ptr)
        
        # [FIX] Store dummy envs to keep mjModel alive in C++ memory
        kept_envs.append(dummy) 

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

    # 5. BARRIERS
    bar_phys_a = Barrier(GROUP_SIZE + 1)
    bar_rend_a = Barrier(GROUP_SIZE + 1)
    
    bar_phys_b = Barrier(GROUP_SIZE + 1)
    bar_rend_b = Barrier(GROUP_SIZE + 1)

    # 6. SPAWN WORKERS
    workers = []
    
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

    # 7. WARMUP
    print("[Main] Warming up buffers...")
    bar_rend_a.wait(); bar_phys_a.wait()
    bar_rend_b.wait(); bar_phys_b.wait()

    logger = EventLogger(LOG_FILE, log_lock)
    print(f"[Main] Starting Pipelined Loop for {PROFILING_STEPS} steps...")

    try:
        for step in range(PROFILING_STEPS):
            step_counter.value = step + 1 
            
            with NvtxAnnotate(f"Loop_Step_{step}", color="white"):
                
                # --- PHASE 1: A computes Next, Main Renders B ---
                bar_rend_a.wait() # Kick A

                t_render_b_start = time.perf_counter()
                with NvtxAnnotate("Render_B", color="purple"):
                    renderer_b.render_from_shm(addr_b, 0, MAX_GEOMS, MAX_LIGHTS)
                    _ = renderer_b.get_image(0, 0)
                t_render_b_end = time.perf_counter()
                
                logger.log("Main", "Render_B", t_render_b_start, t_render_b_end, step + 1)
                bar_phys_a.wait() # Wait A

                # --- PHASE 2: B computes Next, Main Renders A ---
                bar_rend_b.wait() # Kick B

                t_render_a_start = time.perf_counter()
                with NvtxAnnotate("Render_A", color="blue"):
                    renderer_a.render_from_shm(addr_a, 0, MAX_GEOMS, MAX_LIGHTS)
                    _ = renderer_a.get_image(0, 0)
                t_render_a_end = time.perf_counter()
                
                logger.log("Main", "Render_A", t_render_a_start, t_render_a_end, step + 1)
                bar_phys_b.wait() # Wait B

            print(f"✓ Pipeline Step {step+1} completed.")

    except KeyboardInterrupt:
        print("[Main] Interrupted.")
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
        
        # Plotting uses pandas, might take a second
        plot_pipelined_timeline(LOG_FILE)

if __name__ == "__main__":
    main()