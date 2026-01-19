import time
import multiprocessing
from multiprocessing import shared_memory, Barrier
import threading
import numpy as np
import os
import sys
import ctypes

# --- NVTX IMPORT ---
try:
    import nvtx
except ImportError:
    print("Please install nvtx: pip install nvtx")
    sys.exit(1)

# --- 1. SETUP LIBRARY PATH ---
BUILD_LIB_PATH = "/home/hpf/project/vulkan/mujoco/mujoco/build/lib"
if os.path.exists(BUILD_LIB_PATH):
    sys.path.append(BUILD_LIB_PATH)

try:
    import mjb
    print(f"[System] Profiling mode active. Library: {mjb.__file__}")
except ImportError as e:
    print("[System] Failed to import mjb.")
    raise e

import robosuite
from robosuite.utils.binding_utils_mjb import get_render_packet_dtype

# --- Configuration ---
NUM_ENVS = 4
MAX_GEOMS = 1000
MAX_LIGHTS = 10
SHM_NAME = "robosuite_batch_render_buffer"
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PROFILING_STEPS = 10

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

# --- WORKER FUNCTION WITH NVTX ---
def worker_fn(env_index, shm_name, sync_barrier):
    env = robosuite.make(
        env_name='TwoArmLift',
        robots=['UR5e', 'UR5e'],
        camera_names=['frontview', 'robot0_eye_in_hand', 'robot1_eye_in_hand'],
        camera_heights=FRAME_HEIGHT,
        camera_widths=FRAME_WIDTH,
        has_offscreen_renderer=True,
        ignore_done=True,
        use_camera_obs=True,
        shared_memory_name=shm_name,
        env_index=env_index,
        max_geoms=MAX_GEOMS
    )
    env.reset()
    low, high = env.action_spec

    try:
        while True:
            # 1. PHYSICS STEP (Green)
            with nvtx.annotate(f"[Worker {env_index}] Physics_Step", color="green"):
                action = np.random.uniform(low, high)
                env.step(action)

            # 2. BARRIER WAIT (Red)
            with nvtx.annotate(f"[Worker {env_index}] Wait_Barrier", color="red"):
                try:
                    sync_barrier.wait()
                except threading.BrokenBarrierError:
                    break

    except KeyboardInterrupt:
        pass
    finally:
        env.close()

def main():
    # 1. LOAD MODELS
    models_for_cpp = []
    temp_envs = []
    for i in range(NUM_ENVS):
        env_dummy = robosuite.make(
            env_name='TwoArmLift',
            robots=['UR5e', 'UR5e'],
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
        )
        models_for_cpp.append(get_mujoco_address(env_dummy.sim.model))
        temp_envs.append(env_dummy)

    # 2. INIT RENDERER
    render_cfg = mjb.BatchRendererConfig()
    render_cfg.batch_size = NUM_ENVS
    render_cfg.frame_width = FRAME_WIDTH
    render_cfg.frame_height = FRAME_HEIGHT
    render_cfg.gpu_id = 0
    renderer = mjb.BatchRenderer(models_for_cpp, render_cfg)

    # 3. SHARED MEMORY & BARRIER
    packet_dtype = get_render_packet_dtype(MAX_GEOMS)
    total_size = packet_dtype.itemsize * NUM_ENVS
    shm = shared_memory.SharedMemory(create=True, size=total_size, name=SHM_NAME)
    shm_address = np.frombuffer(shm.buf, dtype=np.uint8).ctypes.data

    sync_barrier = Barrier(NUM_ENVS + 1)

    # 4. SPAWN WORKERS
    workers = []
    for i in range(NUM_ENVS):
        p = multiprocessing.Process(
            target=worker_fn,
            args=(i, SHM_NAME, sync_barrier)
        )
        p.start()
        workers.append(p)

    # 5. RENDER LOOP
    print(f"[Main] Starting Lock-Step Loop for {PROFILING_STEPS} steps...")

    try:
        for frame_count in range(PROFILING_STEPS):
            with nvtx.annotate(f"Frame_{frame_count}", color="white"):

                # A. SYNC WITH WORKERS (Red)
                with nvtx.annotate("Main_Wait_Barrier", color="red"):
                    sync_barrier.wait()

                # B. RENDER DISPATCH (Blue)
                with nvtx.annotate("Vulkan_Dispatch", color="blue"):
                    renderer.render_from_shm(
                        shm_address, 0, MAX_GEOMS, MAX_LIGHTS
                    )

                # C. GPU SYNC (Yellow)
                with nvtx.annotate("GPU_Sync_Wait", color="yellow"):
                    _ = renderer.get_image(0, 0)

            print(f"Step {frame_count + 1}/{PROFILING_STEPS} rendered.")

    except KeyboardInterrupt:
        print("\n[Main] Interrupted.")
    finally:
        print("[Main] Aborting barrier and stopping workers...")
        sync_barrier.abort()
        for p in workers:
            p.terminate()
            p.join()
        shm.close()
        shm.unlink()
        print("[Main] Done.")

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    main()
