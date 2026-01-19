import time
import multiprocessing
from multiprocessing import shared_memory
import numpy as np
import os
import sys
import ctypes
from PIL import Image  # pip install pillow

# --- 1. SETUP LIBRARY PATH ---
BUILD_LIB_PATH = "/home/hpf/project/vulkan/mujoco/mujoco/build/lib"

if os.path.exists(BUILD_LIB_PATH):
    sys.path.append(BUILD_LIB_PATH)

try:
    import mjb
    print(f"[System] Successfully imported BatchRenderer from: {mjb.__file__}")
except ImportError as e:
    print("[System] Failed to import mjb. Check path.")
    raise e

import robosuite
from robosuite.utils.binding_utils_mjb import get_render_packet_dtype

# --- Configuration ---
NUM_ENVS = 2
MAX_GEOMS = 1000  
MAX_LIGHTS = 10   
FPS = 60
SHM_NAME = "robosuite_batch_render_buffer"
FRAME_WIDTH = 1024
FRAME_HEIGHT = 1024
OUTPUT_DIR = "render_output"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# --- ROBUST POINTER EXTRACTION ---
def get_mujoco_address(model_obj):
    """
    Extracts the raw memory address (int) of the mjModel C-struct.
    """
    # 1. Unwrap Robosuite wrappers
    if hasattr(model_obj, "get_model"): # Some robosuite versions
        model_obj = model_obj.get_model()
    if hasattr(model_obj, "_model"): # Common robosuite wrapper (MujocoModel)
        model_obj = model_obj._model
    
    # 2. Try Standard DeepMind MuJoCo (New Bindings)
    if hasattr(model_obj, "_address"):
        return model_obj._address

    # 3. Try Legacy mujoco-py (Capsule/Cython)
    if hasattr(model_obj, "_model_ptr"):
        ptr = model_obj._model_ptr
        try:
            return int(ptr)
        except:
            import ctypes
            return ctypes.cast(ptr, ctypes.c_void_p).value

    print(f"[Debug] Could not find address. Available attributes: {dir(model_obj)}")
    raise ValueError(f"Could not extract address from object type: {type(model_obj)}")

def worker_fn(env_index, shm_name):
    print(f"[Worker {env_index}] Initializing...")
    # Initialize env...
    env = robosuite.make(
        env_name='TwoArmLift',
        env_configuration='opposed',
        robots=['UR5e', 'UR5e'],
        # Requests 3 cameras
        camera_names=['frontview', 'robot0_eye_in_hand', 'robot1_eye_in_hand'],
        camera_heights=FRAME_HEIGHT, 
        camera_widths=FRAME_WIDTH,  
        has_offscreen_renderer=True,    
        ignore_done=True,
        use_camera_obs=True, 
        control_freq=30,
        shared_memory_name=shm_name,
        env_index=env_index,
        max_geoms=MAX_GEOMS
    )
    print(f"[Worker {env_index}] Ready.")
    try:
        env.reset()
        low, high = env.action_spec
        while True:
            action = np.random.uniform(low, high)
            env.step(action)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()

def main():
    # ---------------------------------------------------------
    # 1. LOAD MODELS
    # ---------------------------------------------------------
    print("[Main] Loading models...")
    # 在 main() 函数的最开始
    if not os.path.exists("captures"):
        os.makedirs("captures")
    models_for_cpp = []
    temp_envs = [] 

    for i in range(NUM_ENVS):
        env_dummy = robosuite.make(
            env_name='TwoArmLift',
            robots=['UR5e', 'UR5e'],
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False
        )
        
        try:
            addr = get_mujoco_address(env_dummy.sim.model)
            models_for_cpp.append(addr)
            # print(f"  - Model {i} Address: {hex(addr)}")
        except Exception as e:
            print(f"  [Error] Failed to get model address for env {i}")
            raise e

        temp_envs.append(env_dummy)

    # ---------------------------------------------------------
    # 2. INIT RENDERER
    # ---------------------------------------------------------
    render_cfg = mjb.BatchRendererConfig()
    render_cfg.batch_size = NUM_ENVS
    render_cfg.frame_width = FRAME_WIDTH
    render_cfg.frame_height = FRAME_HEIGHT
    render_cfg.gpu_id = 0
    render_cfg.enable_validation = False

    renderer = mjb.BatchRenderer(models_for_cpp, render_cfg)
    print("[Main] Renderer Initialized.")

    # ---------------------------------------------------------
    # 3. SHARED MEMORY SETUP
    # ---------------------------------------------------------
    packet_dtype = get_render_packet_dtype(MAX_GEOMS)
    total_size = packet_dtype.itemsize * NUM_ENVS
    
    try:
        shm = shared_memory.SharedMemory(create=True, size=total_size, name=SHM_NAME)
    except FileExistsError:
        shm = shared_memory.SharedMemory(name=SHM_NAME)
        shm.unlink()
        shm = shared_memory.SharedMemory(create=True, size=total_size, name=SHM_NAME)

    shm_address = np.frombuffer(shm.buf, dtype=np.uint8).ctypes.data

    # ---------------------------------------------------------
    # 4. SPAWN WORKERS
    # ---------------------------------------------------------
    workers = []
    for i in range(NUM_ENVS):
        p = multiprocessing.Process(target=worker_fn, args=(i, SHM_NAME))
        p.start()
        workers.append(p)

    # ---------------------------------------------------------
    # 5. RENDER LOOP
    # ---------------------------------------------------------
    print(f"[Main] Starting Loop. Check '{OUTPUT_DIR}' folder.")
    time.sleep(2.0)

    frame_to_debug = 30
    
    try:
        frame_count = 0
        while True:
            loop_start = time.time()
            
            if frame_count == frame_to_debug:
                print("Capturing frame 100...")
                renderer.start_capture()
            # A. Render
            success = renderer.render_from_shm(shm_address, 0, MAX_GEOMS, MAX_LIGHTS)
            if not success: print("Render Error!")

            if frame_count == frame_to_debug:
                renderer.end_capture()
                print("Capture saved to ./captures/mjb_frame_XXXX.rdc")
            
            # B. Save Images from Env 0 (Every 10 frames)
            if frame_count % 10 == 0:
                print(f"\r[Saving Frame {frame_count}]", end="")
                
                cam_names = ["front", "robot0_eye", "robot1_eye"]
                
                for cam_idx in range(3):
                    try:
                        img_array = renderer.get_image(0, cam_idx)
                        img = Image.fromarray(img_array, 'RGBA')
                        
                        # Filename: frame_00100_cam0_front.png
                        filename = os.path.join(OUTPUT_DIR, f"frame_{frame_count:05d}_cam{cam_idx}_{cam_names[cam_idx]}.png")
                        img.save(filename)
                    except Exception as e:
                        print(f" Error saving cam {cam_idx}: {e}")

                print(f" Done.   ", end="")
            
            frame_count += 1
            
            elapsed = time.time() - loop_start
            time.sleep(max(0, (1.0/FPS) - elapsed))

    except KeyboardInterrupt:
        print("\n[Main] Stopping...")
    finally:
        for p in workers:
            p.terminate()
            p.join()
        shm.close()
        shm.unlink()
        print("[Main] Done.")

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn') 
    main()