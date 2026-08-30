import mujoco
import mujoco.viewer
import cv2
import numpy as np
import time

# Load the pick-and-place scene (includes panda.xml which includes hand.xml with wrist_cam)
model_path = "/home/ayu/franka/panda_pick_place_scene.xml"
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# Verify the wrist camera exists
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
if cam_id == -1:
    raise RuntimeError("wrist_cam not found in model. Check that hand.xml has the camera element.")
print(f"wrist_cam found (id={cam_id})")

# Set up off-screen renderer for the wrist camera
CAM_H, CAM_W = 480, 640
renderer = mujoco.Renderer(model, height=CAM_H, width=CAM_W)

# Run simulation with passive viewer + camera feed window
with mujoco.viewer.launch_passive(model, data) as viewer:
    print("Simulation running. Press 'q' in the camera window to quit.")
    while viewer.is_running():
        mujoco.mj_step(model, data)

        # Render wrist camera frame
        renderer.update_scene(data, camera="wrist_cam")
        pixels = renderer.render()

        # Display via OpenCV (convert RGB -> BGR)
        frame = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        cv2.imshow("Wrist Camera", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        viewer.sync()

cv2.destroyAllWindows()
print("Simulation ended.")
