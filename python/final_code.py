import cv2
import multiprocessing
import pygetwindow as gw
import time
import zmq
from msgpack import loads
import numpy as np
from xarm.wrapper import XArmAPI
import keyboard
import pyautogui
import requests
import io

# Roboflow API details for object detection
ROBOFLOW_API_KEY = ""  # Roboflow API key
ROBOFLOW_MODEL_ID = ""       # Roboflow model identifier

# Movement and scaling constants
Gaze_Threshold, Move_Scale, Speed = 0, 1, 50  # Gaze movement threshold, movement scaling factor, robot speed
x_extend = 270      # Workspace horizontal scaling for x-axis
y_extend = 340      # Workspace vertical scaling for y-axis
cross_x = 85        # x-axis camera offset
cross_y = 46        # y-axis camera offset
block_height = 39.3 # Height of a single block for stacking calculations

# Initialize XArm connection
xarm_ip = ''      # IP address of the xArm
arm = XArmAPI(xarm_ip)         # Create an xArmAPI instance

def setup_arm():
    """Initialize xArm and move it to home position."""
    arm.motion_enable(enable=True)        # Enable xArm motion
    time.sleep(0.5)
    arm.set_gripper_enable(True)          # Enable gripper
    arm.set_gripper_speed(500)            # Set gripper speed
    arm.clean_error()                     # Clear any existing errors
    arm.set_mode(0)                       # Set motion mode to position control
    time.sleep(1)
    arm.set_state(0)                      # Set robot to ready state
    time.sleep(1)
    
    arm.set_gripper_position(850, wait=True)  # Open gripper fully
    time.sleep(2)
    
    # Define and move to home position
    home_position = [230, -2, 170, 178.8, 0, 0]
    print("Setting home position")
    arm.set_position(*home_position, wait=True)
    print("Home position set.")
    time.sleep(2)

def capture_image():
    """Capture an image from the xArm camera."""
    cap = cv2.VideoCapture(0)       # Open default camera (index 0)
    time.sleep(0.25)                # Allow camera time to stabilize

    ret, frame = cap.read()         # Read a frame from the camera
    cap.release()                   # Release camera resource

    if not ret:
        print("Failed to capture image.")
        return None, None           # Return None if capture failed

    return frame                    # Return the captured frame


# 🔹 Remove the closest block (within a threshold) from tracking list
def remove_block_position(x, y, threshold=50):
    global block_positions
    for bx, by in block_positions:
        # Compute distance between input (x, y) and each stored block position
        distance = np.sqrt((x - bx)**2 + (y - by)**2)
        if distance <= threshold:
            block_positions.remove((bx, by))  # Remove if within threshold
            print(f"Removed block at ({bx:.2f}, {by:.2f}) from tracking.")
            return


# 🔹 Force GUI window to remain in specific screen position
def lock_window_position(WINDOW_NAME, WINDOW_X, WINDOW_Y):
    windows = gw.getWindowsWithTitle(WINDOW_NAME)  # Get window by name
    if windows:
        win = windows[0]
        win.moveTo(WINDOW_X, WINDOW_Y)             # Move to specified coordinates


# Kalman Filter Class
class AdaptiveKalmanFilter:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2) #defines state and measurment vector accordingly
        self.kf.measurementMatrix = np.array([ #measurement matrix - input values
            [1, 0, 0, 0], #x measurement - zeros velocity column
            [0, 1, 0, 0]  #y measurement - zeros velocity column
            ], np.float32)
        self.kf.transitionMatrix = np.array([ #transition matrix - state_x -> state_x+1
            [1, 0, 1, 0], # x = x + vx
            [0, 1, 0, 1], # y = y + vy
            [0, 0, 1, 0], # vx = vx
            [0, 0, 0, 1] # vy = vy
            ], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2  #uncertainty in model
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1  #uncertainty in measurements
        self.prev_filtered_x = None
        self.prev_filtered_y = None
        #self.kf.statePre = np.zeros((4, 1), dtype=np.float32)
        #self.kf.statePost = np.zeros((4, 1), dtype=np.float32)

    def predict(self): #uses transition model to predict next state
        return self.kf.predict()

    def correct(self, x, y):
        measurement = np.array([[np.float32(x)], [np.float32(y)]]) #inputs a new measurement
        #calls correct method from opencv to compare to models prediction
        corrected = self.kf.correct(measurement) #updates internal estimate of current state
        return corrected[0][0], corrected[1][0]  # Return filtered positions
    
    def adapt_noise(self, x, y):
        #checks if this is the first call, if so return initial gaze position
        if self.prev_filtered_x is None:
            self.prev_filtered_x, self.prev_filtered_y = x, y
            return
        
        # Calculate distance moved since last update
        distance = np.sqrt((x - self.prev_filtered_x) ** 2 + (y - self.prev_filtered_y) ** 2)
        
        # Adjust process noise: Higher for fast movement, lower for stability
        if distance < 0.025: #Assume fixation
            dynamic_noise = 1e-5  # Very low noise for smooth fixation
        else: #adjusts based on distance - larger distance = faster adaptation
            dynamic_noise = np.clip(distance * 2, 1e-4, 5e-2)# Limits min/max values
        #Covariance Matrix updated using new dynamic noise
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * dynamic_noise
        
        # Update previous values
        self.prev_filtered_x, self.prev_filtered_y = x, y

def send_to_roboflow(frame):
    """Send captured image to Roboflow and return detected objects."""
    
    if frame is None:
        print("No valid frame to send to Roboflow.")
        return None  # Exit early if the frame is invalid

    # Encode frame as JPEG image
    _, img_encoded = cv2.imencode(".jpg", frame)
    image_bytes = img_encoded.tobytes()  # Convert to bytes for HTTP transmission

    # Prepare request details
    url = f"https://detect.roboflow.com/{ROBOFLOW_MODEL_ID}"  # Roboflow API endpoint
    params = {"api_key": ROBOFLOW_API_KEY}  # API key for authentication
    files = {"file": ("image.jpg", io.BytesIO(image_bytes), "image/jpeg")}  # File payload

    try:
        # Send POST request with image
        response = requests.post(url, params=params, files=files)
        response.raise_for_status()  # Raise error if request failed
        detections = response.json()  # Parse JSON response
        return detections  # Return detected objects

    except requests.exceptions.RequestException as e:
        print(f"Failed to send image to Roboflow. Error: {e}")
        return None  # Return None on failure


def get_fixated_object(detections, fixation_point, frame):
    """Check if an object exists at the gaze fixation point and return its details."""
    if not detections or "predictions" not in detections or len(detections["predictions"]) == 0:
        print("No objects detected.")
        return None  # No valid object

    frame_height, frame_width, _ = frame.shape
    fx, fy = fixation_point  # Gaze fixation in normalized coordinates (0-1)
    
    # Convert fixation point to pixel coordinates
    fx_px = int(fx * frame_width)
    fy_px = int(fy * frame_height)

    # Draw fixation point (Green circle)
    cv2.circle(frame, (fx_px, fy_px), 10, (0, 255, 0), -1)

    best_match = None
    min_distance = float("inf")  # Track the closest detected object

    for obj in detections["predictions"]:
        x, y, w, h = int(obj["x"]), int(obj["y"]), int(obj["width"]), int(obj["height"])
        class_name = obj["class"]

        # Draw bounding box (Red rectangle)
        cv2.rectangle(frame, (x - w//2, y - h//2), (x + w//2, y + h//2), (0, 0, 255), 2)

        # Label object
        cv2.putText(frame, class_name, (x - w//2, y - h//2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Print object details
        print(f"Detected '{class_name}' at (x: {x}, y: {y}) with size (w: {w}, h: {h})")

        # Check if fixation is within the detected object's bounding box
        if (x - w//2) < fx_px < (x + w//2) and (y - h//2) < fy_px < (y + h//2):
            print(f"Fixation is on '{class_name}'!")

            # Calculate Euclidean distance between fixation point and object center
            distance = np.sqrt((fx_px - x) ** 2 + (fy_px - y) ** 2)

            # Select the closest object to the fixation point
            if distance < min_distance:
                min_distance = distance
                best_match = obj

    if best_match:
        print(f"Selected Object: {best_match['class']} at (x: {best_match['x']}, y: {best_match['y']})")
        return best_match  # Return the chosen object

    print("No valid object at fixation point.")
    return None  # No valid object found

def grip():
    # Command gripper to start closing (0 is fully closed), without waiting
    arm.set_gripper_position(0, wait=False)
    time.sleep(2)  # Allow time for gripper to start moving

    start_time = time.time()
    prev_position = None
    grip_timeout = 10  # Maximum time to attempt grip

    # Monitor gripper position until timeout
    while time.time() - start_time < grip_timeout:
        code, grip_pos = arm.get_gripper_position()  # Get current gripper position

        if code != 0:
            print("Failed to get gripper position.")
            return False  # Communication or reading error

        print(f"Gripper position: {grip_pos}")

        # If gripper has stopped moving significantly, assume it's done gripping
        if prev_position is not None and abs(grip_pos - prev_position) < 0.5:
            print(f"Gripper stopped at {grip_pos}.")
            arm.set_gripper_position(grip_pos, wait=True)  # Ensure final position is held
            break

        prev_position = grip_pos
        time.sleep(1)  # Small delay before checking again

    # Determine if grip was successful based on final position
    if grip_pos <= 5:  # If position is fully closed, likely nothing was grasped
        print("❌ No object detected — grip failed.")
        return False
    else:
        print("✅ Object gripped successfully.")
        return True


def release_object():
    """Open gripper fully to release held object."""
    arm.set_gripper_position(850, wait=True)  # Fully open gripper
    time.sleep(0.5)
    print("Object Released.")


block_positions = []  # Stores (x, y) coordinates of where blocks have been placed


def check_height(x, y, threshold=50):
    # Determine how many blocks are already stacked near (x, y)
    stack_count = 0
    for (bx, by) in block_positions:
        distance = np.sqrt((x - bx)**2 + (y - by)**2)
        if distance <= threshold:  # If close enough to be in the same stack
            stack_count += 1

    return stack_count  # Return number of stacked blocks at that location


def centre_block(detected_object, frame, shared_gaze, refine=True):
    print("1")
    frame_height, frame_width, _ = frame.shape

    obj_x, obj_y = detected_object["x"], detected_object["y"]

    # Convert pixel coordinates to normalized coordinates (0–1)
    norm_x = obj_x / frame_width
    norm_y = obj_y / frame_height

    print(f"Initial Detection: Norm X={norm_x:.3f}, Norm Y={norm_y:.3f}")

    # Flip axes to align with xArm coordinate system
    norm_x, norm_y = 1 - norm_y, 1 - norm_x

    # Get current position of the robotic arm
    code, position = arm.get_position(is_radian=False)
    if code != 0 or position is None:
        print("Unable to get valid arm position!")
        return  

    curr_x, curr_y, curr_z = position[:3]

    # Convert normalized gaze coordinates to robot workspace coordinates
    dx = (norm_x - 0.5) * x_extend + cross_x
    dy = (norm_y - 0.5) * y_extend + cross_y

    # Calculate new position and clamp to safe bounds
    new_x = np.clip(curr_x + dx, 205, 600)
    new_y = np.clip(curr_y + dy, -150, 250)

    # Move arm to new position close to object
    arm.set_position(new_x, new_y, curr_z, 178.8, 0, 0, speed=Speed, wait=True)

    # Optional second step: refine positioning using another image
    if refine:
        print("Refining position with a second image...")
        if shared_gaze["holding"]:
            # Adjust x if holding a block to avoid blocking the camera
            if new_x - 50 < 205:
                new_x = 205
            else:
                new_x -= 50
            arm.set_position(new_x, new_y, curr_z, 178.8, 0, 0, speed=Speed, wait=True)

        time.sleep(1)  # Wait before checking for a new frame
        prev_frame = shared_gaze["frame"]
        for _ in range(10):  # Wait for a new frame for up to 1s
            time.sleep(0.1)
            new_frame = shared_gaze["frame"]
            if new_frame is not None and not np.array_equal(new_frame, prev_frame):
                break

        # Send new image to Roboflow for refined detection
        refined_detections = send_to_roboflow(new_frame)

        if refined_detections:
            # Use fixed gaze point to simulate center fixation
            refined_object = get_fixated_object(refined_detections, (0.65, 0.88), new_frame)
            if refined_object:
                # Recursively re-run with refined detection and no further refinement
                return centre_block(refined_object, new_frame, shared_gaze, refine=False)
            else:
                print("Refinement failed, using initial position.")
                return new_x, new_y
        else:
            print("Refinement failed")
            return new_x, new_y
    else:
        print("refiniediniendineidd")  # Debug output
        return new_x, new_y


def robot_pickup(detected_object, frame, shared_gaze):
    shared_gaze["status"] = "Grabbing"  # Update status for UI
    new_x, new_y = centre_block(detected_object, frame, shared_gaze)  # Center arm on detected object

    print("Position refined, moving down to grasp.")
    
    # Determine stacking height by checking for existing blocks
    height = check_height(new_x, new_y)
    if height > 0:
        height -= 1  # If already stacked, move to height of block below
    height = 4 + (block_height * height)  # Compute z height based on stacking
    print(f"Moving down to Z={height}")
    
    # Move arm down to grasp height
    arm.set_position(new_x, new_y, height, 178.8, 0, 0, speed=Speed, wait=True)
    
    success = grip()  # Attempt to grip object
    time.sleep(1)

    # Lift object after gripping
    arm.set_position(new_x, new_y, 170, 178.8, 0, 0, speed=Speed, wait=True)

    if success:
        remove_block_position(new_x, new_y)  # Remove block from list if gripped
        shared_gaze["holding"] = True  # Mark object as being held
    else:
        print("Grasp failed — block may not be secured.")
        release_object()  # Open gripper
        shared_gaze["holding"] = False

    shared_gaze["status"] = "Idle"  # Reset status


def robot_place(detected_object, frame, shared_gaze):
    shared_gaze["status"] = "Placing"  # Update status for UI

    if isinstance(detected_object, dict):  # Placing on another block
        new_x, new_y = centre_block(detected_object, frame, shared_gaze)
        
        # Get current robot arm position
        code, position = arm.get_position(is_radian=False)
        if code != 0 or position is None:
            print("Unable to get valid arm position!")
            return  
        curr_x, curr_y, curr_z = position[:3]

        print(f"Moving xArm near object: X={new_x:.2f}, Y={new_y:.2f}")
        arm.set_position(new_x, new_y, curr_z, 178.8, 0, 0, speed=Speed, wait=True)

        print("Position refined, moving down to grasp.")
        
        # Register base block if not yet tracked
        if check_height(new_x, new_y) == 0:
            print("Base block not yet registered — adding to list before stacking.")
            block_positions.append((new_x, new_y))

        # Calculate placement height based on stack count
        height = check_height(new_x, new_y)
        height = 4 + (block_height * height)
        print(f"⬇Moving down to Z={height}")
        
        arm.set_position(new_x, new_y, height, 178.8, 0, 0, speed=Speed, wait=True)
        release_object()
        time.sleep(1)

        # Track new block
        block_positions.append((new_x, new_y))
        
        # Lift arm back up
        arm.set_position(new_x, new_y, 170, 178.8, 0, 0, speed=Speed, wait=True)
        shared_gaze["holding"] = False
        shared_gaze["status"] = "Idle"

    else:  # Placing directly on ground (no object at fixation)
        norm_x, norm_y = detected_object
        print(f"Initial Detection: Norm X={norm_x:.3f}, Norm Y={norm_y:.3f}")

        # Flip axes to match xArm coordinates
        norm_x, norm_y = 1 - norm_y, 1 - norm_x

        # Get current robot arm position
        code, position = arm.get_position(is_radian=False)
        if code != 0 or position is None:
            print("Unable to get valid arm position!")
            return  

        curr_x, curr_y, curr_z = position[:3]

        # Convert to robot workspace
        dx = (norm_x - 0.5) * x_extend + cross_x
        dy = (norm_y - 0.5) * y_extend + cross_y
        new_x = np.clip(curr_x + dx, 205, 600)
        new_y = np.clip(curr_y + dy, -150, 250)

        print(f"Moving xArm near object: X={new_x:.2f}, Y={new_y:.2f}")
        arm.set_position(new_x, new_y, curr_z, 178.8, 0, 0, speed=Speed, wait=True)

        print("✅ Position refined, moving down to grasp.")
        height = 4  # Base height for ground placement
        print(f"⬇Moving down to Z={height}")
        arm.set_position(new_x, new_y, height, 178.8, 0, 0, speed=Speed, wait=True)

        release_object()
        block_positions.append((new_x, new_y))  # Track new block
        arm.set_position(new_x, new_y, 170, 178.8, 0, 0, speed=Speed, wait=True)
        shared_gaze["holding"] = False


def track_gaze(shared_gaze):
    cap = cv2.VideoCapture(0)  # Open webcam for live feed
    context = zmq.Context()
    addr = "127.0.0.1"  # Localhost address for ZMQ communication
    req_port = "50020"

    # Define dimensions for display window
    Frame_Size = 1.15
    DISPLAY_WIDTH = int(1920 * Frame_Size)
    DISPLAY_HEIGHT = int(1080 * Frame_Size)
    WINDOW_NAME = "XArm Camera Feed"
    WINDOW_X = 600  # Offset X for window placement
    WINDOW_Y = 350  # Offset Y for window placement

    # Calibration values for AprilTag screen mapping
    april_width = 3200
    april_height = 1710
    gap_x = 135
    gap_y = 152

    print("hi")

    # Request publisher port from Pupil Labs eye tracker
    req = context.socket(zmq.REQ)
    req.connect(f"tcp://{addr}:{req_port}")
    req.send_string("SUB_PORT")
    sub_port = req.recv_string()

    # Subscribe to gaze data stream from pupil server
    sub = context.socket(zmq.SUB)
    sub.connect(f"tcp://{addr}:{sub_port}")
    sub.setsockopt_string(zmq.SUBSCRIBE, "surfaces.screen")
    print("connected")

    # Initialize Kalman filter for gaze smoothing
    kf = AdaptiveKalmanFilter()
    print("connected")

    last_valid_gaze_time = time.time()  # Track last valid gaze to handle off-screen cases

    while True:
        ret, frame = cap.read()  # Capture current camera frame
        if not ret:
            print("Failed to grab frame")
            break

        shared_gaze["frame"] = frame  # Share frame with other processes
        frame_resized = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

        try:
            sub.setsockopt(zmq.RCVTIMEO, 1000)  # Set receive timeout
            topic, msg = sub.recv_multipart()
            gaze_data = loads(msg, raw=False)  # Deserialize gaze data

            # Check if valid gaze on the screen surface is detected
            if gaze_data["name"] == "screen" and gaze_data["gaze_on_surfaces"]:
                norm_x, norm_y = gaze_data["gaze_on_surfaces"][-1]["norm_pos"]

                # Adapt noise based on gaze velocity
                kf.adapt_noise(norm_x, norm_y)

                # Apply Kalman filter to smooth noisy gaze input
                kf.predict()
                filtered_x, filtered_y = kf.correct(norm_x, norm_y)

       
                #mapping user gaze to location on monitor
                screen_pix_x = ((filtered_x*april_width)+(gap_x)) #pixel coordinate on screen, adding distance between "screen" and monitor edge
                screen_pix_y = ((filtered_y*april_height)+(gap_y))
                cam_x = int(screen_pix_x-WINDOW_X) #subtract gap of camera feed from edge
                cam_y = int(screen_pix_y-WINDOW_Y)
                cam_xN = cam_x/DISPLAY_WIDTH #converted to normalized value of camera feed
                cam_yN = 1-(cam_y/DISPLAY_HEIGHT) #flipped as camera feed y is inverted to monitor
                cam_y = int(cam_yN*DISPLAY_HEIGHT) #flipped pixel coord
                if 0 <= cam_xN <= 1 and 0 <= cam_yN <= 1:
                    last_valid_gaze_time = time.time()  # Valid gaze within screen bounds
                    shared_gaze["x"] = cam_xN
                    shared_gaze["y"] = cam_yN
                else:
                    if time.time() - last_valid_gaze_time > 0.5:  # Gaze has been off-screen for 0.5s
                        shared_gaze["x"] = None
                        shared_gaze["y"] = None

            else:
                if time.time() - last_valid_gaze_time > 0.5:  # 0.5 seconds of no gaze
                    shared_gaze["x"] = None
                    shared_gaze["y"] = None
            #if (WINDOW_X <= cam_x < (DISPLAY_WIDTH+WINDOW_X)) and (WINDOW_Y <= cam_y < (DISPLAY_HEIGHT+WINDOW_Y)):
                # Draw gaze point on camera feed
            cv2.circle(frame_resized, (cam_x, cam_y), 20, (0, 0, 255), -1)  # Red dot
                

        except Exception as e:
            # Catch and display any errors during gaze data processing
            print("Gaze data error:", e)

        # Get image dimensions and draw center cross for reference
        height, width, _ = frame_resized.shape
        center_x, center_y = width // 2, height // 2
        cross_size = 20
        color = (255, 255, 0)  # Yellow color for center cross
        thickness = 3
        cv2.line(frame_resized, (center_x - cross_size, center_y), 
                 (center_x + cross_size, center_y), color, thickness)
        cv2.line(frame_resized, (center_x, center_y - cross_size), 
                 (center_x, center_y + cross_size), color, thickness)

        # Display robot status on screen
        status = shared_gaze("status")
        cv2.putText(frame_resized, f"Status: {status}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Show the camera feed with gaze overlay and lock window position
        cv2.imshow(WINDOW_NAME, frame_resized)
        lock_window_position(WINDOW_NAME, WINDOW_X, WINDOW_Y)

        # Exit if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def move_based_on_gaze(shared_gaze):
    """Move the xArm based on filtered gaze location when spacebar is pressed."""
    while True:
        if not shared_gaze["grasping"]:  # Ensure movement doesn't occur during grasp/place
            if keyboard.is_pressed("space"):  # Trigger movement on spacebar press
                shared_gaze["grasping"] = True
                shared_gaze["status"] = "Moving"

                norm_x, norm_y = shared_gaze["x"], shared_gaze["y"]
                if 0 <= norm_x <= 1 and 0 <= norm_y <= 1:
                    print(norm_x)
                    print(norm_y)

                    # Flip axes to match xArm coordinate system
                    norm_x, norm_y = 1 - norm_y, 1 - norm_x

                    # Get current position of the arm
                    code, position = arm.get_position(is_radian=False)
                    if code != 0 or position is None:
                        print("Unable to get valid arm position!")
                        continue  

                    curr_x, curr_y, curr_z = position[:3]

                    # Compute movement deltas from gaze offset
                    dx = (norm_x - 0.5) * Move_Scale
                    dy = (norm_y - 0.5) * Move_Scale
                    dx = (dx * x_extend) if abs(dx) > Gaze_Threshold * Move_Scale else 0
                    dy = (dy * y_extend) if abs(dy) > Gaze_Threshold * Move_Scale else 0

                    # Apply movement with safety bounds
                    new_x = np.clip(curr_x + dx, 205, 600)
                    new_y = np.clip(curr_y + dy, -150, 250)

                    print(f"Moving Arm: X={new_x:.2f}, Y={new_y:.2f}")
                    arm.set_position(new_x, new_y, curr_z, 178.8, 0, 0, speed=Speed, wait=True)

                shared_gaze["grasping"] = False
                shared_gaze["status"] = "Idle"

        time.sleep(0.1)  # Short delay to avoid overwhelming the loop


def detect_fixation(shared_gaze):
    # Tracks gaze stability to detect user intent via fixation
    last_gaze_time = None            # Time when fixation started
    fixation_point = None           # Coordinates of potential fixation
    fixation_confirmed = False      # Whether a valid fixation has been confirmed
    FIXATION_TIME = 1.5             # Duration in seconds to confirm fixation
    FIXATION_THRESHOLD = 0.1        # Max deviation to count as continued fixation

    while True:
        if not shared_gaze["grasping"]:  # Only check fixation if robot isn't busy
            frame = shared_gaze.get("frame", None)
            if frame is None:
                time.sleep(0.1)
                continue

            # Check if a valid gaze point exists
            if shared_gaze["x"] is not None and shared_gaze["y"] is not None:
                norm_x, norm_y = shared_gaze["x"], shared_gaze["y"]
                if 0 <= norm_x <= 1 and 0 <= norm_y <= 1:  # Confirm it's within screen bounds

                    # If this is a new fixation point or gaze moved too much
                    if fixation_point is None or (
                        abs(norm_x - fixation_point[0]) > FIXATION_THRESHOLD or 
                        abs(norm_y - fixation_point[1]) > FIXATION_THRESHOLD
                    ):
                        # Reset fixation
                        fixation_point = (norm_x, norm_y)
                        last_gaze_time = time.time()
                        fixation_confirmed = False
                    else:
                        # If gaze stayed steady long enough, confirm fixation
                        if time.time() - last_gaze_time >= FIXATION_TIME and not fixation_confirmed:
                            fixation_confirmed = True
                            print("Fixation Confirmed at:", fixation_point)

                            # Perform object detection on the current frame
                            detections = send_to_roboflow(frame)
                            selected_object = get_fixated_object(detections, fixation_point, frame)

                            if selected_object:  # Gaze was on an object
                                if shared_gaze["holding"]:  # Already holding a block → place it
                                    shared_gaze["grasping"] = True
                                    robot_place(selected_object, frame, shared_gaze)
                                    shared_gaze["grasping"] = False
                                else:  # Not holding → pick up object
                                    shared_gaze["grasping"] = True
                                    robot_pickup(selected_object, frame, shared_gaze)
                                    shared_gaze["grasping"] = False
                            else:
                                # Gaze was not on a detected object → place on empty spot
                                if shared_gaze["holding"]:
                                    shared_gaze["grasping"] = True
                                    robot_place(fixation_point, frame, shared_gaze)
                                    shared_gaze["grasping"] = False

        time.sleep(0.01)  # Frequent checks without hogging CPU



if __name__ == "__main__":
    multiprocessing.freeze_support()  # Required for multiprocessing on Windows

    setup_arm()  # Initialise xArm and move to home position

    # Create a shared dictionary for inter-process communication
    manager = multiprocessing.Manager()
    shared_gaze = manager.dict()
    shared_gaze["x"] = None             # Gaze X (normalized)
    shared_gaze["y"] = None             # Gaze Y (normalized)
    shared_gaze["frame"] = None         # Latest camera frame
    shared_gaze["grasping"] = False     # Flag indicating grasping operation
    shared_gaze["holding"] = False      # Whether robot is currently holding a block
    shared_gaze["status"] = "Idle"      # Robot's operational status

    # Launch 3 concurrent processes
    p1 = multiprocessing.Process(target=track_gaze, args=(shared_gaze,))       # Tracks and filters gaze
    p2 = multiprocessing.Process(target=move_based_on_gaze, args=(shared_gaze,))  # Optional: Move arm manually using spacebar
    p3 = multiprocessing.Process(target=detect_fixation, args=(shared_gaze,))  # Detects fixations to trigger pick/place

    # Start all processes
    p1.start()
    p2.start()
    p3.start()

    try:
        # Wait for all processes to finish (infinite loop unless interrupted)
        p1.join()
        p2.join()
        p3.join()
    except KeyboardInterrupt:
        print("\nInterrupted! Exiting safely...")

    print("✅ Cleanup complete.")

