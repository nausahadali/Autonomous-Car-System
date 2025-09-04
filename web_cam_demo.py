import cv2
import numpy as np
import time
from autonomous_car_system import AutonomousDrivingSystem

def demonstrate_with_webcam():
    """Demonstrate using live webcam feed"""
    
    # Initialize the autonomous driving system
    autonomous_system = AutonomousDrivingSystem()
    
    # Try to open webcam (0 is usually the default camera)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not access webcam")
        print("Make sure your webcam is connected and not being used by another application")
        return
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print("Starting webcam demonstration...")
    print("Point your camera at road scenes, printed materials with lines, or drawings")
    print("Press 'q' to quit, 'r' to reset system, 's' to save current frame")
    
    fps_counter = 0
    start_time = time.time()
    saved_frames = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame from webcam")
            break
        
        # Flip frame horizontally for mirror effect (more intuitive)
        frame = cv2.flip(frame, 1)
        
        # Process frame through autonomous system
        processed_frame, vehicle_status = autonomous_system.process_frame(frame)
        
        # Calculate and display FPS
        fps_counter += 1
        elapsed_time = time.time() - start_time
        if elapsed_time >= 1.0:
            fps = fps_counter / elapsed_time
            fps_counter = 0
            start_time = time.time()
            
            cv2.putText(processed_frame, f"FPS: {fps:.1f}", 
                       (processed_frame.shape[1] - 150, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Add instructions
        cv2.putText(processed_frame, "Point camera at road/lane markings", 
                   (10, processed_frame.shape[0] - 170), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(processed_frame, "Press 'q' to quit, 's' to save frame", 
                   (10, processed_frame.shape[0] - 190), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Display the result
        cv2.imshow('Live Autonomous Driving Demo', processed_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            # Reset the system
            autonomous_system = AutonomousDrivingSystem()
            print("System reset")
        elif key == ord('s'):
            # Save current frame
            filename = f"demo_frame_{saved_frames:03d}.jpg"
            cv2.imwrite(filename, processed_frame)
            saved_frames += 1
            print(f"Saved frame as {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam demonstration completed")

if __name__ == "__main__":
    demonstrate_with_webcam()