import cv2
import numpy as np
from autonomous_car_system import AutonomousDrivingSystem
import os

def demonstrate_with_video_file():
    """Demonstrate the system using a video file"""
    
    # Initialize the autonomous driving system
    autonomous_system = AutonomousDrivingSystem()
    
    # Load video file (replace with your video path)
    video_path = "car_video.mp4"  # You'll need to provide this
    
    # Alternative: Use sample videos from the internet
    # Example URLs for testing:
    sample_videos = [
        "https://sample-videos.com/zip/10/mp4/SampleVideo_1280x720_1mb.mp4",
        # You can download driving footage from YouTube or dashcam videos
    ]
    
    if not os.path.exists(video_path):
        print(f"Video file not found: {video_path}")
        print("Please provide a road driving video file or use webcam demo")
        return
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Error: Could not open video file")
        return
    
    print("Starting video demonstration...")
    print("Press 'q' to quit, 'p' to pause/unpause")
    
    paused = False
    frame_count = 0
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of video reached")
                break
            
            frame_count += 1
            
            # Resize frame for better performance
            frame = cv2.resize(frame, (1280, 720))
            
            # Process frame through autonomous system
            processed_frame, vehicle_status = autonomous_system.process_frame(frame)
            
            # Add frame counter
            cv2.putText(processed_frame, f"Frame: {frame_count}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Display the result
            cv2.imshow('Autonomous Driving Demo', processed_frame)
            
            # Print vehicle status to console
            if frame_count % 30 == 0:  # Print every 30 frames
                print(f"Speed: {vehicle_status.current_speed:.1f} km/h, "
                      f"Steering: {vehicle_status.steering_angle:.1f}°, "
                      f"State: {autonomous_system.state.value}")
        
        # Handle key presses
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print("Paused" if paused else "Resumed")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Video demonstration completed")

if __name__ == "__main__":
    demonstrate_with_video_file()