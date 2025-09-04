# Save this as quick_demo.py
from autonomous_car_system import AutonomousDrivingSystem
from synthetic_demo_script import demonstrate_synthetic_environment

print("🚗 Autonomous Driving System Demo")
print("Choose demonstration type:")
print("1. Synthetic Environment (No camera needed)")
print("2. Webcam Demo (Requires camera)")
print("3. Video File Demo (Requires video file)")

choice = input("Enter choice (1-3): ")

if choice == "1":
    demonstrate_synthetic_environment()
elif choice == "2":
    from webcam_demo_script import demonstrate_with_webcam
    demonstrate_with_webcam()
elif choice == "3":
    from video_demo_script import demonstrate_with_video_file
    demonstrate_with_video_file()
else:
    print("Invalid choice")