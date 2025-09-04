import cv2
import numpy as np
import math
import time
from autonomous_car_system import AutonomousDrivingSystem, SignType

class SyntheticRoadGenerator:
    """Generate synthetic road scenarios for testing"""
    
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.frame_count = 0
        self.scenarios = [
            self.straight_road,
            self.curved_road,
            self.road_with_obstacles,
            self.road_with_signs,
            self.complex_scenario
        ]
        self.current_scenario = 0
    
    def generate_frame(self):
        """Generate a synthetic road frame"""
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame.fill(50)  # Dark gray background
        
        # Call current scenario
        scenario_func = self.scenarios[self.current_scenario]
        frame = scenario_func(frame)
        
        self.frame_count += 1
        
        # Switch scenarios every 300 frames (10 seconds at 30 FPS)
        if self.frame_count % 300 == 0:
            self.current_scenario = (self.current_scenario + 1) % len(self.scenarios)
            print(f"Switching to scenario: {scenario_func.__name__}")
        
        return frame
    
    def straight_road(self, frame):
        """Generate straight road with lane markings"""
        # Road surface
        road_color = (80, 80, 80)
        cv2.rectangle(frame, (0, self.height//2), (self.width, self.height), road_color, -1)
        
        # Lane markings
        lane_width = 200
        center_x = self.width // 2
        
        # Left lane line
        left_x = center_x - lane_width
        cv2.line(frame, (left_x, self.height//2), (left_x, self.height), (255, 255, 255), 8)
        
        # Right lane line  
        right_x = center_x + lane_width
        cv2.line(frame, (right_x, self.height//2), (right_x, self.height), (255, 255, 255), 8)
        
        # Center dashed line
        for y in range(self.height//2, self.height, 40):
            cv2.line(frame, (center_x, y), (center_x, min(y + 20, self.height)), 
                    (255, 255, 0), 4)
        
        return frame
    
    def curved_road(self, frame):
        """Generate curved road"""
        # Road surface
        road_color = (80, 80, 80)
        cv2.rectangle(frame, (0, self.height//2), (self.width, self.height), road_color, -1)
        
        # Curved lane markings
        curve_offset = int(100 * math.sin(self.frame_count * 0.02))
        
        # Draw curved lanes using polylines
        lane_points_left = []
        lane_points_right = []
        center_points = []
        
        for y in range(self.height//2, self.height, 10):
            progress = (y - self.height//2) / (self.height//2)
            x_offset = int(curve_offset * progress)
            
            center_x = self.width // 2 + x_offset
            left_x = center_x - 150
            right_x = center_x + 150
            
            lane_points_left.append([left_x, y])
            lane_points_right.append([right_x, y])
            center_points.append([center_x, y])
        
        # Draw lanes
        if len(lane_points_left) > 1:
            cv2.polylines(frame, [np.array(lane_points_left)], False, (255, 255, 255), 8)
            cv2.polylines(frame, [np.array(lane_points_right)], False, (255, 255, 255), 8)
            cv2.polylines(frame, [np.array(center_points)], False, (255, 255, 0), 4)
        
        return frame
    
    def road_with_obstacles(self, frame):
        """Generate road with moving obstacles"""
        frame = self.straight_road(frame)
        
        # Add moving vehicle obstacle
        obstacle_y = self.height - 200 - (self.frame_count * 2) % 300
        obstacle_x = self.width // 2 + 50
        
        if obstacle_y > self.height // 2:
            # Vehicle body
            cv2.rectangle(frame, (obstacle_x - 30, obstacle_y - 15), 
                         (obstacle_x + 30, obstacle_y + 15), (0, 0, 200), -1)
            # Vehicle outline
            cv2.rectangle(frame, (obstacle_x - 30, obstacle_y - 15), 
                         (obstacle_x + 30, obstacle_y + 15), (255, 255, 255), 2)
            
            # Add pedestrian
            ped_x = self.width // 2 - 100
            ped_y = self.height - 150
            if (self.frame_count // 10) % 60 < 30:  # Blinking pedestrian
                cv2.circle(frame, (ped_x, ped_y), 15, (0, 255, 0), -1)
                cv2.circle(frame, (ped_x, ped_y), 15, (255, 255, 255), 2)
        
        return frame
    
    def road_with_signs(self, frame):
        """Generate road with traffic signs"""
        frame = self.straight_road(frame)
        
        # Stop sign
        sign_x, sign_y = self.width // 4, self.height // 2 + 50
        # Octagonal stop sign
        pts = np.array([
            [sign_x - 20, sign_y - 10], [sign_x - 10, sign_y - 20],
            [sign_x + 10, sign_y - 20], [sign_x + 20, sign_y - 10],
            [sign_x + 20, sign_y + 10], [sign_x + 10, sign_y + 20],
            [sign_x - 10, sign_y + 20], [sign_x - 20, sign_y + 10]
        ], np.int32)
        cv2.fillPoly(frame, [pts], (0, 0, 255))
        cv2.polylines(frame, [pts], True, (255, 255, 255), 2)
        cv2.putText(frame, "STOP", (sign_x - 15, sign_y + 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Speed limit sign
        sign_x2, sign_y2 = 3 * self.width // 4, self.height // 2 + 80
        cv2.rectangle(frame, (sign_x2 - 25, sign_y2 - 20), 
                     (sign_x2 + 25, sign_y2 + 20), (255, 255, 255), -1)
        cv2.rectangle(frame, (sign_x2 - 25, sign_y2 - 20), 
                     (sign_x2 + 25, sign_y2 + 20), (0, 0, 0), 2)
        cv2.putText(frame, "50", (sign_x2 - 10, sign_y2 + 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return frame
    
    def complex_scenario(self, frame):
        """Complex scenario with multiple elements"""
        frame = self.curved_road(frame)
        
        # Add obstacle
        obstacle_y = self.height - 180
        obstacle_x = self.width // 2 + 30 + int(50 * math.sin(self.frame_count * 0.03))
        cv2.rectangle(frame, (obstacle_x - 25, obstacle_y - 12), 
                     (obstacle_x + 25, obstacle_y + 12), (200, 100, 0), -1)
        
        # Add yield sign
        sign_x, sign_y = self.width // 6, self.height // 2 + 60
        triangle = np.array([[sign_x, sign_y - 20], [sign_x - 20, sign_y + 15], 
                           [sign_x + 20, sign_y + 15]], np.int32)
        cv2.fillPoly(frame, [triangle], (0, 255, 255))
        cv2.polylines(frame, [triangle], True, (255, 255, 255), 2)
        
        return frame

def demonstrate_synthetic_environment():
    """Run demonstration using synthetic road environment"""
    
    print("Starting Synthetic Road Environment Demo")
    print("This demo generates artificial road scenarios to test all features")
    print("=" * 60)
    
    # Initialize components
    autonomous_system = AutonomousDrivingSystem()
    road_generator = SyntheticRoadGenerator()
    
    print("Scenarios will cycle through:")
    print("1. Straight Road - Basic lane detection")
    print("2. Curved Road - Steering control")
    print("3. Road with Obstacles - Obstacle detection and speed control")
    print("4. Road with Signs - Sign recognition")
    print("5. Complex Scenario - All features combined")
    print("\nPress 'q' to quit, 'n' for next scenario, 'p' to pause")
    
    paused = False
    frame_count = 0
    
    while True:
        if not paused:
            # Generate synthetic frame
            synthetic_frame = road_generator.generate_frame()
            frame_count += 1
            
            # Process through autonomous system
            processed_frame, vehicle_status = autonomous_system.process_frame(synthetic_frame)
            
            # Add demo information
            cv2.putText(processed_frame, "SYNTHETIC DEMO", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            scenario_name = road_generator.scenarios[road_generator.current_scenario].__name__
            cv2.putText(processed_frame, f"Scenario: {scenario_name}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.putText(processed_frame, f"Frame: {frame_count}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Display
            cv2.imshow('Synthetic Autonomous Driving Demo', processed_frame)
            
            # Console output
            if frame_count % 30 == 0:
                print(f"Scenario: {scenario_name}, "
                      f"Speed: {vehicle_status.current_speed:.1f} km/h, "
                      f"Steering: {vehicle_status.steering_angle:.1f}°, "
                      f"State: {autonomous_system.state.value}")
        
        # Handle input
        key = cv2.waitKey(33) & 0xFF  # ~30 FPS
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
        elif key == ord('n'):
            road_generator.current_scenario = (road_generator.current_scenario + 1) % len(road_generator.scenarios)
            road_generator.frame_count = 0
            print(f"Switched to: {road_generator.scenarios[road_generator.current_scenario].__name__}")
    
    cv2.destroyAllWindows()
    print("Synthetic demonstration completed")

if __name__ == "__main__":
    demonstrate_synthetic_environment()