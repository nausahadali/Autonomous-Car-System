import cv2
import numpy as np
import time
import math
from enum import Enum
from dataclasses import dataclass
from typing import List, Tuple, Optional
import threading
import queue

class CarState(Enum):
    STOPPED = "stopped"
    DRIVING = "driving"
    TURNING_LEFT = "turning_left"
    TURNING_RIGHT = "turning_right"
    EMERGENCY_BRAKE = "emergency_brake"
    PARKING = "parking"

class SignType(Enum):
    STOP = "stop"
    SPEED_LIMIT = "speed_limit"
    YIELD = "yield"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    NO_ENTRY = "no_entry"

@dataclass
class DetectedObject:
    type: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    distance: float

@dataclass
class LaneInfo:
    left_lane: Optional[np.ndarray]
    right_lane: Optional[np.ndarray]
    lane_center: Optional[Tuple[int, int]]
    lane_width: float
    deviation_angle: float

@dataclass
class VehicleStatus:
    current_speed: float
    target_speed: float
    steering_angle: float
    brake_pressure: float
    acceleration: float
    left_indicator: bool
    right_indicator: bool

class LaneDetector:
    def __init__(self):
        self.roi_vertices = np.array([[(0, 720), (550, 450), (750, 450), (1280, 720)]], dtype=np.int32)
    
    def detect_lanes(self, frame):
        """Detect lane lines using computer vision techniques"""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Apply ROI mask
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, self.roi_vertices, 255)
        masked_edges = cv2.bitwise_and(edges, mask)
        
        # Hough line detection
        lines = cv2.HoughLinesP(masked_edges, 2, np.pi/180, 100, 
                               minLineLength=40, maxLineGap=5)
        
        left_lines, right_lines = self._separate_lanes(lines, frame.shape)
        
        left_lane = self._average_slope_intercept(left_lines, frame.shape) if left_lines else None
        right_lane = self._average_slope_intercept(right_lines, frame.shape) if right_lines else None
        
        # Calculate lane center and deviation
        lane_center = None
        deviation_angle = 0
        lane_width = 0
        
        if left_lane is not None and right_lane is not None:
            # Calculate intersection points at bottom of frame
            y = frame.shape[0]
            left_x = int((y - left_lane[1]) / left_lane[0])
            right_x = int((y - right_lane[1]) / right_lane[0])
            
            lane_center = ((left_x + right_x) // 2, y)
            lane_width = abs(right_x - left_x)
            
            # Calculate deviation from center
            frame_center = frame.shape[1] // 2
            deviation = (lane_center[0] - frame_center) / frame.shape[1]
            deviation_angle = math.atan(deviation) * 180 / math.pi
        
        return LaneInfo(left_lane, right_lane, lane_center, lane_width, deviation_angle)
    
    def _separate_lanes(self, lines, shape):
        """Separate detected lines into left and right lanes"""
        left_lines = []
        right_lines = []
        
        if lines is None:
            return left_lines, right_lines
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 == 0:  # Avoid division by zero
                continue
            slope = (y2 - y1) / (x2 - x1)
            
            # Filter lines by slope
            if slope < -0.5:  # Left lane (negative slope)
                left_lines.append(line[0])
            elif slope > 0.5:  # Right lane (positive slope)
                right_lines.append(line[0])
        
        return left_lines, right_lines
    
    def _average_slope_intercept(self, lines, shape):
        """Calculate average slope and intercept for a set of lines"""
        if not lines:
            return None
        
        x_coords = []
        y_coords = []
        
        for line in lines:
            x1, y1, x2, y2 = line
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        
        if len(x_coords) < 2:
            return None
        
        # Fit a line using least squares
        poly = np.polyfit(y_coords, x_coords, 1)
        return poly  # [slope, intercept]

class SignRecognizer:
    def __init__(self):
        self.sign_cascade = cv2.CascadeClassifier()  # Would load trained cascade
        self.sign_templates = self._load_sign_templates()
    
    def _load_sign_templates(self):
        """Load sign templates for template matching"""
        # In a real implementation, this would load actual sign templates
        return {
            SignType.STOP: np.ones((50, 50, 3), dtype=np.uint8) * 255,
            SignType.SPEED_LIMIT: np.ones((50, 50, 3), dtype=np.uint8) * 128,
            SignType.YIELD: np.ones((50, 50, 3), dtype=np.uint8) * 64
        }
    
    def detect_signs(self, frame):
        """Detect traffic signs in the frame"""
        detected_signs = []
        
        # Convert to different color spaces for better detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Detect red circular signs (STOP, YIELD)
        red_signs = self._detect_red_signs(hsv)
        detected_signs.extend(red_signs)
        
        # Detect rectangular signs (SPEED LIMIT, etc.)
        rect_signs = self._detect_rectangular_signs(frame)
        detected_signs.extend(rect_signs)
        
        return detected_signs
    
    def _detect_red_signs(self, hsv_frame):
        """Detect red circular traffic signs"""
        # Define red color range in HSV
        lower_red1 = np.array([0, 50, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 50, 50])
        upper_red2 = np.array([180, 255, 255])
        
        # Create masks for red regions
        mask1 = cv2.inRange(hsv_frame, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv_frame, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)
        
        # Find contours
        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        signs = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if 500 < area < 5000:  # Filter by area
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                if 0.8 < aspect_ratio < 1.2:  # Nearly square/circular
                    signs.append({
                        'type': SignType.STOP,
                        'confidence': 0.7,
                        'bbox': (x, y, w, h),
                        'distance': self._estimate_distance(w, h)
                    })
        
        return signs
    
    def _detect_rectangular_signs(self, frame):
        """Detect rectangular traffic signs"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Edge detection for rectangular shapes
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        signs = []
        for contour in contours:
            # Approximate contour to polygon
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            if len(approx) == 4:  # Quadrilateral
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                area = cv2.contourArea(contour)
                
                if 1.2 < aspect_ratio < 2.0 and 1000 < area < 8000:
                    signs.append({
                        'type': SignType.SPEED_LIMIT,
                        'confidence': 0.6,
                        'bbox': (x, y, w, h),
                        'distance': self._estimate_distance(w, h)
                    })
        
        return signs
    
    def _estimate_distance(self, width, height):
        """Estimate distance to sign based on its size in pixels"""
        # Assuming known sign dimensions and camera parameters
        known_sign_width = 0.6  # meters
        focal_length = 800  # pixels (camera calibration dependent)
        
        if width > 0:
            distance = (known_sign_width * focal_length) / width
            return max(1.0, min(distance, 100.0))  # Clamp between 1-100m
        return 50.0  # Default distance

class ObstacleDetector:
    def __init__(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2()
        self.min_contour_area = 500
    
    def detect_obstacles(self, frame):
        """Detect obstacles using background subtraction and contour analysis"""
        # Background subtraction
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        obstacles = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_contour_area:
                x, y, w, h = cv2.boundingRect(contour)
                
                # Estimate obstacle type based on dimensions
                aspect_ratio = w / h
                obstacle_type = "vehicle" if aspect_ratio > 1.5 else "pedestrian"
                
                # Estimate distance (simplified)
                distance = self._estimate_obstacle_distance(y, h, frame.shape[0])
                
                obstacles.append(DetectedObject(
                    type=obstacle_type,
                    confidence=min(0.9, area / 10000),
                    bbox=(x, y, w, h),
                    distance=distance
                ))
        
        return obstacles
    
    def _estimate_obstacle_distance(self, y, height, frame_height):
        """Estimate distance based on object position and size"""
        # Objects lower in frame are generally closer
        normalized_y = y / frame_height
        base_distance = 50 * (1 - normalized_y)  # Further objects appear higher
        
        # Adjust based on object height (larger objects are closer)
        size_factor = max(0.5, min(2.0, height / 100))
        distance = base_distance / size_factor
        
        return max(1.0, min(distance, 100.0))

class SpeedController:
    def __init__(self):
        self.max_speed = 60  # km/h
        self.min_speed = 0
        self.current_speed = 0
        self.target_speed = 30
        self.acceleration_rate = 2.0  # km/h per second
        self.deceleration_rate = 5.0  # km/h per second
    
    def update_speed(self, obstacles, signs, lane_info, dt):
        """Update vehicle speed based on road conditions"""
        # Base speed control
        new_target_speed = self.max_speed
        
        # Adjust for obstacles
        for obstacle in obstacles:
            if obstacle.distance < 20:  # Within 20 meters
                if obstacle.distance < 5:
                    new_target_speed = 0  # Emergency stop
                else:
                    # Reduce speed based on distance
                    speed_reduction = max(0, 50 - obstacle.distance * 2)
                    new_target_speed = min(new_target_speed, self.max_speed - speed_reduction)
        
        # Adjust for traffic signs
        for sign in signs:
            if sign['type'] == SignType.STOP and sign['distance'] < 30:
                new_target_speed = 0
            elif sign['type'] == SignType.SPEED_LIMIT and sign['distance'] < 50:
                new_target_speed = min(new_target_speed, 50)  # Assume 50 km/h limit
        
        # Adjust for lane conditions
        if lane_info and abs(lane_info.deviation_angle) > 15:
            # Reduce speed on sharp curves
            new_target_speed = min(new_target_speed, 30)
        
        self.target_speed = new_target_speed
        
        # Smooth speed changes
        speed_diff = self.target_speed - self.current_speed
        if speed_diff > 0:
            # Accelerate
            speed_change = min(speed_diff, self.acceleration_rate * dt)
        else:
            # Decelerate
            speed_change = max(speed_diff, -self.deceleration_rate * dt)
        
        self.current_speed = max(self.min_speed, 
                                min(self.max_speed, self.current_speed + speed_change))
        
        return self.current_speed

class SteeringController:
    def __init__(self):
        self.steering_angle = 0  # degrees
        self.max_steering_angle = 30
        self.steering_sensitivity = 0.5
    
    def calculate_steering(self, lane_info, target_point=None):
        """Calculate steering angle based on lane information"""
        if lane_info is None or lane_info.lane_center is None:
            return self.steering_angle
        
        # PID-like controller for lane keeping
        deviation = lane_info.deviation_angle
        
        # Calculate desired steering angle
        desired_angle = -deviation * self.steering_sensitivity
        
        # Limit steering angle
        desired_angle = max(-self.max_steering_angle, 
                           min(self.max_steering_angle, desired_angle))
        
        # Smooth steering changes
        angle_diff = desired_angle - self.steering_angle
        self.steering_angle += angle_diff * 0.3  # Smooth factor
        
        return self.steering_angle

class IndicatorManager:
    def __init__(self):
        self.left_indicator = False
        self.right_indicator = False
        self.indicator_start_time = 0
        self.indicator_duration = 3.0  # seconds
    
    def update_indicators(self, steering_angle, lane_change_intent=None):
        """Update turn indicators based on steering and intent"""
        current_time = time.time()
        
        # Auto-disable indicators after duration
        if (current_time - self.indicator_start_time) > self.indicator_duration:
            self.left_indicator = False
            self.right_indicator = False
        
        # Activate indicators based on steering
        if steering_angle > 15 and not self.right_indicator:
            self.right_indicator = True
            self.left_indicator = False
            self.indicator_start_time = current_time
        elif steering_angle < -15 and not self.left_indicator:
            self.left_indicator = True
            self.right_indicator = False
            self.indicator_start_time = current_time
        
        # Manual lane change intent
        if lane_change_intent == "left":
            self.left_indicator = True
            self.right_indicator = False
            self.indicator_start_time = current_time
        elif lane_change_intent == "right":
            self.right_indicator = True
            self.left_indicator = False
            self.indicator_start_time = current_time

class AutonomousDrivingSystem:
    def __init__(self):
        self.state = CarState.STOPPED
        self.lane_detector = LaneDetector()
        self.sign_recognizer = SignRecognizer()
        self.obstacle_detector = ObstacleDetector()
        self.speed_controller = SpeedController()
        self.steering_controller = SteeringController()
        self.indicator_manager = IndicatorManager()
        
        self.vehicle_status = VehicleStatus(
            current_speed=0, target_speed=0, steering_angle=0,
            brake_pressure=0, acceleration=0,
            left_indicator=False, right_indicator=False
        )
        
        self.last_update_time = time.time()
        self.emergency_stop = False
        
    def process_frame(self, frame):
        """Main processing function for each video frame"""
        current_time = time.time()
        dt = current_time - self.last_update_time
        self.last_update_time = current_time
        
        # 1. Detect lanes
        lane_info = self.lane_detector.detect_lanes(frame)
        
        # 2. Recognize traffic signs
        detected_signs = self.sign_recognizer.detect_signs(frame)
        
        # 3. Detect obstacles
        obstacles = self.obstacle_detector.detect_obstacles(frame)
        
        # 4. Update vehicle state based on detections
        self._update_vehicle_state(lane_info, detected_signs, obstacles, dt)
        
        # 5. Generate visualization
        visualization = self._create_visualization(frame, lane_info, detected_signs, obstacles)
        
        return visualization, self.vehicle_status
    
    def _update_vehicle_state(self, lane_info, signs, obstacles, dt):
        """Update vehicle state based on sensor inputs"""
        # Check for emergency conditions
        emergency = any(obs.distance < 3 for obs in obstacles)
        
        if emergency and not self.emergency_stop:
            self.state = CarState.EMERGENCY_BRAKE
            self.emergency_stop = True
        elif not emergency and self.emergency_stop:
            self.emergency_stop = False
            self.state = CarState.DRIVING
        
        # Update speed
        if self.state != CarState.EMERGENCY_BRAKE:
            current_speed = self.speed_controller.update_speed(obstacles, signs, lane_info, dt)
            self.vehicle_status.current_speed = current_speed
            self.vehicle_status.target_speed = self.speed_controller.target_speed
        else:
            self.vehicle_status.current_speed = 0
            self.vehicle_status.target_speed = 0
        
        # Update steering
        steering_angle = self.steering_controller.calculate_steering(lane_info)
        self.vehicle_status.steering_angle = steering_angle
        
        # Update indicators
        self.indicator_manager.update_indicators(steering_angle)
        self.vehicle_status.left_indicator = self.indicator_manager.left_indicator
        self.vehicle_status.right_indicator = self.indicator_manager.right_indicator
        
        # Calculate brake and acceleration
        speed_diff = self.vehicle_status.target_speed - self.vehicle_status.current_speed
        if speed_diff < 0 or self.emergency_stop:
            self.vehicle_status.brake_pressure = min(1.0, abs(speed_diff) / 20)
            self.vehicle_status.acceleration = 0
        else:
            self.vehicle_status.brake_pressure = 0
            self.vehicle_status.acceleration = min(1.0, speed_diff / 30)
    
    def _create_visualization(self, frame, lane_info, signs, obstacles):
        """Create visualization overlay on the frame"""
        vis_frame = frame.copy()
        
        # Draw lanes
        if lane_info and lane_info.left_lane is not None:
            self._draw_lane(vis_frame, lane_info.left_lane, (0, 255, 0))
        if lane_info and lane_info.right_lane is not None:
            self._draw_lane(vis_frame, lane_info.right_lane, (0, 255, 0))
        
        # Draw lane center
        if lane_info and lane_info.lane_center:
            cv2.circle(vis_frame, lane_info.lane_center, 10, (255, 0, 0), -1)
        
        # Draw obstacles
        for obstacle in obstacles:
            x, y, w, h = obstacle.bbox
            color = (0, 0, 255) if obstacle.distance < 10 else (0, 255, 255)
            cv2.rectangle(vis_frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(vis_frame, f"{obstacle.type}: {obstacle.distance:.1f}m",
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw traffic signs
        for sign in signs:
            x, y, w, h = sign['bbox']
            cv2.rectangle(vis_frame, (x, y), (x + w, y + h), (255, 255, 0), 2)
            cv2.putText(vis_frame, f"{sign['type'].value}: {sign['distance']:.1f}m",
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        # Draw status information
        self._draw_status_overlay(vis_frame)
        
        return vis_frame
    
    def _draw_lane(self, frame, lane_params, color):
        """Draw lane line on frame"""
        if lane_params is None:
            return
        
        slope, intercept = lane_params
        y1 = frame.shape[0]
        y2 = int(frame.shape[0] * 0.6)
        x1 = int((y1 - intercept) / slope) if slope != 0 else 0
        x2 = int((y2 - intercept) / slope) if slope != 0 else 0
        
        # Ensure coordinates are within frame bounds
        x1 = max(0, min(frame.shape[1] - 1, x1))
        x2 = max(0, min(frame.shape[1] - 1, x2))
        
        cv2.line(frame, (x1, y1), (x2, y2), color, 3)
    
    def _draw_status_overlay(self, frame):
        """Draw vehicle status information on frame"""
        overlay_height = 150
        overlay = np.zeros((overlay_height, frame.shape[1], 3), dtype=np.uint8)
        
        # Status text
        status_text = [
            f"State: {self.state.value}",
            f"Speed: {self.vehicle_status.current_speed:.1f} km/h (Target: {self.vehicle_status.target_speed:.1f})",
            f"Steering: {self.vehicle_status.steering_angle:.1f}°",
            f"Brake: {self.vehicle_status.brake_pressure:.2f} | Accel: {self.vehicle_status.acceleration:.2f}",
            f"Indicators: L={self.vehicle_status.left_indicator} R={self.vehicle_status.right_indicator}"
        ]
        
        for i, text in enumerate(status_text):
            cv2.putText(overlay, text, (10, 25 + i * 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Indicator lights
        if self.vehicle_status.left_indicator:
            cv2.circle(overlay, (frame.shape[1] - 100, 30), 15, (0, 255, 255), -1)
            cv2.putText(overlay, "L", (frame.shape[1] - 105, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        if self.vehicle_status.right_indicator:
            cv2.circle(overlay, (frame.shape[1] - 50, 30), 15, (0, 255, 255), -1)
            cv2.putText(overlay, "R", (frame.shape[1] - 55, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Combine overlay with frame
        frame[-overlay_height:] = cv2.addWeighted(
            frame[-overlay_height:], 0.7, overlay, 0.3, 0
        )

# Example usage and testing
def main():
    """Main function to demonstrate the autonomous driving system"""
    # Initialize the system
    autonomous_system = AutonomousDrivingSystem()
    
    # For demo purposes, create a simple test scenario
    # In a real implementation, this would connect to camera feeds
    
    print("Autonomous Driving System Initialized")
    print("=" * 50)
    print("Features included:")
    print("- Lane Detection")
    print("- Traffic Sign Recognition")
    print("- Obstacle Detection")
    print("- Speed Control")
    print("- Steering Control")
    print("- Indicator Management")
    print("- Emergency Braking")
    print("=" * 50)
    
    # Simulate processing (would normally be a camera feed)
    try:
        # This would normally be: cap = cv2.VideoCapture(0)
        print("System ready for processing video frames...")
        print("In a real implementation, connect to:")
        print("- Camera feed: cv2.VideoCapture(0)")
        print("- Process each frame with: autonomous_system.process_frame(frame)")
        print("- Display results and vehicle status")
        
        # Demo vehicle status
        print("\nDemo Vehicle Status:")
        print(f"Current State: {autonomous_system.state.value}")
        print(f"Speed Controller Max Speed: {autonomous_system.speed_controller.max_speed} km/h")
        print(f"Steering Range: ±{autonomous_system.steering_controller.max_steering_angle}°")
        
    except KeyboardInterrupt:
        print("\nSystem shutdown requested...")
    
    print("Autonomous Driving System Terminated")

if __name__ == "__main__":
    main()