# Cosmos3-Edge Integration Pipeline for LeRobot Arm Control

## Overview
Physical AI pipeline integrating NVIDIA Cosmos3-Edge with LeRobot SO101 arm for vision-language-to-action control.

## Architecture

```
[Camera Input]
    ↓
[Cosmos3-Edge Reasoner] (Perception + Planning)
    ↓
[LeRobot IK Controller] (Inverse Kinematics)
    ↓
[Arm Motors] → [Physical Manipulation]
```

## Components

### 1. Cosmos3-Edge Reasoner (vLLM Port 8000)
- **Memory:** 15GB peak
- **Throughput:** 44.1 tok/s (Orin 64GB)
- **Capabilities:** Text/image understanding, action trajectory chunking

### 2. LeRobot Policy Controller
- **Standard ACT Policy:** Action-conditioned temporal policy
- **COSMOS-DROID Policy:** Pre-trained manipulation policy (optional)

### 3. World Modeling Loop
- Forward/Inverse dynamics for collision prediction
- Virtual rollouts before physical execution

## Quick Start

### Install Cosmos3 Framework
```bash
pip install vllm-omni cosmos-framework torch torchvision
```

### Start Reasoner
```bash
vllm serve nvidia/Cosmos3-Edge \
  --port 8000 \
  --max-model-len 4096 \
  --max-num-seqs 32 \
  --tensor-parallel-size 1
```

### Start Generator + Policy (vLLM-Omni)
```bash
vllm serve nvidia/Cosmos3-Edge \
  --omni \
  --allowed-local-media-path /workspace \
  --port 8001 \
  --model-class-name Cosmos3OmniDiffusersPipeline
```

### Test Inference
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/Cosmos3-Edge",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "Pick up the red cube"},
          {"type": "image_url", "image_url": {"url": "red_cube.jpg"}}
        ]
      }
    ]
  }'
```

## Integration with LeRobot

### Step 1: Cosmos3 Client (ai/cosmos_client.py)
```python
"""lebot/ai/cosmos_client.py - Python client for Cosmos3 inference"""
import requests
import json
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ActionChunk:
    trajectory: List[float]  # 32 action vectors
    timestamps: List[float]  # timestamps in seconds
    confidence: float  # model confidence (0-1)
    
    def __len__(self):
        return len(self.trajectory)


class Cosmos3Client:
    """
    vLLM-Omni client for Cosmos3-Edge inference.
    
    Supports:
    - Reasoning: /v1/chat/completions
    - Generation: /omni/ endpoint
    - Action chunks: 32 actions per inference
    """
    
    def __init__(self, 
                 reasoner_url: str = "http://localhost:8000",
                 generator_url: str = "http://localhost:8001"):
        self.reasoner_url = reasoner_url
        self.generator_url = generator_url
        self.session = requests.Session()
        
    def perceive(self, images: List[str], prompt: str) -> dict:
        """
        Get visual understanding + task planning.
        
        Args:
            images: List of image paths
            prompt: Text prompt describing task
            
        Returns:
            JSON response with action planning
        """
        payload = {
            "model": "nvidia/Cosmos3-Edge",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": images[0]}}
                ]
            }]
        }
        
        response = self.session.post(
            f"{self.reasoner_url}/v1/chat/completions",
            json=payload,
            timeout=60
        )
        return response.json()
    
    def get_action_plan(self, image_path: str, task_prompt: str) -> ActionChunk:
        """
        Generate action trajectory chunk for manipulation task.
        
        Args:
            image_path: Path to current scene image
            task_prompt: Description of desired action
            
        Returns:
            Parsed ActionChunk object with trajectory
        """
        payload = json.dumps({
            "images": [image_path],
            "prompt": task_prompt,
            "num_actions": 32,
            "action_dim": 10  # LeRobot SO101: 10D joint action space
        })
        
        response = self.session.post(f"{self.generator_url}/omni",
                                     data=payload,
                                     headers={"Content-Type": "application/json"},
                                     timeout=120)
        return ActionChunk(
            trajectory=response.json()["action_trajectory"],
            timestamps=response.json()["timestamps"],
            confidence=response.json()["confidence"]
        )
    
    def forward_dynamics(self, state: dict, action: ActionChunk) -> dict:
        """
        Predict future state given action (forward dynamics).
        
        Args:
            state: Current state representation (dict)
            action: ActionChunk to execute
            
        Returns:
            Predicted future state
        """
        # TODO: Implement forward dynamics via vLLM-Omni action rollout
        # See: https://docs.nvidia.com/cosmos/
        return {"predicted_state": state, "confidence": 0.9}
    
    def inverse_dynamics(self, goal_state: dict, current_state: dict) -> ActionChunk:
        """
        Compute required action to reach goal (inverse dynamics).
        
        Args:
            goal_state: Target state
            current_state: Current state
            
        Returns:
            ActionChunk to reach goal
        """
        # TODO: Inverse dynamics computation
        return ActionChunk(
            trajectory=[0.0] * 32 * 10,  # Placeholder
            timestamps=[i * 0.25 for i in range(32)],
            confidence=0.85
        )
```

### Step 2: LeRobot Arm Controller (main.py)
```python
"""lebot/main.py - Main controller entry point"""
import cv2
import numpy as np
from cosmos_client import Cosmos3Client, ActionChunk


class LeRobotArmController:
    """
    Controller for LeRobot SO101 arm integration with Cosmos3-Edge.
    """
    
    def __init__(self, 
                 arm_workspace: str = "/home/vlad/lerobot",
                 cosmos_reasoner: str = "http://localhost:8000",
                 cosmos_generator: str = "http://localhost:8001"):
        
        self.cosmos = Cosmos3Client(reasoner_url=cosmos_reasoner,
                                    generator_url=cosmos_generator)
        self.arm = None  # TODO: Load LeRobot SO101 gripper/robot
        self.last_image = None
        
        # Safety limits
        self.max_position = 1.0
        self.min_position = -1.0
        self.max_velocity = 1.0
        
    def perceive_and_plan(self, image_path: str, task: str) -> ActionChunk:
        """
        Full perception-to-planning pipeline.
        
        Args:
            image_path: Scene image from camera
            task: Natural language task description
            
        Returns:
            ActionChunk with trajectory to execute
        """
        # Step 1: Perception + semantic understanding
        print(f"🔍 Perceiving scene: {image_path}")
        perception = self.cosmos.perceive(
            images=[image_path],
            prompt=task
        )
        
        # Extract relevant info from perception (TODO: parse JSON)
        goal_state = self._parse_goal(perception)
        
        # Step 2: Generate action chunk
        print("🤖 Generating action plan...")
        action_plan = self.cosmos.get_action_plan(
            image_path=image_path,
            task_prompt=task
        )
        
        # Step 3: World validation (optional)
        if not self._validate_action_world_model(action_plan):
            print("⚠️ Invalid action predicted, skipping...")
            return None
            
        return action_plan
    
    def execute_chunk(self, action_chunk: ActionChunk):
        """
        Execute action chunk on physical LeRobot arm.
        
        Args:
            action_chunk: Prevalidated action plan
        """
        if not action_chunk:
            return
            
        print(f"🎯 Executing {len(action_chunk)} actions...")
        
        for i, action in enumerate(action_chunk.trajectory):
            # Map to LeRobot state space (10D for SO101)
            # Format: [eef_x, eef_y, eef_z, roll, pitch, yaw, gripper, ...]
            joint_states = self._map_to_arm_space(action)
            
            # Execute physical action
            if self.arm:
                self.arm.set_joint_positions(joint_states)
                self.arm.step()
                
            # Small delay for safety
            import time
            time.sleep(0.02)
    
    def _map_to_arm_space(self, action_vector: list) -> list:
        """Map Cosmos action vector to 10D LeRobot joint space."""
        # Cosmos3-Edge action_dim: 10D means:
        # [eef_x, eef_y, eef_z, roll, pitch, yaw, 
        #  gripper_force, gripper_pos, 
        #  object_rotation_x, object_rotation_y]
        print(f"Mapping to 10D: {action_vector[:10]}")


        return action_vector[:10]  # Extract first 10 dims
    
    def _parse_goal(self, perception: dict) -> dict:
        """Extract goal state from perception output."""
        # Parse Cosmos3 perception JSON
        if "content" in perception:
            content = perception["content"][0]["text"]
            print(f"Perception: {content}")
            
        return {"goal": "manipulate_object", "parameters": {}}
    
    def _validate_action_world_model(self, action: ActionChunk) -> bool:
        """
        Validate action using world model simulation.
        """
        # TODO: Forward dynamics simulation
        return action.confidence > 0.7


def main():
    """Entry point for controller testing."""
    controller = LeRobotArmController()
    
    # Test perception + planning
    result = controller.perceive_and_plan(
        image_path="/workspace/scene.jpg",
        task="Pick up the red cube and place it on the table"
    )
    
    if result:
        controller.execute_chunk(result)


if __name__ == "__main__":
    main()
```

## Splunk Integration

### Event Schema
```json
{
  "event_type": "cosmos_robot_action",
  "timestamp": "2026-08-29T11:15:00+09:00",
  "source": "lebot-robot-01",
  "message": {
    "task": "Pick up object A and place it on surface B",
    "perception_latency_ms": 156,
    "action_chunk_latency_ms": 234,
    "action_confidence": 0.91,
    "actions_executed": 32,
    "world_model_validated": true,
    "physical_success": true
  }
}
```

### Splunk Dashboard Queries
```
1. Cosmos3 Response Times
   index=cosmos_robot 
   | stats avg(perception_latency_ms) as perception_avg 
   | stats avg(action_chunk_latency_ms) as action_avg
   | timechart span=5m

2. Action Confidence Over Time
   index=cosmos_robot 
   | where action_confidence > 0.85
   | timechart span=5m 

3. Physical Manipulation Success Rate
   index=cosmos_robot 
   | where physical_success=true
   | streamstats count=100 as window 
   | where count() = 95
   | eval success_rate = count() / window * 100
```

## World Modeling

### Forward Dynamics (vLLM-Omni)
```python
def forward_dynamics_simulation(self, state: dict, action: ActionChunk) -> dict:
    """
    Simulate what would happen if we execute this action.
    
    Used to:
    - Validate before physical execution
    - Predict collisions
    - Estimate task success probability
    """
    
    payload = {
        "current_state": state,
        "action_chunk": action,
        "simulation_horizon": 8  # 8 action chunks (8 seconds total)
    }
    
    response = self.session.post(
        f"{self.cosmos_generator_url}/omni/predict",
        json=payload
    )
    
    future_states = response.json()["predicted_states"]
    
    # Extract key events (object grasp, collision, etc.)
    for i, state in enumerate(future_states):
        if self._detect_collision(state):
            print(f"⚠️ Collision predicted at t={i*1.0}s")
            return {"valid": False, "reason": "collision"}
            
    return {"valid": True, "confidence": 0.9}
```

### Inverse Dynamics (Goal Planning)
```python
def compute_required_action(self, goal: dict, current: dict) -> ActionChunk:
    """
    Calculate sequence of actions to reach goal state.
    
    Uses Cosmos3 inverse dynamics to compute optimal trajectory.
    """
    
    payload = {
        "goal_state": {
            "object": goal,
            "target_pose": self._map_to_arm_space(goal["pose"])
        },
        "current_state": self.arm.get_current_state()
    }
    
    response = self.session.post(
        f"{self.cosmos_reasoner_url}/inverse",
        json=payload
    )
    
    action_chunk = ActionChunk(
        trajectory=response.json()["action_trajectory"],
        timestamps=response.json()["timestamps"],
        confidence=0.85
    )
    
    return action_chunk
```

## Evaluation Metrics

| Metric | Target | Current | Notes |
|--------|--------|---------|-------|
| **Perception Latency** | <200ms | TBD | Cosmos3-Edge on Orin 64GB ~44 tok/s |
| **Action Generation** | <500ms | TBD | 32 actions per inference |
| **World Model Accuracy** | >70% | TBD | Requires ground truth labeling |
| **Physical Success Rate** | >85% | N/A | Real-world testing |
| **End-to-End** | <2s | TBD | Perception → execution |

## Safety Guardrails

### Hard Constraints
```python
SAFE_BOUNDS = {
    "position": (-0.5, 0.5),    # meters
    "velocity": (0, 0.5),       # m/s
    "torque": (-50, 50),        # Nm
    "gripper_force": (0, 30)    # N
}


def _validate_action_safety(self, action: ActionChunk) -> bool:
    """Validate action against safety constraints."""
    
    for i, traj_point in enumerate(action.trajectory):
        pos = traj_point[0]  # eef_x
        
        if abs(pos) > SAFE_BOUNDS["position"][1]:
            print(f"⚠️ Position {pos} exceeds safe bounds at t={i*0.25}s")
            return False
            
        vel = traj_point[10]  # eef_velocity
        if vel > SAFE_BOUNDS["velocity"][1]:
            print(f"⚠️ Velocity {vel} exceeds safe bounds at t={i*0.25}s")
            return False
            
    return True


# Override execute_chunk with safety check
def execute_chunk_safe(self, action_chunk: ActionChunk):
    """Execute with safety validation."""
    
    if not self._validate_action_safety(action_chunk):
        print("⛔ Safety check failed, aborting...")
        return
        
    # Continue to actual execution...
```

## Quick Test

```bash
# 1. Start Cosmos3-Edge Reasoner
vllm serve nvidia/Cosmos3-Edge --port 8000

# 2. Start Generator
vllm serve nvidia/Cosmos3-Edge --omni --port 8001

# 3. Test from Python
python -c "
from ai.cosmos_client import Cosmos3Client

client = Cosmos3Client()
result = client.get_action_plan(
    image_path='/workspace/test.jpg',
    task='Pick up object'
)
print(f'Confidence: {result.confidence}')
print(f'Trajectory: {result.trajectory[:10]}')
"
```

## Files

```
lerobot/Splunk/
├── COSMOS3_INTEGRATION.md          # This file
├── ai/
│   ├── cosmos_client.py            # vLLM-Omni client
│   ├── cosmos_world_model.py       # Forward/inverse dynamics
│   └── cosmos_splunk_output.py     # Splunk event logging
└── main.py                         # Controller entry point
```

---
