# Cup-Pour VLA — SmolVLA + LeRobot

A Vision-Language-Action application that uses **SmolVLA** to detect two cups via a robot's camera and autonomously pick up one cup and pour its contents into the other.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     main.py (Control Loop)                      │
│                                                                 │
│   ┌─────────────┐     ┌──────────────┐     ┌────────────────┐  │
│   │  config.py   │────▶│ robot_setup  │────▶│  SO100Follower │  │
│   │  (settings)  │     │  (hardware)  │     │  + OpenCV Cam  │  │
│   └──────┬───────┘     └──────────────┘     └────────────────┘  │
│          │                                                      │
│          ▼                                                      │
│   ┌──────────────┐     ┌──────────────┐                         │
│   │policy_loader  │────▶│  SmolVLA x2  │  ← HF Hub checkpoints │
│   │  (loading)   │     │  det + pour  │                         │
│   └──────┬───────┘     └──────────────┘                         │
│          │                                                      │
│          ▼                                                      │
│   ┌──────────────┐     ┌──────────────┐                         │
│   │state_machine │────▶│  inference   │  ← build_inference_frame│
│   │  (FSM)       │     │  (core)      │    select_action        │
│   └──────────────┘     └──────────────┘    make_robot_action    │
└─────────────────────────────────────────────────────────────────┘
```

### State Machine

```
IDLE → DETECTING → PICKING → POURING → DONE
                                         ↓
                                      (reset)
                                         ↓
                                       IDLE
```

## Prerequisites

| Requirement          | Version   | Notes                                      |
|----------------------|-----------|--------------------------------------------|
| **Python**           | ≥ 3.10    | 3.11 or 3.12 recommended                  |
| **CUDA** (optional)  | ≥ 11.8    | For GPU inference; CPU works but is slow   |
| **Git**              | any       | For cloning                                |
| **uv** (recommended) | latest    | Faster than pip; or use pip directly       |

## Setup on Windows

### 1. Clone and enter the project

```powershell
cd C:\Users\rampa\lerobot-project-code
```

### 2. Create a virtual environment

Using **uv** (recommended):
```powershell
# Install uv if you don't have it
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Create venv and install dependencies
uv venv .venv
.venv\Scripts\activate
uv pip install -e ".[dev]"
```

Or using **pip**:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

### 3. Install PyTorch with CUDA (if you have an NVIDIA GPU)

```powershell
# Check your CUDA version first:
nvidia-smi

# Install the matching PyTorch (example for CUDA 12.1):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

If you **don't** have a GPU, PyTorch CPU will work — just set `--device cpu` when running.

### 4. Verify installation

```powershell
python test_pipeline.py
```

You should see all three checks pass (config, imports, mock inference).

## Running the Application

### Full robot mode (requires connected SO-100 + camera)

```powershell
python main.py
```

Common overrides:
```powershell
# Use a specific COM port and camera
python main.py --robot-port COM5 --camera-index 1

# Force CPU inference
python main.py --device cpu

# Use custom policy checkpoints
python main.py ^
  --detection-policy ./checkpoints/cup_detection ^
  --pour-policy ./checkpoints/cup_pour
```

### Dry-run mode (camera-only, no robot)

Opens a live camera window for testing — no robot connection needed:
```powershell
python main.py --dry-run
```
Press `q` to quit the camera window.

## Configuration

All settings are in [`config.py`](config.py). Key parameters:

| Parameter                  | Default                                    | Description                        |
|----------------------------|--------------------------------------------|------------------------------------|
| `detection_policy_id`      | `your-hf-username/cup-detection-smolvla`   | HF Hub ID for detection model      |
| `pick_and_pour_policy_id`  | `your-hf-username/cup-pick-pour-smolvla`   | HF Hub ID for pick-pour model      |
| `robot_port`               | `COM3`                                     | Serial port for SO-100             |
| `camera_index`             | `0`                                        | OpenCV camera device index         |
| `device`                   | `cuda`                                     | Inference device                   |
| `max_pour_steps`           | `300`                                      | Max steps for pick+pour            |
| `control_frequency_hz`     | `30.0`                                     | Control loop frequency             |

## What You Need to Train / Provide

This scaffold uses **placeholder policy Hub IDs**. You need to:

1. **Collect a dataset** of cup-pouring demonstrations using LeRobot's recording tools:
   ```powershell
   uv run lerobot-record ^
     --robot.type=so100_follower --robot.port=COM3 ^
     --teleop.type=so100_leader --teleop.port=COM4 ^
     --dataset.repo_id=your-username/cup-pour-demos ^
     --fps=30 --num_episodes=50
   ```

2. **Train the SmolVLA policy** on your dataset:
   ```powershell
   uv run lerobot-train ^
     --policy.type=smolvla ^
     --dataset.repo_id=your-username/cup-pour-demos ^
     --output_dir=outputs/cup_pour_policy
   ```

3. **Update `config.py`** with your trained model's Hub ID or local checkpoint path.

### About the Detection Policy

The scaffold includes a separate "detection" policy slot, but in practice you have several options:

- **Option A**: Fine-tune a SmolVLA to output a binary signal (as scaffolded)
- **Option B**: Use the SmolVLM backbone directly for VQA (text generation) — call `model.vlm.generate()` 
- **Option C**: Use a dedicated vision model (YOLO, OWL-ViT) for object detection
- **Option D**: Skip detection entirely and trigger the pour policy manually or via a button

## Project Structure

```
cup-pour-vla/
├── pyproject.toml       # Dependencies & project metadata
├── config.py            # All tunable parameters
├── robot_setup.py       # Robot & camera initialization
├── policy_loader.py     # SmolVLA model loading
├── inference.py         # Core inference (frame building, action selection)
├── state_machine.py     # FSM: IDLE → DETECTING → PICKING → POURING → DONE
├── main.py              # Entry point & control loop
├── test_pipeline.py     # Smoke tests
└── README.md            # This file
```

## Troubleshooting

| Issue                                  | Fix                                                                |
|----------------------------------------|--------------------------------------------------------------------|
| `ModuleNotFoundError: lerobot`         | Run `pip install -e ".[dev]"` or `pip install lerobot[smolvla]`    |
| `CUDA out of memory`                   | Use `--device cpu` or a smaller VLM backbone                      |
| `Serial port not found`               | Check Device Manager for the correct COM port number               |
| `Camera index out of range`           | Run `uv run lerobot-find-cameras` to discover available cameras    |
| `No module named 'lerobot.policies.smolvla'` | Install with extras: `pip install 'lerobot[smolvla]'`        |
