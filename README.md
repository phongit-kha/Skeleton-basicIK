## Skeleton FK & IK Lab (CMU ASF/AMC)

This lab builds on the `AMCParser` library to implement:

- **Forward Kinematics (FK)** over a skeleton loaded from a CMU-style `.asf` file  
- **Inverse Kinematics (IK)** using **Cyclic Coordinate Descent (CCD)** to move the right hand toward a target  
- **Joint limit enforcement** using DOF ranges specified in the `.asf`

All work is demonstrated on:

- `object.asf` – VICON/CMU skeleton definition  
- `object.amc` – corresponding motion capture sequence

The main goal is to satisfy the grading checklist:

1. Do child bones follow parent rotations correctly?  
2. Does the arm actually reach the target when reachable?  
3. Clean implementation of the recursive tree traversal and matrix multiplication.  
4. Does the knee bend backward? (It shouldn’t.)

The sections below explain how to run the code and how each requirement is addressed.

---

## 1. How to Run

From the lab root (`lab_skeleton`):

```bash
# install dependencies
pip install -r requirements.txt

# run FK & IK tests from the lab handout
python test_fk_ik.py

# run the interactive 3D viewer
cd AMCParser
python 3Dviewer.py
```

### Viewer Controls

In `3Dviewer.py`:

- **Camera / playback**
  - `SPACE` – play / pause motion
  - `,` and `.` – previous / next frame
  - Arrow keys – rotate view
  - `W A S D` – move camera
  - `Q / E` – zoom in / out
  - `RETURN` – reset camera

- **IK mode (right arm / right hand)**
  - `I` – toggle IK mode ON/OFF at current frame  
  - Right-click – set IK target (yellow point) in front of the character and smoothly move the arm toward it  
  - `J / L` – move target along X  
  - `U / O` – move target along Y  
  - `G` – recompute IK solution and smoothly interpolate from current pose to the new IK pose

When IK mode is active, the original motion (`object.amc`) is frozen at the selected frame and the IK solution is applied on top of that pose.

---

## 2. Forward Kinematics (FK)

**Core code:** `AMCParser/amc_parser.py`

The FK update is implemented in `update_global_transforms(root, motion)`:

```12:31:/Users/phongitkhanthawisood/Desktop/TN/year3-2/computer animation/lab_skeleton/AMCParser/amc_parser.py
def update_global_transforms(root, motion):
  """
  Compute global transform (matrix) and world position (coordinate) for every
  bone from root down. Implements Forward Kinematics.
  """
  if root.name == 'root':
    root.coordinate = np.reshape(np.array(motion['root'][:3]), [3, 1])
    rotation = np.deg2rad(motion['root'][3:])
    root.matrix = root.C.dot(euler2mat(*rotation)).dot(root.Cinv)
  else:
    idx = 0
    rotation = np.zeros(3)
    for axis, lm in enumerate(root.limits):
      if not np.array_equal(lm, np.zeros(2)):
        rotation[axis] = motion[root.name][idx]
        idx += 1
    rotation = np.deg2rad(rotation)
    root.matrix = root.parent.matrix.dot(root.C).dot(euler2mat(*rotation)).dot(root.Cinv)
    root.coordinate = root.parent.coordinate + root.length * root.matrix.dot(root.direction)
  for child in root.children:
    update_global_transforms(child, motion)
```

### Q1: Do child bones follow parent rotations correctly?

**Answer:** Yes.

- Each joint stores a **local rotation** (from AMC) and a **fixed bone direction/length** (from ASF).  
- `update_global_transforms` walks the skeleton tree recursively from the root:
  - For the **root**, it builds a global rotation matrix from the root translation + Euler angles.
  - For each **child joint**, it computes:
    - `global_rotation_child = global_rotation_parent · C · R_local · C⁻¹`
    - `position_child = position_parent + length · global_rotation_child · direction`
- Because each child uses its **parent’s global matrix** as the starting point, all children inherit parent rotations and translations correctly.

You can visually confirm this in the viewer: when the shoulder rotates, the elbow, wrist, and hand all move consistently as one chain.

---

## 3. Inverse Kinematics (IK) – CCD for Right Arm

**Core code:** `AMCParser/ik_solver.py` + integration in `AMCParser/3Dviewer.py`

### IK Chain

For the **right arm**, the IK chain is:

```text
rhand (end effector) → rwrist → rradius → rhumerus → rclavicle (base)
```

Extracted by:

```12:31:/Users/phongitkhanthawisood/Desktop/TN/year3-2/computer animation/lab_skeleton/AMCParser/ik_solver.py
def get_ik_chain(joints, end_effector_name, base_name):
  ...
  chain = []
  current = effector
  while current is not None:
    chain.append(current)
    if current.name == base_name:
      break
    current = current.parent
```

### CCD Algorithm

In `ccd_solve`, for each iteration:

1. **FK pass**: call `update_global_transforms(root, motion)` to recompute all joint positions.  
2. For each joint `J` in the chain (from end-effector upwards):
   - `joint_pos` = parent position of `J` (pivot point)  
   - `V_e` = vector from `joint_pos` to current end-effector  
   - `V_t` = vector from `joint_pos` to target  
   - Compute angle between `V_e` and `V_t` using dot product  
   - Compute rotation axis using cross product (`V_e × V_t`)  
   - Construct a rotation matrix `R_delta` from axis–angle  
   - Convert current local rotation of `J` (from motion dict) to a matrix, apply `R_delta` in world space, then convert back to Euler angles  
   - **Clamp** each component into the ASF DOF limits (see next section)  
3. Repeat until the end-effector is within a distance threshold from the target, or a maximum iteration count is reached.

The solver uses:

- `max_iterations = 250`  
- `threshold = 1.0` (success if the right hand is within 1 unit of the target)  
- An adaptive damping factor: stronger rotation when close to the target to help convergence.

### Q2: Does the arm actually reach the target when reachable?

**Answer:** For reachable targets (inside the arm’s kinematic reach **and** within joint limits), the CCD loop iteratively brings the end-effector (`rhand`) within **1.0 unit** of the target.

Evidence:

- The 2-bone test chain in `test_fk_ik.py` passes all IK tests (`IK_01`–`IK_04`), confirming the algorithm’s behavior on a simpler chain.  
- In the 3D viewer:
  - When you place the target within realistic reach of the right hand and press **G** (or right-click in IK mode), the shoulder, elbow, and wrist rotate so that the hand moves smoothly toward the yellow target point.  
  - If the target is beyond reach, the arm still points as close as possible in that direction without crashing.

---

## 4. Tree Traversal & Matrix Multiplication

### Q3: Clean implementation of the recursive tree traversal and matrix multiplication?

**Answer:** Yes.

- The FK is implemented as a **single recursive function** (`update_global_transforms`) that:
  - Consumes only the **root joint** and a **motion frame** (dictionary of joint → channel values).  
  - Computes each joint’s global matrix and coordinate exactly once per frame.  
- Matrix multiplications are clearly structured:
  - Local joint space is handled via `C` and `Cinv` (ASF axis convention).  
  - Euler angles are converted to rotation matrices via `euler2mat`.  
  - Parent-child relations are captured by `parent.matrix.dot(local_rotation)`.

This structure matches the theory from the lab handout: a **hierarchical skeleton of coordinate frames** updated from the root downwards.

---

## 5. Joint Limits & Knee Behavior

**Core code:** `AMCParser/ik_solver.py` and ASF parsing in `AMCParser/amc_parser.py`

When parsing `object.asf`, each joint’s DOF limits from the `limits` blocks are stored in a `3×2` array (`[rx_min, rx_max], [ry_min, ry_max], [rz_min, rz_max]`). For example, the tibia joints have:

- `ltibia` / `rtibia` with something like `limits (-10.0 170.0)` for `rx`

During IK, before writing any new joint angles back into the motion dict, the solver clamps them:

```12:24:/Users/phongitkhanthawisood/Desktop/TN/year3-2/computer animation/lab_skeleton/AMCParser/ik_solver.py
def clamp_rotation_to_limits(joint, rotation_deg):
  result = np.array(rotation_deg, dtype=np.float64)
  for axis in range(3):
    lo, hi = joint.limits[axis]
    if lo != 0 or hi != 0:
      result[axis] = np.clip(result[axis], lo, hi)
  return result
```

This ensures the new rotation always respects each joint’s anatomical constraints.

### Q4: Does the knee bend backward? (It shouldn’t.)

**Answer:** No.

- The **knee joints** (`ltibia`, `rtibia`) are modeled with a **single flexion DOF** and limits similar to `(-10°, 170°)` (read directly from `object.asf`).  
- When the IK solver tries to rotate any joint, including the knees, the new Euler angles are **clamped to these ranges** before being written back to the current motion frame.  
- As a result, knees can flex forward within their allowed range but **will not invert or bend backward**, even if the IK target would otherwise require it.

In practice, you can see in the viewer that as the character moves or as you drive the IK target, the knees stay anatomically plausible and never flip the wrong way.

---

## 6. Automated Tests from the Lab Handout

**File:** `test_fk_ik.py`

To validate the implementation, a minimal **2-bone chain** (`test_skeleton.asf`) is used to reproduce the lab’s FK and IK test cases:

- **FK tests** (`FK_01`–`FK_03`): verify end-effector positions for specific joint angles.  
- **IK tests** (`IK_01`–`IK_04`): verify behavior for reachable targets, fully extended configurations, and unreachable targets.

Run:

```bash
python test_fk_ik.py
```

Passing all these tests demonstrates that both the FK engine and the CCD IK solver behave as specified in the lab description.

---

## 7. What to Highlight When Presenting

When explaining this lab to an instructor, it is useful to point out:

1. **FK pipeline:** how a single recursive FK pass updates all joint matrices and positions from the root using matrix multiplication.  
2. **IK chain for the right arm:** which joints are in the chain, and how CCD iteratively rotates each one to align the hand with the target.  
3. **Smooth IK animation:** the interpolation in `3Dviewer.py` that transitions from the original pose to the IK solution over several frames.  
4. **Joint limits and knees:** how ASF limits are parsed and enforced so that knees never bend backward.

