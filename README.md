# Static Object Annotator

A PyQt/PySide6-based GUI for annotating the presence of static objects across video sequences, with SAM3 integration for click-to-segment.

---

## Setup

### 1. Core dependencies (required)
```bash
conda create -n annotator python=3.12
conda activate annotator
pip install PySide6 numpy pycocotools
```

### 2. SAM3 (optional — for auto-segmentation)
```bash
# Requires CUDA GPU with CUDA 12.6+
pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

git clone https://github.com/facebookresearch/sam3
cd sam3
pip install -e ".[notebooks]"
cd ..

# Authenticate with HuggingFace (request access first at https://huggingface.co/facebook/sam3)
hf auth login
```

### 3. Run
```bash
cd annotator
python main.py
```

---

## Data Structure

```
<root_dir>/
  extracted_data/
    <location_tag>/
      <sequence_id>/
        rgb/
          1700000001234.jpg    ← filename stem must contain ms-epoch timestamp
          1700000001400.jpg
          ...
  annotations/                 ← output (auto-created)
    <location_tag>/
      <location_tag>_annotations.json
```

---

## Workflow

### Opening a project
`File → Open Project` — pick your root directory, location tag, and which sequences to include.

### Creating tracks
1. Navigate to the frame where you first see an object.
2. Press **Ctrl+N** or click **＋ New Track** in the sidebar.
3. Give it a label (e.g. "chair", "backpack").

### Segmenting with SAM3
1. `SAM3 → Load SAM3 Model` (first time — takes ~30s).
2. Click **🖱 Click FG** in the control bar to enter prompt mode.
3. Click on the object in the canvas — SAM3 generates candidate masks.
4. Press **[** / **]** to cycle through mask granularities.
5. Press **A** (or **✔ Accept**) to accept the mask and add it as a POSITIVE observation.
6. Click **⟳ Propagate** to propagate the mask through the whole sequence.

### Manual annotation (no SAM3)
- Press **P** → marks current frame as **POSITIVE** (no mask stored).
- Press **N** → marks current frame as **NOT VISIBLE** (occluded or off-frame).
- Press **Delete** → removes the observation at the current frame.

### The 4 key timestamps
Each track has 4 boundary timestamps (visible in the sidebar info panel):

| Timestamp | Meaning | Can be null? |
|---|---|---|
| First observed | First POSITIVE observation | No |
| Last observed | Last POSITIVE observation | No |
| Last absent before | Last time the location was seen WITHOUT the object, prior to placement | Yes — null if object was there from the very first frame |
| First absent after | First time the location was seen WITHOUT the object, after removal | Yes — null if object was still there in the last frame |

To set "Last absent before": navigate to that frame, then click **📍** next to "Last absent before" in the sidebar.
To set "First absent after": same, using **📍** next to "First absent after".

### Track management
- **⊕ Merge**: combine two tracks into one (e.g. bridging across sequences or occlusions).
- **⊘ Split here**: split the selected track at the current frame into two separate instances.
- **✕ Delete**: remove the track entirely.

### Status strip
The thin colored bar at the bottom of the canvas shows per-frame annotation status for the selected track:
- 🟩 Green = POSITIVE observation
- 🟨 Yellow = NOT VISIBLE observation  
- ⬛ Dark = no observation yet
- White tick = current frame position

### Saving
`Ctrl+S` or **💾 Save** — saves to `<root>/annotations/<location_tag>/<location_tag>_annotations.json`.

---

## Output Format

```json
{
  "location_tag": "lab_room_a",
  "analyzed_sequences": ["seq_001", "seq_002"],
  "sequence_time_ranges": {
    "seq_001": [1700000000000, 1700000300000],
    "seq_002": [1700000400000, 1700000700000]
  },
  "tracks": [
    {
      "track_id": "uuid4",
      "label": "chair",
      "first_observed_ms": 1700000005000,
      "last_observed_ms":  1700000290000,
      "last_not_present_before_ms": 1700000001000,
      "first_not_present_after_ms": null,
      "contributing_sequences": ["seq_001"],
      "observations": [
        {
          "timestamp_ms": 1700000005000,
          "sequence_id": "seq_001",
          "frame_path": "/data/extracted_data/lab_room_a/seq_001/rgb/1700000005000.jpg",
          "obs_class": 1,
          "mask_rle": { "counts": "...", "size": [480, 640] }
        }
      ]
    }
  ]
}
```

`obs_class`: `1` = POSITIVE, `2` = NOT_VISIBLE

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `→` / `←` | Next / previous frame |
| `Space` | Play / pause |
| `P` | Mark POSITIVE (uses current candidate mask if available) |
| `N` | Mark NOT VISIBLE |
| `Delete` | Remove observation at current frame |
| `A` | Accept candidate mask → POSITIVE |
| `[` / `]` | Cycle mask granularity (previous / next) |
| `Ctrl+N` | New track |
| `Ctrl+S` | Save |
| `Ctrl+O` | Open project |
