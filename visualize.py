import os
import glob
import cv2
import numpy as np
from PIL import Image

# High visibility colors for bounding boxes
ACTION_COLORS = {
    'blocking': (231, 76, 60),      # Red
    'digging':  (52, 152, 219),     # Blue
    'falling':  (155, 89, 182),     # Purple
    'jumping':  (241, 196, 15),     # Yellow
    'moving':   (26, 188, 156),     # Turquoise
    'setting':  (46, 204, 113),     # Green
    'spiking':  (230, 126, 34),     # Orange
    'standing': (149, 165, 166),    # Gray
    'waiting':  (52, 73, 94),       # Navy
    'N/A':      (100, 100, 100),
    'unknown':  (100, 100, 100)
}


def get_clip_frames(dataset_dir, video_id, clip_id, frame_start=5, frame_end=14):
    clip_dir = os.path.join(dataset_dir, 'videos', str(video_id), str(clip_id))
    frame_paths = sorted(glob.glob(os.path.join(clip_dir, '*.jpg')), 
                         key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    if not frame_paths:
        return []
    
    # Filter to [frame_start, frame_end] if available, otherwise take all
    selected = [p for p in frame_paths if frame_start <= int(os.path.splitext(os.path.basename(p))[0]) <= frame_end]
    return selected if selected else frame_paths


def render_prediction_overlay(
    frame_path, 
    bboxes_frame, 
    player_predictions, 
    group_activity, 
    group_conf, 
    gt_activity=None
):
    img = cv2.imread(frame_path)
    if img is None:
        return None
    H, W, _ = img.shape
    
    # 1. Modern Top HUD Banner
    hud_h = 70
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (W, hud_h), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    # Text styling
    pred_text = f"Pred: {group_activity.upper()} ({group_conf*100:.1f}%)"
    cv2.putText(img, pred_text, (20, 45), cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 255, 255), 2, cv2.LINE_AA)
    
    if gt_activity:
        match_color = (46, 204, 113) if gt_activity.lower() == group_activity.lower() else (231, 76, 60)
        gt_text = f"GT: {gt_activity.upper()}"
        cv2.putText(img, gt_text, (W - 320, 45), cv2.FONT_HERSHEY_DUPLEX, 0.9, match_color, 2, cv2.LINE_AA)

    # 2. Draw Player Boxes and Action Badges
    if bboxes_frame is not None:
        for p_idx, box in enumerate(bboxes_frame):
            if np.all(box == 0):
                continue
            ymin, xmin, ymax, xmax = box
            
            # Normalize check
            if ymax <= 1.0 and xmax <= 1.0:
                y1, x1 = int(ymin * H), int(xmin * W)
                y2, x2 = int(ymax * H), int(xmax * W)
            else:
                y1, x1 = int(ymin), int(xmin)
                y2, x2 = int(ymax), int(xmax)
                
            action_info = player_predictions[p_idx] if p_idx < len(player_predictions) else {"action": "N/A", "confidence": 0.0}
            action_name = action_info["action"]
            color = ACTION_COLORS.get(action_name, (0, 255, 0))
            # OpenCV uses BGR
            bgr_color = (color[2], color[1], color[0])

            # Draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), bgr_color, 2)
            
            # Label badge background
            label = f"P{p_idx+1}: {action_name}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            badge_y1 = max(y1 - th - 6, 0)
            cv2.rectangle(img, (x1, badge_y1), (x1 + tw + 6, y1), bgr_color, -1)
            cv2.putText(img, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return img


def create_annotated_video(
    dataset_dir,
    video_id,
    clip_id,
    inference_result,
    tdata,
    output_mp4_path="output.mp4",
    output_gif_path=None,
    fps=5
):
    frame_paths = get_clip_frames(dataset_dir, video_id, clip_id)
    if not frame_paths:
        raise FileNotFoundError(f"No frames found for video {video_id}, clip {clip_id} in {dataset_dir}/videos")

    clip_key = (int(video_id), int(clip_id))
    track_boxes = tdata.get(clip_key, {})

    annotated_frames = []
    for p in frame_paths:
        frame_idx = int(os.path.splitext(os.path.basename(p))[0])
        bboxes = track_boxes.get(frame_idx, None)
        rendered = render_prediction_overlay(
            p,
            bboxes,
            inference_result["player_actions"],
            inference_result["group_activity"],
            inference_result["group_confidence"],
            inference_result.get("gt_group_activity")
        )
        if rendered is not None:
            annotated_frames.append(rendered)

    if not annotated_frames:
        raise ValueError("No frames were successfully rendered.")

    H, W, _ = annotated_frames[0].shape
    
    # Save MP4
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_mp4_path, fourcc, fps, (W, H))
    for f in annotated_frames:
        out.write(f)
    out.release()
    print(f"Annotated video saved to: {output_mp4_path}")

    # Save GIF if requested
    if output_gif_path:
        pil_images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in annotated_frames]
        pil_images[0].save(
            output_gif_path,
            save_all=True,
            append_images=pil_images[1:],
            optimize=False,
            duration=int(1000 / fps),
            loop=0
        )
        print(f"Annotated GIF saved to: {output_gif_path}")

    return output_mp4_path
