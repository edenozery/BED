#!/usr/bin/env python3
"""
Cut Detector for NBA Highlight Videos

Detects hard cuts (shot boundaries) in videos by analyzing frame-to-frame differences
using a combination of color histogram differences and structural similarity (SSIM).

Usage:
    python cut_detector.py --video path/to/video.mp4 [options]
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm


def compute_hist(frame_hsv, hist_size=(32, 32, 32)):
    """
    Compute normalized HSV histogram for a frame.
    
    Args:
        frame_hsv: Frame in HSV color space
        hist_size: Tuple of (H_bins, S_bins, V_bins)
    
    Returns:
        Flattened normalized histogram
    """
    h_bins, s_bins, v_bins = hist_size
    hist = cv2.calcHist(
        [frame_hsv], [0, 1, 2],
        None,
        [h_bins, s_bins, v_bins],
        [0, 180, 0, 256, 0, 256]
    )
    hist = cv2.normalize(hist, hist).flatten()
    return hist


def detect_cuts(video_path, alpha=0.3, beta=0.7, k=2.5,
                resize=(224, 126), window_sec=1.0, fps_override=None,
                min_ssim_diff=0.3, use_fixed_threshold=False, fixed_threshold=9.0):
    """
    Detect cuts in a video using histogram + SSIM fusion.
    
    Args:
        video_path: Path to input video
        alpha: Weight for histogram difference (default 0.3)
        beta: Weight for SSIM difference (default 0.7)
        k: Threshold multiplier for adaptive threshold (default 2.5)
        resize: Tuple (width, height) for frame resizing
        window_sec: Window size in seconds for adaptive threshold
        fps_override: Override detected FPS
        min_ssim_diff: Minimum SSIM difference to consider as cut candidate
        use_fixed_threshold: If True, use fixed threshold on normalized SSIM instead of adaptive
        fixed_threshold: Fixed threshold value for normalized SSIM (default 9.0)
    
    Returns:
        cut_frames: List of frame indices where cuts occur
        score: Combined normalized score array
        d_hist: Raw histogram differences
        d_ssim: Raw SSIM differences
        fps: Video FPS
        total_frames: Total number of frames
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    win = int(max(3, window_sec * fps))
    
    print(f"Video info: {total_frames} frames @ {fps:.2f} FPS")
    print(f"Adaptive window size: {win} frames ({window_sec}s)")
    
    prev_frame_gray = None
    prev_hist = None
    d_hist, d_ssim = [], []
    frames_idx = []
    
    idx = 0
    pbar = tqdm(total=total_frames, desc="Analyzing frames")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.resize(frame, resize)
        frame_blur = cv2.GaussianBlur(frame, (5, 5), 0)
        frame_hsv = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2HSV)
        frame_gray = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2GRAY)
        
        frames_idx.append(idx)
        hist = compute_hist(frame_hsv)
        
        if prev_frame_gray is not None:
            # Histogram difference (L1 norm)
            dh = np.sum(np.abs(hist - prev_hist))
            
            # SSIM difference
            s = ssim(prev_frame_gray, frame_gray, data_range=255)
            ds = 1.0 - s
            
            d_hist.append(dh)
            d_ssim.append(ds)
        
        prev_frame_gray = frame_gray
        prev_hist = hist
        idx += 1
        pbar.update(1)
    
    pbar.close()
    cap.release()
    
    if len(d_hist) == 0:
        return [], {}, {}, {}, np.array([]), np.array([]), np.array([]), fps, total_frames
    
    d_hist = np.array(d_hist)
    d_ssim = np.array(d_ssim)
    
    # Normalize both metrics
    d_hist_n = (d_hist - d_hist.mean()) / (d_hist.std() + 1e-8)
    d_ssim_n = (d_ssim - d_ssim.mean()) / (d_ssim.std() + 1e-8)
    
    # Fused score
    score = alpha * d_hist_n + beta * d_ssim_n
    
    print(f"\nScore statistics:")
    print(f"  Histogram diff - mean: {d_hist.mean():.4f}, std: {d_hist.std():.4f}")
    print(f"  SSIM diff - mean: {d_ssim.mean():.4f}, std: {d_ssim.std():.4f}")
    print(f"  Fused score - mean: {score.mean():.4f}, std: {score.std():.4f}")
    
    # Detection: either fixed threshold on normalized SSIM or adaptive threshold
    cuts = []
    if use_fixed_threshold:
        # Use fixed threshold on normalized SSIM score
        print(f"\nUsing fixed threshold: {fixed_threshold} on normalized SSIM")
        for t in range(len(score)):
            if d_ssim_n[t] > fixed_threshold:
                cuts.append(t)
    else:
        # Adaptive threshold via sliding window
        for t in range(len(score)):
            start = max(0, t - win)
            end = min(len(score), t + win + 1)
            local = score[start:end]
            mu = local.mean()
            sigma = local.std() + 1e-8
            thr = mu + k * sigma
            
            # Check both: above threshold AND significant SSIM difference
            if score[t] > thr and d_ssim[t] > min_ssim_diff:
                cuts.append(t)
    
    # Keep local maxima and merge close cuts
    final_cuts = []
    merge_frames = int(0.5 * fps)  # Merge cuts closer than 0.5s
    last_kept = -999999
    
    for t in cuts:
        # Local max check (within ±1 frame)
        left = max(0, t - 1)
        right = min(len(score) - 1, t + 1)
        if not (score[t] >= score[left] and score[t] >= score[right]):
            continue
        
        # Merge close cuts - keep the one with highest score
        if (t - last_kept) <= merge_frames and final_cuts:
            if score[t] > score[last_kept]:
                final_cuts[-1] = t
                last_kept = t
        else:
            final_cuts.append(t)
            last_kept = t
    
    # Convert to absolute frame numbers (diff at t corresponds to frame t+1)
    # Also create a mapping of cut frames to their scores
    cut_frames = []
    cut_scores = {}  # Map frame number to fused score
    cut_hist_scores = {}  # Map frame number to normalized hist score
    cut_ssim_scores = {}  # Map frame number to normalized SSIM score
    for t in final_cuts:
        frame_num = t + 1
        cut_frames.append(frame_num)
        cut_scores[frame_num] = score[t]
        cut_hist_scores[frame_num] = d_hist_n[t]
        cut_ssim_scores[frame_num] = d_ssim_n[t]
    
    print(f"\nDetected {len(cut_frames)} cuts")
    
    return cut_frames, cut_scores, cut_hist_scores, cut_ssim_scores, score, d_hist, d_ssim, fps, total_frames


def draw_cut_border(frame, thickness=15, color=(0, 0, 255)):
    """
    Draw a thick colored rectangle border around the frame.
    
    Args:
        frame: Input frame (modified in place)
        thickness: Border thickness in pixels
        color: BGR color tuple
    
    Returns:
        Frame with border drawn
    """
    h, w = frame.shape[:2]
    
    # Draw thick rectangle on all four sides
    # Top
    cv2.rectangle(frame, (0, 0), (w, thickness), color, -1)
    # Bottom
    cv2.rectangle(frame, (0, h - thickness), (w, h), color, -1)
    # Left
    cv2.rectangle(frame, (0, 0), (thickness, h), color, -1)
    # Right
    cv2.rectangle(frame, (w - thickness, 0), (w, h), color, -1)
    
    return frame


def create_output_video(video_path, cut_frames, cut_scores, cut_hist_scores, cut_ssim_scores,
                        output_path, border_duration=60, border_thickness=15,
                        border_color=(0, 0, 255)):
    """
    Create output video with cut indicators (thick border for N frames after each cut).
    
    Args:
        video_path: Path to input video
        cut_frames: List of frame indices where cuts occur
        cut_scores: Dictionary mapping frame numbers to their fused detection scores
        cut_hist_scores: Dictionary mapping frame numbers to normalized histogram scores
        cut_ssim_scores: Dictionary mapping frame numbers to normalized SSIM scores
        output_path: Path for output video
        border_duration: Number of frames to show border after cut
        border_thickness: Border thickness in pixels
        border_color: BGR color tuple for border
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create mapping of frames to their cut info (frame number and all scores)
    # This allows us to display the scores for each cut
    frame_to_cut_info = {}  # Maps frame_idx -> (cut_frame_num, fused_score, hist_score, ssim_score)
    for cut_frame in cut_frames:
        score = cut_scores.get(cut_frame, 0.0)
        hist_score = cut_hist_scores.get(cut_frame, 0.0)
        ssim_score = cut_ssim_scores.get(cut_frame, 0.0)
        for f in range(cut_frame, min(cut_frame + border_duration, total_frames)):
            frame_to_cut_info[f] = (cut_frame, score, hist_score, ssim_score)
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        raise ValueError(f"Could not create output video: {output_path}")
    
    print(f"\nCreating output video: {output_path}")
    print(f"  Resolution: {width}x{height} @ {fps:.2f} FPS")
    print(f"  Border shown for {border_duration} frames after each cut")
    
    frame_idx = 0
    pbar = tqdm(total=total_frames, desc="Writing output")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Draw border if this frame is within border_duration of a cut
        if frame_idx in frame_to_cut_info:
            draw_cut_border(frame, border_thickness, border_color)
            
            cut_frame_num, score, hist_score, ssim_score = frame_to_cut_info[frame_idx]
            
            # Add text showing "CUT DETECTED" and fused score
            text = f"CUT DETECTED (Score: {score:.2f})"
            cv2.putText(frame, text, (20, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, border_color, 3)
            
            # Show component scores
            hist_text = f"Hist: {hist_score:.2f}"
            cv2.putText(frame, hist_text, (20, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, border_color, 2)
            
            ssim_text = f"SSIM: {ssim_score:.2f}"
            cv2.putText(frame, ssim_text, (20, 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, border_color, 2)
            
            # Also show frame number
            info_text = f"Frame: {cut_frame_num}"
            cv2.putText(frame, info_text, (20, 170),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, border_color, 2)
        
        out.write(frame)
        frame_idx += 1
        pbar.update(1)
    
    pbar.close()
    cap.release()
    out.release()
    
    print(f"Output video saved to: {output_path}")


def save_cut_timestamps(cut_frames, fps, output_path):
    """
    Save cut timestamps to a text file.
    
    Args:
        cut_frames: List of frame indices
        fps: Video FPS
        output_path: Path for output text file
    """
    with open(output_path, 'w') as f:
        f.write("# Cut Detection Results\n")
        f.write(f"# Frame Index, Timestamp (seconds), Timestamp (MM:SS.mmm)\n")
        f.write("#" + "=" * 50 + "\n")
        
        for i, frame in enumerate(cut_frames):
            time_sec = frame / fps
            minutes = int(time_sec // 60)
            seconds = time_sec % 60
            f.write(f"{frame}, {time_sec:.3f}, {minutes:02d}:{seconds:06.3f}\n")
    
    print(f"Cut timestamps saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Detect cuts in NBA highlight videos",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument("--video", "-v", type=str, required=True,
                        help="Path to input video file")
    
    # Algorithm parameters
    parser.add_argument("--alpha", type=float, default=0.3,
                        help="Weight for histogram difference (0-1)")
    parser.add_argument("--beta", type=float, default=0.7,
                        help="Weight for SSIM difference (0-1)")
    parser.add_argument("--k", type=float, default=2.5,
                        help="Threshold multiplier for adaptive threshold")
    parser.add_argument("--window-sec", type=float, default=1.0,
                        help="Window size in seconds for adaptive threshold")
    parser.add_argument("--min-ssim-diff", type=float, default=0.3,
                        help="Minimum SSIM difference to consider as cut")
    parser.add_argument("--use-fixed-threshold", action="store_true",
                        help="Use fixed threshold on normalized SSIM instead of adaptive")
    parser.add_argument("--fixed-threshold", type=float, default=9.0,
                        help="Fixed threshold value for normalized SSIM (when --use-fixed-threshold is set)")
    parser.add_argument("--resize-width", type=int, default=224,
                        help="Width to resize frames for analysis")
    parser.add_argument("--resize-height", type=int, default=126,
                        help="Height to resize frames for analysis")
    
    # Output parameters
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output video path (default: input_cuts.mp4)")
    parser.add_argument("--border-duration", type=int, default=60,
                        help="Number of frames to show border after cut")
    parser.add_argument("--border-thickness", type=int, default=15,
                        help="Border thickness in pixels")
    parser.add_argument("--border-color", type=str, default="255,0,0",
                        help="Border color in B,G,R format (e.g., '0,0,255' for red)")
    
    # Additional options
    parser.add_argument("--save-timestamps", action="store_true",
                        help="Save cut timestamps to text file")
    parser.add_argument("--no-video", action="store_true",
                        help="Skip video output, only detect and save timestamps")
    
    args = parser.parse_args()
    
    # Validate input
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    
    # Parse border color
    try:
        border_color = tuple(map(int, args.border_color.split(',')))
        if len(border_color) != 3:
            raise ValueError
    except ValueError:
        raise ValueError(f"Invalid border color format: {args.border_color}. Use 'B,G,R' format.")
    
    # Set output path
    if args.output is None:
        output_path = video_path.parent / f"{video_path.stem}_cuts{video_path.suffix}"
    else:
        output_path = Path(args.output)
    
    print("=" * 60)
    print("NBA Highlight Cut Detector")
    print("=" * 60)
    print(f"Input video: {video_path}")
    print(f"Parameters:")
    
    # If using fixed threshold, ignore histogram (alpha=0, beta=1)
    if args.use_fixed_threshold:
        alpha = 0.0
        beta = 1.0
        print(f"  Using FIXED THRESHOLD mode (ignoring histogram)")
        print(f"  Fixed threshold: {args.fixed_threshold} (on normalized SSIM)")
    else:
        alpha = args.alpha
        beta = args.beta
        print(f"  alpha (hist weight): {alpha}")
        print(f"  beta (SSIM weight): {beta}")
        print(f"  k (threshold multiplier): {args.k}")
        print(f"  window: {args.window_sec}s")
        print(f"  min SSIM diff: {args.min_ssim_diff}")
    
    print(f"  analysis resolution: {args.resize_width}x{args.resize_height}")
    print("=" * 60)
    
    # Detect cuts
    cut_frames, cut_scores, cut_hist_scores, cut_ssim_scores, score, d_hist, d_ssim, fps, total_frames = detect_cuts(
        str(video_path),
        alpha=alpha,
        beta=beta,
        k=args.k,
        resize=(args.resize_width, args.resize_height),
        window_sec=args.window_sec,
        min_ssim_diff=args.min_ssim_diff,
        use_fixed_threshold=args.use_fixed_threshold,
        fixed_threshold=args.fixed_threshold
    )
    
    if len(cut_frames) == 0:
        print("\nNo cuts detected in the video.")
        return
    
    # Print detected cuts with scores
    print("\n" + "=" * 60)
    print("Detected Cuts:")
    print("=" * 60)
    for i, frame in enumerate(cut_frames):
        time_sec = frame / fps
        minutes = int(time_sec // 60)
        seconds = time_sec % 60
        score_val = cut_scores.get(frame, 0.0)
        hist_val = cut_hist_scores.get(frame, 0.0)
        ssim_val = cut_ssim_scores.get(frame, 0.0)
        print(f"  Cut {i+1}: Frame {frame} @ {minutes:02d}:{seconds:05.2f} (Score: {score_val:.2f}, Hist: {hist_val:.2f}, SSIM: {ssim_val:.2f})")
    
    # Save timestamps if requested
    if args.save_timestamps:
        timestamp_path = output_path.with_suffix('.txt')
        save_cut_timestamps(cut_frames, fps, str(timestamp_path))
    
    # Create output video
    if not args.no_video:
        create_output_video(
            str(video_path),
            cut_frames,
            cut_scores,
            cut_hist_scores,
            cut_ssim_scores,
            str(output_path),
            border_duration=args.border_duration,
            border_thickness=args.border_thickness,
            border_color=border_color
        )
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()

