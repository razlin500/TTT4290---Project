#@author: Rasmus Nummelin

#The purpose of this code is to analyze BirdNET CSV output files to compute species presence probabilities
#using Wilson score intervals and occupancy modeling. It classifies species presence confidence based on 
#detection statistics and confidence scores, and generates a summary CSV and optional HTML report.

#The code is written with help from ChatGPT.

import argparse
import glob
import json
import math
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

Z_95 = 1.96  # z-score for 95% two-sided

def wilson_interval(k, n, z=Z_95):
    """Return (p_hat, lower, upper) Wilson score interval for k successes in n trials."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p_hat = k / n
    denom = 1 + (z**2) / n
    center = (p_hat + (z**2) / (2 * n)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1 - p_hat) / n) + (z**2) / (4 * n**2))
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    return (p_hat, lower, upper)

def compute_occupancy(p_hat, ci_lower, ci_upper, n):
    """
    Compute occupancy probability = P(at least one detection across n occasions).
    Formula: 1 - (1 - p)^n
    Returns (occupancy_hat, occupancy_lower, occupancy_upper)
    """
    if n == 0:
        return (0.0, 0.0, 0.0)
    
    # Occupancy estimate from p_hat
    occ_hat = 1 - (1 - p_hat) ** n
    
    # Occupancy CI bounds from detection probability CI bounds
    occ_lower = 1 - (1 - ci_lower) ** n
    occ_upper = 1 - (1 - ci_upper) ** n
    
    return (occ_hat, occ_lower, occ_upper)

def classify_confidence(k, p_hat, occ_prob, mean_conf, n_recordings):
    """
    Classify species presence confidence based on multiple metrics.
    Returns confidence class string.
    """
    if k >= 10 and p_hat > 0.1 and occ_prob > 0.95 and mean_conf > 0.7:
        return "High - Certainly Present"
    elif k >= 5 and occ_prob > 0.9 and mean_conf > 0.65 and n_recordings >= 2:
        return "High - Certainly Present"
    elif k >= 3 and occ_prob > 0.8 and mean_conf > 0.6:
        return "Medium - Likely Present"
    elif k >= 2 and mean_conf > 0.7:
        return "Medium - Likely Present"
    elif k >= 1:
        return "Low - Possibly Present (Manual Verification Recommended)"
    else:
        return "Not Detected"

def merge_events(times, merge_gap):
    """Given sorted list of times (seconds), merge into events where gaps <= merge_gap.
       Returns list of event midpoints (seconds)."""
    if not times:
        return []
    events = []
    current_start = times[0]
    current_last = times[0]
    for t in times[1:]:
        if t - current_last <= merge_gap:
            current_last = t
        else:
            events.append((current_start + current_last) / 2.0)
            current_start = t
            current_last = t
    events.append((current_start + current_last) / 2.0)
    return events

def process_csv_file(csv_path, merge_gap, min_confidence):
    """Read a BirdNET CSV and return dict species -> list of detection info, and inferred recording duration."""
    df = pd.read_csv(csv_path)
    
    # Apply confidence filtering if confidence column exists
    if 'confidence' in df.columns:
        original_count = len(df)
        df = df[df['confidence'] >= min_confidence].copy()
        filtered_count = len(df)
        if original_count > filtered_count:
            print(f"  Filtered {original_count - filtered_count} low-confidence detections from {os.path.basename(csv_path)}")
    
    # Expect columns: start_time, end_time, species, confidence (but we'll handle missing / different ordering)
    required_cols = [c for c in ['start_time', 'end_time', 'species'] if c in df.columns]
    if not required_cols:
        raise ValueError(f"No required columns found in {csv_path}. Expected columns including start_time, end_time, species.")
    
    # Compute midpoints for each detection
    if 'start_time' in df.columns and 'end_time' in df.columns:
        mids = (df['start_time'].astype(float) + df['end_time'].astype(float)) / 2.0
    elif 'time' in df.columns:
        mids = df['time'].astype(float)
    else:
        raise ValueError(f"CSV {csv_path} missing start_time/end_time or time column.")
    
    species_col = 'species' if 'species' in df.columns else df.columns[-1]
    species_series = df[species_col].astype(str)
    
    # Store detection info including confidence scores
    rec_species_data = defaultdict(lambda: {'times': [], 'confidences': []})
    
    for idx, (sp, mid) in enumerate(zip(species_series.values, mids.values)):
        rec_species_data[sp]['times'].append(float(mid))
        if 'confidence' in df.columns:
            rec_species_data[sp]['confidences'].append(float(df.iloc[idx]['confidence']))
    
    # Infer recording duration as max end_time if available, else max midpoint + margin
    if 'end_time' in df.columns and len(df) > 0:
        rec_duration = float(df['end_time'].max())
    elif len(mids) > 0:
        rec_duration = float(mids.max()) + 1.0
    else:
        rec_duration = 0.0
    
    # Merge event clusters per species
    rec_species_events = {}
    for sp, data in rec_species_data.items():
        times_sorted = sorted(data['times'])
        events = merge_events(times_sorted, merge_gap)
        rec_species_events[sp] = {
            'events': events,
            'confidences': data['confidences'],
            'mean_confidence': np.mean(data['confidences']) if data['confidences'] else 0.0,
            'max_confidence': np.max(data['confidences']) if data['confidences'] else 0.0,
            'detection_count': len(data['times'])
        }
    
    return rec_species_events, rec_duration

def main():
    parser = argparse.ArgumentParser(description="Compute species presence probabilities from BirdNET CSVs with confidence metrics.")
    parser.add_argument("--csv-folder", default=".", help="Folder containing BirdNET CSV files (default: current dir)")
    parser.add_argument("--out-csv", default="species_presence_summary.csv", help="Output summary CSV path")
    parser.add_argument("--merge-gap", type=float, default=30.0, help="Merge detections within this many seconds into one event (default 30s)")
    parser.add_argument("--occasion-length", type=float, default=60.0, help="Seconds per occasion (default 60s)")
    parser.add_argument("--min-confidence", type=float, default=0.5, help="Minimum confidence score to include detection (default 0.5)")
    parser.add_argument("--durations", default=None,
                        help="Optional JSON file mapping CSV filename -> recording duration in seconds. "
                             "Use if some recordings have zero detections (so they still count in total occasions).")
    parser.add_argument("--generate-html", action="store_true", help="Generate HTML visualization of results")
    args = parser.parse_args()

    csv_pattern = os.path.join(args.csv_folder, "*_birdnet.csv")
    csv_files = sorted(glob.glob(csv_pattern))
    if not csv_files:
        print("No CSV files found with pattern '*_birdnet.csv' in", args.csv_folder)
        return

    print(f"Found {len(csv_files)} CSV files to process")
    print(f"Minimum confidence threshold: {args.min_confidence}")
    print(f"Merge gap: {args.merge_gap}s, Occasion length: {args.occasion_length}s")
    print()

    durations_map = {}
    if args.durations:
        with open(args.durations, 'r') as fh:
            durations_map = json.load(fh)

    # Aggregate per species
    total_occasions_per_species = defaultdict(int)
    positive_occasions_per_species = defaultdict(int)
    total_events_per_species = defaultdict(int)
    total_detections_per_species = defaultdict(int)
    confidence_scores_per_species = defaultdict(list)
    recordings_per_species = defaultdict(set)
    best_detection_per_species = defaultdict(lambda: {'recording': '', 'time': 0, 'confidence': 0})
    total_recording_seconds = 0.0

    for csv_path in csv_files:
        rec_name = os.path.basename(csv_path)
        print(f"Processing {rec_name}...")
        rec_events_map, rec_duration_inferred = process_csv_file(csv_path, args.merge_gap, args.min_confidence)

        # Use provided duration if present in durations_map, else infer from CSV
        recording_duration = durations_map.get(rec_name, rec_duration_inferred)
        total_recording_seconds += recording_duration

        n_occasions = int(math.ceil(recording_duration / args.occasion_length))
        
        # For each species: find which occasion indices contain at least one event
        for sp, sp_data in rec_events_map.items():
            events = sp_data['events']
            total_events_per_species[sp] += len(events)
            total_detections_per_species[sp] += sp_data['detection_count']
            confidence_scores_per_species[sp].extend(sp_data['confidences'])
            recordings_per_species[sp].add(rec_name)
            
            # Track best detection for manual verification
            if sp_data['max_confidence'] > best_detection_per_species[sp]['confidence']:
                # Find time of max confidence detection
                max_idx = sp_data['confidences'].index(sp_data['max_confidence'])
                best_detection_per_species[sp] = {
                    'recording': rec_name,
                    'time': events[min(max_idx, len(events)-1)],  # approximate time
                    'confidence': sp_data['max_confidence']
                }
            
            # Mark occurrences by occasion
            occasion_hits = set()
            for ev in events:
                idx = int(ev // args.occasion_length)
                if idx < n_occasions:
                    occasion_hits.add(idx)
            positive_occasions_per_species[sp] += len(occasion_hits)
            total_occasions_per_species[sp] += n_occasions

    # Recompute total occasions by scanning csv_files + durations_map to sum per-recording ceilings
    total_occasions_exact = 0
    for csv_path in csv_files:
        rec_name = os.path.basename(csv_path)
        # infer duration again
        _, rec_duration_inferred = process_csv_file(csv_path, args.merge_gap, args.min_confidence)
        recording_duration = durations_map.get(rec_name, rec_duration_inferred)
        total_occasions_exact += int(math.ceil(recording_duration / args.occasion_length))

    # For the denominator, use total_occasions_exact (sum of occasions across recordings)
    n_total = total_occasions_exact

    # Build species list: union of detected species
    species_list = sorted(set(list(total_events_per_species.keys()) + list(positive_occasions_per_species.keys())))

    print(f"\nTotal occasions across all recordings: {n_total}")
    print(f"Total recording time: {total_recording_seconds/3600:.2f} hours")
    print(f"Species detected: {len(species_list)}")
    print()

    rows = []
    for sp in species_list:
        k = positive_occasions_per_species.get(sp, 0)
        n = n_total
        p_hat, lower, upper = wilson_interval(k, n)
        
        # Compute occupancy probability
        occ_hat, occ_lower, occ_upper = compute_occupancy(p_hat, lower, upper, n)
        
        events = total_events_per_species.get(sp, 0)
        detections = total_detections_per_species.get(sp, 0)
        confidences = confidence_scores_per_species.get(sp, [])
        mean_conf = np.mean(confidences) if confidences else 0.0
        max_conf = np.max(confidences) if confidences else 0.0
        n_recordings = len(recordings_per_species.get(sp, set()))
        
        # Get best detection info
        best_det = best_detection_per_species[sp]
        best_det_str = f"{best_det['recording']} @ {int(best_det['time']//60):02d}:{int(best_det['time']%60):02d}"
        
        # Classify confidence
        conf_class = classify_confidence(k, p_hat, occ_hat, mean_conf, n_recordings)
        
        rows.append({
            "species": sp,
            "confidence_class": conf_class,
            "positive_occasions": int(k),
            "total_occasions": int(n),
            "p_hat": p_hat,
            "ci95_lower": lower,
            "ci95_upper": upper,
            "occupancy_probability": occ_hat,
            "occupancy_95_lower": occ_lower,
            "occupancy_95_upper": occ_upper,
            "total_events": int(events),
            "total_detections": int(detections),
            "mean_confidence": mean_conf,
            "max_confidence": max_conf,
            "n_recordings_detected": n_recordings,
            "recordings_list": ";".join(sorted(recordings_per_species.get(sp, set()))),
            "best_detection": best_det_str,
            "events_per_hour": (events / (total_recording_seconds / 3600.0)) if total_recording_seconds > 0 else 0.0
        })

    df_out = pd.DataFrame(rows)
    
    # Sort by confidence class first, then by occupancy probability
    class_order = {
        "High - Certainly Present": 0,
        "Medium - Likely Present": 1,
        "Low - Possibly Present (Manual Verification Recommended)": 2,
        "Not Detected": 3
    }
    df_out['_sort_order'] = df_out['confidence_class'].map(class_order)
    df_out = df_out.sort_values(by=['_sort_order', 'occupancy_probability'], ascending=[True, False])
    df_out = df_out.drop(columns=['_sort_order'])
    
    df_out.to_csv(args.out_csv, index=False)
    print(f"Summary written to {args.out_csv}")
    
    # Print summary statistics
    print("\n" + "="*80)
    print("SPECIES PRESENCE SUMMARY")
    print("="*80)
    for conf_class in ["High - Certainly Present", "Medium - Likely Present", "Low - Possibly Present (Manual Verification Recommended)"]:
        class_df = df_out[df_out['confidence_class'] == conf_class]
        if len(class_df) > 0:
            print(f"\n{conf_class}: {len(class_df)} species")
            for _, row in class_df.iterrows():
                print(f"  • {row['species']:<40} (p={row['p_hat']:.3f}, occ={row['occupancy_probability']:.3f}, conf={row['mean_confidence']:.2f})")
                print(f"    Best detection: {row['best_detection']}")
    
    print("\n" + "="*80)
    print(f"Total species detected: {len(df_out)}")
    print(f"High confidence: {len(df_out[df_out['confidence_class']=='High - Certainly Present'])}")
    print(f"Medium confidence: {len(df_out[df_out['confidence_class']=='Medium - Likely Present'])}")
    print(f"Low confidence (verify manually): {len(df_out[df_out['confidence_class'].str.contains('Low')])}")
    print("="*80)
    
    # Generate HTML visualization if requested
    if args.generate_html:
        html_path = args.out_csv.replace('.csv', '.html')
        generate_html_report(df_out, html_path, args)
        print(f"\nHTML report generated: {html_path}")
    
    print("\nDone.")

def generate_html_report(df, html_path, args):
    """Generate an HTML visualization of the results."""
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Species Presence Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
            h1 {{ color: #333; }}
            .summary {{ background-color: white; padding: 15px; margin-bottom: 20px; border-radius: 5px; }}
            table {{ width: 100%; border-collapse: collapse; background-color: white; }}
            th {{ background-color: #4CAF50; color: white; padding: 12px; text-align: left; }}
            td {{ padding: 10px; border-bottom: 1px solid #ddd; }}
            tr:hover {{ background-color: #f5f5f5; }}
            .high {{ background-color: #d4edda; }}
            .medium {{ background-color: #fff3cd; }}
            .low {{ background-color: #f8d7da; }}
            .confidence-badge {{ padding: 5px 10px; border-radius: 3px; font-weight: bold; }}
        </style>
    </head>
    <body>
        <h1>Bird Species Presence Report</h1>
        <div class="summary">
            <h2>Analysis Parameters</h2>
            <p><strong>CSV Folder:</strong> {args.csv_folder}</p>
            <p><strong>Minimum Confidence:</strong> {args.min_confidence}</p>
            <p><strong>Merge Gap:</strong> {args.merge_gap}s</p>
            <p><strong>Occasion Length:</strong> {args.occasion_length}s</p>
            <p><strong>Total Species Detected:</strong> {len(df)}</p>
        </div>
        
        <table>
            <tr>
                <th>Species</th>
                <th>Confidence Class</th>
                <th>Occupancy Prob.</th>
                <th>Detection Prob. (p)</th>
                <th>Mean Confidence</th>
                <th>Recordings</th>
                <th>Best Detection</th>
            </tr>
    """
    
    for _, row in df.iterrows():
        conf_class = row['confidence_class']
        row_class = 'high' if 'High' in conf_class else ('medium' if 'Medium' in conf_class else 'low')
        
        html_content += f"""
            <tr class="{row_class}">
                <td><strong>{row['species']}</strong></td>
                <td><span class="confidence-badge">{conf_class}</span></td>
                <td>{row['occupancy_probability']:.3f} ({row['occupancy_95_lower']:.3f}-{row['occupancy_95_upper']:.3f})</td>
                <td>{row['p_hat']:.3f} ({row['ci95_lower']:.3f}-{row['ci95_upper']:.3f})</td>
                <td>{row['mean_confidence']:.2f}</td>
                <td>{row['n_recordings_detected']}/8</td>
                <td>{row['best_detection']}</td>
            </tr>
        """
    
    html_content += """
        </table>
    </body>
    </html>
    """
    
    with open(html_path, 'w') as f:
        f.write(html_content)

if __name__ == "__main__":
    main()