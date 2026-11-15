"""
Cross-lingual joint selection visualization.
Generates 3 publication-quality figures comparing joint selection
across AUTSL, ASL Citizen, and GSL at various K values.

Runs on login node (no GPU needed) — pure numpy/matplotlib.

Usage:
    cd /home/ccoulson/asl_classification
    python src/analysis/visualize_cross_lingual_selection.py --output docs/figures/
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from pathlib import Path

# ── Joint region definitions ────────────────────────────────────────────────

FACE_START, FACE_END = 0, 468
POSE_START, POSE_END = 468, 501
LH_START, LH_END = 501, 522
RH_START, RH_END = 522, 543

REGION_COLORS = {
    'face':       '#4C72B0',   # blue
    'pose':       '#55A868',   # green
    'left_hand':  '#DD8452',   # orange
    'right_hand': '#C44E52',   # red
}
REGION_LABELS = {
    'face': 'Face', 'pose': 'Pose',
    'left_hand': 'Left Hand', 'right_hand': 'Right Hand'
}

# ── MediaPipe skeleton connectivity ─────────────────────────────────────────

# Pose connections: (landmark_a, landmark_b) — 0-indexed within pose, add 468
POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),   # face outline
    (9,10),                                              # mouth
    (11,12),(11,13),(13,15),(15,17),(15,19),(15,21),(17,19),   # left arm/hand
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),            # right arm/hand
    (11,23),(12,24),(23,24),                             # hips
    (23,25),(25,27),(27,29),(29,31),(27,31),             # left leg
    (24,26),(26,28),(28,30),(30,32),(28,32),             # right leg
]

# Hand connections: (landmark_a, landmark_b) — 0-indexed within hand
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),      # thumb
    (0,5),(5,6),(6,7),(7,8),      # index
    (5,9),(9,10),(10,11),(11,12), # middle
    (9,13),(13,14),(14,15),(15,16),  # ring
    (13,17),(17,18),(18,19),(19,20), # pinky
    (0,17),                          # palm base
]

# ── Left/right symmetry pairs (for hand-agnostic analysis) ──────────────────
# Pose pairs in pose-local indices (add POSE_START to get global)
POSE_LR_PAIRS = [
    (1, 4), (2, 5), (3, 6), (7, 8),     # eyes / ears
    (9, 10),                              # mouth corners
    (11, 12), (13, 14), (15, 16),         # shoulders / elbows / wrists
    (17, 18), (19, 20), (21, 22),         # pinky / index / thumb (pose-side)
    (23, 24), (25, 26), (27, 28),         # hips / knees / ankles
    (29, 30), (31, 32),                   # heels / feet
]


def build_lr_mirror():
    """Map each of the 543 joint indices to a canonical (right-side) form.
    L/R hand pairs and L/R pose pairs both collapse to one canonical id;
    everything else (face, nose, etc.) maps to itself."""
    mirror = list(range(543))
    for l, r in POSE_LR_PAIRS:
        mirror[l + POSE_START] = r + POSE_START
    for j in range(21):
        mirror[LH_START + j] = RH_START + j
    return mirror


# ── Canonical spread-fingers hand template (palm forward, fingers up) ───────
# 21 (x, y) positions, wrist at origin, thumb on +x side. Mirror x to make a
# left-side variant. The template overrides MediaPipe's natural hand pose so
# the 21 landmarks per hand are visually distinguishable.
HAND_TEMPLATE_RIGHT = np.array([
    [ 0.00,  0.00],   # 0 wrist
    # Thumb (angled outward, +x)
    [ 0.22,  0.12],   # 1 CMC
    [ 0.42,  0.28],   # 2 MCP
    [ 0.58,  0.42],   # 3 IP
    [ 0.70,  0.52],   # 4 tip
    # Index
    [ 0.18,  0.45],   # 5 MCP
    [ 0.20,  0.65],   # 6 PIP
    [ 0.22,  0.82],   # 7 DIP
    [ 0.24,  0.98],   # 8 tip
    # Middle
    [ 0.00,  0.50],   # 9 MCP
    [ 0.00,  0.72],   # 10 PIP
    [ 0.00,  0.92],   # 11 DIP
    [ 0.00,  1.10],   # 12 tip
    # Ring
    [-0.18,  0.48],   # 13 MCP
    [-0.22,  0.68],   # 14 PIP
    [-0.26,  0.86],   # 15 DIP
    [-0.29,  1.02],   # 16 tip
    # Pinky
    [-0.35,  0.38],   # 17 MCP
    [-0.45,  0.52],   # 18 PIP
    [-0.51,  0.65],   # 19 DIP
    [-0.55,  0.77],   # 20 tip
])


def build_t_pose_skeleton(natural_ref_xy, hand_scale=0.30):
    """Return a (543, 2) array placing every joint in a clean front-view T-pose:
    arms straight out horizontally, palms forward with fingers spread, body and
    legs vertical. The natural face mesh (468 landmarks) is rescaled to fit the
    canonical head position so the head outline still looks face-like.

    Designed for joint-selection visualizations where every joint must be
    individually distinguishable.
    """
    pts = np.zeros((543, 2))

    # ── Pose landmarks (33), pose-local indices ────────────────────────────
    # Coordinate system: origin at hip midpoint, +x right, +y up.
    SHOULDER_Y = 1.00
    pose_local = {
        # Face landmarks within pose (will be hidden behind the face mesh)
        0:  ( 0.00, 1.30),   # nose
        1:  ( 0.04, 1.34), 2: ( 0.07, 1.34), 3: ( 0.10, 1.34),   # L eye
        4:  (-0.04, 1.34), 5: (-0.07, 1.34), 6: (-0.10, 1.34),   # R eye
        7:  ( 0.13, 1.28), 8: (-0.13, 1.28),                     # ears
        9:  ( 0.04, 1.22),10: (-0.04, 1.22),                     # mouth
        # Body
        11: ( 0.20, SHOULDER_Y), 12: (-0.20, SHOULDER_Y),        # shoulders
        13: ( 0.55, SHOULDER_Y), 14: (-0.55, SHOULDER_Y),        # elbows
        15: ( 0.90, SHOULDER_Y), 16: (-0.90, SHOULDER_Y),        # wrists
        # Pose-side hand stubs just past the wrist
        17: ( 1.00, SHOULDER_Y - 0.03), 18: (-1.00, SHOULDER_Y - 0.03),  # pinky
        19: ( 1.00, SHOULDER_Y + 0.03), 20: (-1.00, SHOULDER_Y + 0.03),  # index
        21: ( 0.95, SHOULDER_Y + 0.06), 22: (-0.95, SHOULDER_Y + 0.06),  # thumb
        # Hips and legs
        23: ( 0.13, 0.55), 24: (-0.13, 0.55),
        25: ( 0.14, 0.25), 26: (-0.14, 0.25),
        27: ( 0.15, 0.00), 28: (-0.15, 0.00),
        29: ( 0.13,-0.05), 30: (-0.13,-0.05),
        31: ( 0.22,-0.05), 32: (-0.22,-0.05),
    }
    for k, (x, y) in pose_local.items():
        pts[POSE_START + k] = (x, y)

    # ── Hands (21 each) ─────────────────────────────────────────────────────
    # Transforms place the spread-fingers template at each wrist with fingers
    # pointing outward and thumb up.
    #   LH (subject's left, display right):  (x, y) → ( y,  x)
    #   RH (subject's right, display left):  (x, y) → (-y,  x)
    lh_template = HAND_TEMPLATE_RIGHT.copy() * hand_scale
    lh_xy = np.column_stack([lh_template[:, 1], lh_template[:, 0]])
    pts[LH_START:LH_END] = lh_xy + pts[POSE_START + 15]  # lands at LH wrist

    rh_template = HAND_TEMPLATE_RIGHT.copy() * hand_scale
    rh_xy = np.column_stack([-rh_template[:, 1], rh_template[:, 0]])
    pts[RH_START:RH_END] = rh_xy + pts[POSE_START + 16]  # lands at RH wrist

    # ── Face mesh (468) ─────────────────────────────────────────────────────
    # Rescale the natural face mesh to fit the canonical head; preserves the
    # face-shaped silhouette so gray (unselected) face joints still look right.
    natural_face = natural_ref_xy[FACE_START:FACE_END]
    valid = ~np.isnan(natural_face).any(axis=1)
    if valid.any():
        nf = natural_face[valid]
        nf_center = nf.mean(axis=0)
        nf_y_range = nf[:, 1].max() - nf[:, 1].min()
        target_y_range = 0.30  # head height in canonical units
        scale = target_y_range / nf_y_range if nf_y_range > 1e-6 else 1.0
        target_center = np.array([0.0, 1.30])
        pts[FACE_START:FACE_END] = (natural_face - nf_center) * scale + target_center
    return pts


# ── Data loading ─────────────────────────────────────────────────────────────

LANGUAGES = {
    'AUTSL':        'data/informed_selection',
    'ASL Citizen':  'data/asl_citizen/informed_selection',
    'GSL':          'data/gsl/informed_selection',
    'Multilingual': 'data/multilingual/informed_selection',
}
LANG_KEYS = list(LANGUAGES.keys())

K_VALUES = [10, 24, 48, 100, 270]

REFERENCE_NPY = 'data/test_landmarks.npy'
REFERENCE_FRAME = 185   # frame with all 543 joints valid


def load_indices(root: str, method: str) -> dict:
    """Load index lists for all K values. method = 'topk' or 'iterative'."""
    prefix = 'top' if method == 'topk' else 'iter'
    result = {}
    for k in K_VALUES:
        path = Path(root) / method / f'{prefix}_{k}_indices.json'
        # iterative selection at K=270 converges to top_270, and not every
        # language has an iter_270_indices.json file. Fall back to the
        # corresponding top file when missing.
        if not path.exists() and method == 'iterative' and k == 270:
            path = Path(root) / 'topk' / f'top_{k}_indices.json'
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            # May be a plain list or a dict with an 'indices' key
            result[k] = set(data if isinstance(data, list) else data.get('indices', data))
    return result


def load_all_indices() -> dict:
    """Returns dict: lang -> method -> k -> set of indices."""
    all_idx = {}
    for lang, root in LANGUAGES.items():
        all_idx[lang] = {}
        for method in ('topk', 'iterative'):
            all_idx[lang][method] = load_indices(root, method)
    return all_idx


def joint_region(idx: int) -> str:
    if idx < FACE_END:
        return 'face'
    if idx < POSE_END:
        return 'pose'
    if idx < LH_END:
        return 'left_hand'
    return 'right_hand'


def body_part_counts(indices: set) -> dict:
    counts = {'face': 0, 'pose': 0, 'left_hand': 0, 'right_hand': 0}
    for i in indices:
        counts[joint_region(i)] += 1
    return counts


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


# ── Figure 1: Skeleton grid ──────────────────────────────────────────────────

def draw_skeleton(ax, ref_xy, selected_indices, title='', show_edges=True):
    """
    Draw the MediaPipe skeleton on ax.
    ref_xy: (543, 2) array of (x, y) coordinates, already flipped for display.
    selected_indices: set of selected joint indices.
    """
    xy = ref_xy  # shape (543, 2)

    # Draw pose edges
    if show_edges:
        for a, b in POSE_CONNECTIONS:
            ga, gb = a + POSE_START, b + POSE_START
            if ga < 543 and gb < 543:
                ax.plot([xy[ga, 0], xy[gb, 0]], [xy[ga, 1], xy[gb, 1]],
                        color='#cccccc', linewidth=0.6, zorder=1)
        for offset, label in [(LH_START, 'lh'), (RH_START, 'rh')]:
            for a, b in HAND_CONNECTIONS:
                ga, gb = a + offset, b + offset
                ax.plot([xy[ga, 0], xy[gb, 0]], [xy[ga, 1], xy[gb, 1]],
                        color='#cccccc', linewidth=0.6, zorder=1)

    # Draw all unselected joints as tiny gray dots
    unselected = [i for i in range(543) if i not in selected_indices]
    if unselected:
        ux = xy[unselected, 0]
        uy = xy[unselected, 1]
        ax.scatter(ux, uy, s=1.5, c='#dddddd', zorder=2, linewidths=0)

    # Draw selected joints colored by region
    for region, color in REGION_COLORS.items():
        sel = [i for i in selected_indices if joint_region(i) == region]
        if sel:
            sx = xy[sel, 0]
            sy = xy[sel, 1]
            size = 6 if region == 'face' else 12
            ax.scatter(sx, sy, s=size, c=color, zorder=3, linewidths=0.2,
                       edgecolors='white')

    ax.set_title(title, fontsize=9, pad=3)
    ax.set_aspect('equal')
    ax.axis('off')


def fig1_skeleton_grid(all_idx, ref_xy, output_dir, method='topk'):
    """3-column (language) × 3-row (K=10, 48, 100) skeleton grid."""
    k_rows = [10, 48, 100]
    langs = LANG_KEYS
    fig, axes = plt.subplots(len(k_rows), len(langs),
                             figsize=(3.2 * len(langs), 11))
    fig.suptitle(f'Selected Joints by Language and K  ({method})',
                 fontsize=13, fontweight='bold', y=0.98)

    for row, k in enumerate(k_rows):
        for col, lang in enumerate(langs):
            ax = axes[row, col]
            indices = all_idx[lang][method].get(k, set())
            col_title = lang if row == 0 else ''
            row_label = f'K={k}' if col == 0 else ''
            draw_skeleton(ax, ref_xy, indices)
            if row == 0:
                ax.set_title(lang, fontsize=10, fontweight='bold', pad=4)
            if col == 0:
                ax.set_ylabel(f'K = {k}', fontsize=9, labelpad=4)

    # Legend
    legend_handles = [
        mpatches.Patch(color=REGION_COLORS[r], label=REGION_LABELS[r])
        for r in REGION_COLORS
    ]
    legend_handles.append(mpatches.Patch(color='#dddddd', label='Not selected'))
    fig.legend(handles=legend_handles, loc='lower center', ncol=5,
               fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.05, 1, 0.97])
    out = Path(output_dir) / f'fig1_skeleton_grid_{method}.pdf'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    out_png = Path(output_dir) / f'fig1_skeleton_grid_{method}.png'
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


def fig1b_topk_vs_iter(all_idx, ref_xy, output_dir, k=10):
    """2-row (topk vs iterative) × N-col (language) at a single K."""
    langs = LANG_KEYS
    fig, axes = plt.subplots(2, len(langs), figsize=(3.2 * len(langs), 7))
    fig.suptitle(f'Top-K vs. Iterative Selection  (K={k})',
                 fontsize=12, fontweight='bold', y=0.99)

    for col, lang in enumerate(langs):
        for row, method in enumerate(('topk', 'iterative')):
            ax = axes[row, col]
            indices = all_idx[lang][method].get(k, set())
            draw_skeleton(ax, ref_xy, indices)
            if row == 0:
                ax.set_title(lang, fontsize=10, fontweight='bold', pad=4)
            if col == 0:
                ax.set_ylabel(method.replace('topk', 'Top-K').replace('iterative', 'Iterative'),
                              fontsize=9)

    legend_handles = [
        mpatches.Patch(color=REGION_COLORS[r], label=REGION_LABELS[r])
        for r in REGION_COLORS
    ]
    legend_handles.append(mpatches.Patch(color='#dddddd', label='Not selected'))
    fig.legend(handles=legend_handles, loc='lower center', ncol=5,
               fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.0))

    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    out = Path(output_dir) / f'fig1b_topk_vs_iter_k{k}.pdf'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    fig.savefig(str(out).replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ── Figure 2: Body part stacked bars ────────────────────────────────────────

def fig2_body_part_bars(all_idx, output_dir):
    """
    For each language: stacked bar chart of face/pose/LH/RH at each K.
    Two panels per language: top-K (solid) and iterative (hatched).
    """
    regions = ['face', 'pose', 'left_hand', 'right_hand']
    colors = [REGION_COLORS[r] for r in regions]
    k_vals = [10, 24, 48, 100, 270]
    x = np.arange(len(k_vals))
    bar_w = 0.35

    fig, axes = plt.subplots(1, len(LANG_KEYS), figsize=(4.3 * len(LANG_KEYS), 4.5), sharey=False)
    fig.suptitle('Body Part Composition of Selected Landmarks',
                 fontsize=16, fontweight='bold')

    for col, lang in enumerate(LANG_KEYS):
        ax = axes[col]
        for m_idx, (method, hatch) in enumerate([('topk', ''), ('iterative', '///')]):
            offset = (m_idx - 0.5) * bar_w
            bottoms = np.zeros(len(k_vals))
            for r, color in zip(regions, colors):
                heights = []
                for k in k_vals:
                    idx = all_idx[lang][method].get(k, set())
                    counts = body_part_counts(idx)
                    heights.append(counts[r])
                heights = np.array(heights, dtype=float)
                bars = ax.bar(x + offset, heights, bar_w,
                              bottom=bottoms, color=color,
                              hatch=hatch, edgecolor='white', linewidth=0.5,
                              label=REGION_LABELS[r] if (col == 0 and m_idx == 0) else '')
                bottoms += heights

        ax.set_title(lang, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'K={k}' for k in k_vals], fontsize=11)
        ax.tick_params(axis='y', labelsize=11)
        ax.set_xlabel('Landmark budget (K)', fontsize=12)
        if col == 0:
            ax.set_ylabel('Number of landmarks', fontsize=12)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Legend: body parts
    part_handles = [mpatches.Patch(color=colors[i], label=REGION_LABELS[regions[i]])
                    for i in range(len(regions))]
    # Legend: method
    method_handles = [
        mpatches.Patch(facecolor='white', edgecolor='gray', label='Top-K (solid)'),
        mpatches.Patch(facecolor='white', edgecolor='gray', hatch='///', label='Iterative (hatched)'),
    ]
    fig.legend(handles=part_handles + method_handles,
               loc='lower center', ncol=6, fontsize=11,
               frameon=True, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.1, 1, 1])
    out = Path(output_dir) / 'fig2_body_part_bars.pdf'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    fig.savefig(str(out).replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ── Figure 3: Cross-lingual Jaccard heatmap ─────────────────────────────────

SHORT_LANG_NAMES = {
    'AUTSL':        'AUTSL',
    'ASL Citizen':  'ASL-C',
    'GSL':          'GSL',
    'Multilingual': 'Multi',
}


def fig3_jaccard_heatmap(all_idx, output_dir, method='topk'):
    """
    5 subplots (one per K value), each showing an NxN Jaccard similarity matrix
    between the loaded languages.
    """
    langs = LANG_KEYS
    n = len(langs)
    fig, axes = plt.subplots(1, len(K_VALUES), figsize=(2.8 * len(K_VALUES), 3.4))
    fig.suptitle(f'Cross-Lingual Joint Selection Overlap (Jaccard)  —  {method}',
                 fontsize=12, fontweight='bold')

    import matplotlib.colors as mcolors
    cmap = plt.cm.YlOrRd
    short = [SHORT_LANG_NAMES[l] for l in langs]

    for ax, k in zip(axes, K_VALUES):
        mat = np.zeros((n, n))
        for i, la in enumerate(langs):
            for j, lb in enumerate(langs):
                ia = all_idx[la][method].get(k, set())
                ib = all_idx[lb][method].get(k, set())
                mat[i, j] = jaccard(ia, ib)

        im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(short, fontsize=8, rotation=30, ha='right')
        ax.set_yticklabels(short, fontsize=8)
        ax.set_title(f'K={k}', fontsize=10, fontweight='bold')
        for i in range(n):
            for j in range(n):
                val = mat[i, j]
                textcolor = 'white' if val > 0.6 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        fontsize=9, color=textcolor, fontweight='bold')

    # Colorbar
    cbar_ax = fig.add_axes([0.92, 0.2, 0.015, 0.6])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
    sm.set_array([])
    fig.colorbar(sm, cax=cbar_ax, label='Jaccard similarity')

    plt.tight_layout(rect=[0, 0, 0.91, 1])
    out = Path(output_dir) / f'fig3_jaccard_heatmap_{method}.pdf'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    fig.savefig(str(out).replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ── Figure 4: Joint probability ranked plot (AUTSL only, topk_270) ──────────

def fig4_probability_curves(output_dir):
    """
    For each language, plot the 543 gate probabilities sorted descending.
    Shows how sharply the model separates selected vs. excluded joints.
    Uses the joint_probabilities.csv from the topk_270 model.
    """
    model_roots = {
        'AUTSL':        'nobackup/archive/SLR/models/informed_selection/topk_270',
        'ASL Citizen':  'nobackup/archive/SLR/models/asl_citizen/informed_selection/topk_270',
        'GSL':          'nobackup/archive/SLR/models/gsl/informed_selection/topk_270',
        'Multilingual': 'nobackup/archive/SLR/models/multilingual/informed_selection/topk_270',
    }
    base = Path('/home/ccoulson/groups/grp_asl_classification')

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ['#4C72B0', '#DD8452', '#55A868', '#8172B3']

    for (lang, rel_path), color in zip(model_roots.items(), colors):
        csv_path = base / rel_path / 'figures' / 'joint_probabilities.csv'
        if not csv_path.exists():
            print(f'  WARNING: {csv_path} not found, skipping')
            continue
        probs = np.loadtxt(csv_path, delimiter=',', skiprows=1)
        probs_sorted = np.sort(probs)[::-1]
        ax.plot(np.arange(len(probs_sorted)), probs_sorted,
                label=lang, color=color, linewidth=1.8)

    ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.9, label='Prune threshold (0.5)')
    ax.set_xlabel('Landmark rank (sorted by probability)', fontsize=13)
    ax.set_ylabel('Gate probability', fontsize=13)
    ax.tick_params(axis='both', labelsize=11)
    ax.set_title('L0 Gate Probability Distribution — All 543 Landmarks\n(trained on full skeleton)',
                 fontsize=15, fontweight='bold')
    ax.legend(fontsize=12)
    ax.set_xlim(0, 542)
    ax.set_ylim(0, 1.05)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    out = Path(output_dir) / 'fig4_probability_curves.pdf'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    fig.savefig(str(out).replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ── Figure 5: Cross-lingual consensus skeleton ──────────────────────────────

def fig5_consensus_skeleton(all_idx, ref_xy, output_dir, method='iterative'):
    """For each K, draw the skeleton with landmarks colored AND shaped by how
    many languages selected them. Color + shape both encode agreement count
    so the figure is readable in grayscale and for colorblind viewers.
    """
    n_langs = len(LANG_KEYS)
    fig, axes = plt.subplots(1, len(K_VALUES), figsize=(3.0 * len(K_VALUES), 4.2))
    fig.suptitle(
        f'Shared Landmark Selection Across Languages  —  {method}\n'
        f'(color & shape = # of {n_langs} languages that selected each landmark)',
        fontsize=16, fontweight='bold')

    base_color = '#e8e8e8'
    heat_cmap = plt.cm.YlOrRd
    bin_colors = [heat_cmap(t) for t in np.linspace(0.25, 1.0, n_langs)]
    # Accessibility: vary marker shape with agreement count (in addition to color)
    bin_markers = ['o', 's', '^', 'D', 'P', 'X'][:n_langs]

    consensus_log = []  # (k, n_shared, [indices]) for the all-langs-agree set

    for ax, k in zip(axes, K_VALUES):
        # Count how many languages selected each landmark at this K
        counts = np.zeros(543, dtype=int)
        for lang in LANG_KEYS:
            for i in all_idx[lang][method].get(k, set()):
                counts[i] += 1
        consensus_joints = sorted(np.where(counts == n_langs)[0].tolist())
        consensus_log.append((k, len(consensus_joints), consensus_joints))

        # Skeleton edges
        for a, b in POSE_CONNECTIONS:
            ga, gb = a + POSE_START, b + POSE_START
            if ga < 543 and gb < 543:
                ax.plot([ref_xy[ga, 0], ref_xy[gb, 0]],
                        [ref_xy[ga, 1], ref_xy[gb, 1]],
                        color='#cccccc', linewidth=0.6, zorder=1)
        for offset in (LH_START, RH_START):
            for a, b in HAND_CONNECTIONS:
                ga, gb = a + offset, b + offset
                ax.plot([ref_xy[ga, 0], ref_xy[gb, 0]],
                        [ref_xy[ga, 1], ref_xy[gb, 1]],
                        color='#cccccc', linewidth=0.6, zorder=1)

        # Unselected joints
        zero = np.where(counts == 0)[0]
        if len(zero):
            ax.scatter(ref_xy[zero, 0], ref_xy[zero, 1],
                       s=1.5, c=base_color, zorder=2, linewidths=0)

        # Selected landmarks, sized + colored + shaped by agreement count
        for c in range(1, n_langs + 1):
            sel = np.where(counts == c)[0]
            if not len(sel):
                continue
            size = 4 + 4 * c
            edge = 'black' if c == n_langs else 'white'
            ax.scatter(ref_xy[sel, 0], ref_xy[sel, 1],
                       s=size, c=[bin_colors[c - 1]], zorder=3,
                       linewidths=0.35, edgecolors=edge,
                       marker=bin_markers[c - 1])

        ax.set_title(f'K={k}\n{len(consensus_joints)}/{k} shared by all',
                     fontsize=13, fontweight='bold', pad=4)
        ax.set_aspect('equal')
        ax.axis('off')

    # Legend with both color AND shape (accessibility)
    legend_handles = [
        plt.Line2D([0], [0], marker='.', color='w',
                   markerfacecolor=base_color, markersize=6, label='Not selected')
    ]
    legend_handles += [
        plt.Line2D([0], [0], marker=bin_markers[i], color='w',
                   markerfacecolor=bin_colors[i], markeredgecolor='black',
                   markersize=11, label=f'{i+1} of {n_langs}')
        for i in range(n_langs)
    ]
    fig.legend(handles=legend_handles, loc='lower center',
               ncol=n_langs + 1, fontsize=12, frameon=True,
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.05, 1, 0.90])
    out = Path(output_dir) / f'fig5_consensus_skeleton_{method}.pdf'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    fig.savefig(str(out).replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')

    # Side-channel: per-K consensus set as JSON for downstream use
    consensus_dump = {
        str(k): {'count': n_shared, 'indices': inds}
        for (k, n_shared, inds) in consensus_log
    }
    json_out = Path(output_dir) / f'fig5_consensus_indices_{method}.json'
    with open(json_out, 'w') as f:
        json.dump(consensus_dump, f, indent=2)
    print(f'Saved {json_out}')


# ── Figure 6: Consensus skeleton, hand/pose-agnostic ────────────────────────

def fig6_consensus_skeleton_hand_agnostic(all_idx, ref_xy, output_dir, method='iterative'):
    """Like fig5, but treats L/R hand pairs and L/R pose pairs as the same
    canonical landmark when counting agreement. Removes handedness bias from
    the cross-lingual consensus. Color + shape both encode agreement count for
    accessibility."""
    n_langs = len(LANG_KEYS)
    mirror = build_lr_mirror()

    fig, axes = plt.subplots(1, len(K_VALUES), figsize=(3.0 * len(K_VALUES), 4.2))
    fig.suptitle(
        f'Shared Landmark Selection (Hand & Pose L/R-Agnostic)  —  {method}\n'
        f'(left/right hand and pose pairs treated as one canonical landmark)',
        fontsize=16, fontweight='bold')

    base_color = '#e8e8e8'
    heat_cmap = plt.cm.YlOrRd
    bin_colors = [heat_cmap(t) for t in np.linspace(0.25, 1.0, n_langs)]
    # Accessibility: vary marker shape with agreement count (in addition to color)
    bin_markers = ['o', 's', '^', 'D', 'P', 'X'][:n_langs]

    consensus_log = []

    for ax, k in zip(axes, K_VALUES):
        canonical_counts = {}
        for lang in LANG_KEYS:
            canon_set = {mirror[i] for i in all_idx[lang][method].get(k, set())}
            for ci in canon_set:
                canonical_counts[ci] = canonical_counts.get(ci, 0) + 1

        # Visualization: each original landmark shows its canonical's count
        counts = np.zeros(543, dtype=int)
        for i in range(543):
            counts[i] = canonical_counts.get(mirror[i], 0)

        consensus_canon = sorted(c for c, n in canonical_counts.items() if n == n_langs)
        consensus_log.append((k, len(consensus_canon), consensus_canon))

        for a, b in POSE_CONNECTIONS:
            ga, gb = a + POSE_START, b + POSE_START
            if ga < 543 and gb < 543:
                ax.plot([ref_xy[ga, 0], ref_xy[gb, 0]],
                        [ref_xy[ga, 1], ref_xy[gb, 1]],
                        color='#cccccc', linewidth=0.6, zorder=1)
        for offset in (LH_START, RH_START):
            for a, b in HAND_CONNECTIONS:
                ga, gb = a + offset, b + offset
                ax.plot([ref_xy[ga, 0], ref_xy[gb, 0]],
                        [ref_xy[ga, 1], ref_xy[gb, 1]],
                        color='#cccccc', linewidth=0.6, zorder=1)

        zero = np.where(counts == 0)[0]
        if len(zero):
            ax.scatter(ref_xy[zero, 0], ref_xy[zero, 1],
                       s=1.5, c=base_color, zorder=2, linewidths=0)

        for c in range(1, n_langs + 1):
            sel = np.where(counts == c)[0]
            if not len(sel):
                continue
            size = 4 + 4 * c
            edge = 'black' if c == n_langs else 'white'
            ax.scatter(ref_xy[sel, 0], ref_xy[sel, 1],
                       s=size, c=[bin_colors[c - 1]], zorder=3,
                       linewidths=0.35, edgecolors=edge,
                       marker=bin_markers[c - 1])

        ax.set_title(f'K={k}\n{len(consensus_canon)} canonical shared by all',
                     fontsize=13, fontweight='bold', pad=4)
        ax.set_aspect('equal')
        ax.axis('off')

    # Legend with both color AND shape (accessibility)
    legend_handles = [
        plt.Line2D([0], [0], marker='.', color='w',
                   markerfacecolor=base_color, markersize=6, label='Not selected')
    ]
    legend_handles += [
        plt.Line2D([0], [0], marker=bin_markers[i], color='w',
                   markerfacecolor=bin_colors[i], markeredgecolor='black',
                   markersize=11, label=f'{i+1} of {n_langs}')
        for i in range(n_langs)
    ]
    fig.legend(handles=legend_handles, loc='lower center',
               ncol=n_langs + 1, fontsize=12, frameon=True,
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.05, 1, 0.88])
    out = Path(output_dir) / f'fig6_consensus_hand_agnostic_{method}.pdf'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    fig.savefig(str(out).replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')

    consensus_dump = {
        str(k): {'count': n_shared, 'canonical_indices': inds}
        for (k, n_shared, inds) in consensus_log
    }
    json_out = Path(output_dir) / f'fig6_consensus_indices_hand_agnostic_{method}.json'
    with open(json_out, 'w') as f:
        json.dump(consensus_dump, f, indent=2)
    print(f'Saved {json_out}')


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='plots/shared_skeleton',
                        help='Output directory for figures')
    parser.add_argument('--ref-npy', default=REFERENCE_NPY,
                        help='Path to reference landmarks .npy file')
    parser.add_argument('--ref-frame', type=int, default=REFERENCE_FRAME,
                        help='Frame index to use as reference skeleton')
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('Loading index files...')
    all_idx = load_all_indices()

    # Report coverage
    for lang in LANG_KEYS:
        for method in ('topk', 'iterative'):
            loaded_ks = sorted(all_idx[lang][method].keys())
            print(f'  {lang} / {method}: K={loaded_ks}')

    print('\nLoading reference skeleton...')
    ref_data = np.load(args.ref_npy)
    frame = ref_data[args.ref_frame]   # (543, 4)
    # Use x, y coordinates; flip y so head is at top
    ref_xy = np.stack([frame[:, 0], -frame[:, 1]], axis=1)  # (543, 2)
    print(f'  Reference frame {args.ref_frame}: {(~np.isnan(frame[:, 0])).sum()}/543 valid joints')
    # Override the natural pose with a canonical front-view T-pose: arms straight
    # out, fingers spread, legs vertical. Keeps the face mesh rescaled to fit
    # the canonical head. Every joint is in a clean, distinguishable position.
    ref_xy = build_t_pose_skeleton(ref_xy)

    print('\nGenerating Figure 1: Skeleton grid (top-K)...')
    fig1_skeleton_grid(all_idx, ref_xy, out_dir, method='topk')

    print('Generating Figure 1 (iterative)...')
    fig1_skeleton_grid(all_idx, ref_xy, out_dir, method='iterative')

    print('Generating Figure 1b: Top-K vs Iterative at K=10...')
    fig1b_topk_vs_iter(all_idx, ref_xy, out_dir, k=10)

    print('Generating Figure 1b: Top-K vs Iterative at K=48...')
    fig1b_topk_vs_iter(all_idx, ref_xy, out_dir, k=48)

    print('\nGenerating Figure 2: Body part stacked bars...')
    fig2_body_part_bars(all_idx, out_dir)

    print('\nGenerating Figure 3: Cross-lingual Jaccard heatmap (top-K)...')
    fig3_jaccard_heatmap(all_idx, out_dir, method='topk')

    print('Generating Figure 3 (iterative)...')
    fig3_jaccard_heatmap(all_idx, out_dir, method='iterative')

    print('\nGenerating Figure 4: Probability curves...')
    fig4_probability_curves(out_dir)

    print('\nGenerating Figure 5: Consensus skeleton (iterative)...')
    fig5_consensus_skeleton(all_idx, ref_xy, out_dir, method='iterative')

    print('Generating Figure 5 (top-K)...')
    fig5_consensus_skeleton(all_idx, ref_xy, out_dir, method='topk')

    print('\nGenerating Figure 6: Consensus skeleton, hand/pose-agnostic (iterative)...')
    fig6_consensus_skeleton_hand_agnostic(all_idx, ref_xy, out_dir, method='iterative')

    print('Generating Figure 6 (top-K)...')
    fig6_consensus_skeleton_hand_agnostic(all_idx, ref_xy, out_dir, method='topk')

    print(f'\nAll figures saved to {out_dir}/')


if __name__ == '__main__':
    main()