"""
Viewer for segmentation of alumininium
  - 'grain'  : grain-boundary segmentation (1 class)
  - 'phase'  : multi-phase segmentation    (3 classes: matrix, Mg2Si, AlFeSi)
Requirements:
  pip install torch segmentation_models_pytorch imageio opencv-python matplotlib numpy
"""
# USER CONFIGURATION
MODE = 'grain' # set to 'grain'  or  'phase'

MODEL_PATH      = 'path to DL model file' 
ENCODER         = 'resnet18' #this must be same as DL model training parameters
ENCODER_WEIGHTS = 'ssl' #this must be same as DL model training parameters
THRESHOLD       = 0.5
#Input
IMAGE_PATH      = 'path to single image'   # single file
IMAGE_DIR       = None#'path to image folder'   # folder  (overrides IMAGE_PATH when not None)
# Ground-truth masks (optional for IoU)
MASK_PATH       = None   # single file  (paired with IMAGE_PATH)
MASK_DIR        = None   # folder       (paired with IMAGE_DIR)
#Scale images, if no scale, put None
SCALE_UM_PER_PX = 0.77992   # µm per pixel
# Grain/particle filter
MIN_AREA_PX     = 50     # ignore connected components smaller than this
DILATION_RADIUS = 2      # grain-boundary dilation before flood-fill
# Save directory (defaults to same folder as model)
import os
SAVE_DIR        = os.path.dirname(MODEL_PATH)

# CLASS / COLOUR DEFINITIONS
if MODE == 'phase':
    NUM_CLASSES  = 3
    CLASS_VALUES = {
        'matrix': [0,   0,   0  ],
        'Mg2Si':  [255, 0,   0  ],
        'AlFeSi': [0,   255, 0  ],
    }
    OVERLAY_COLORS = {
        'matrix': None,          
        'Mg2Si':  [255, 0,   0  ],
        'AlFeSi': [0,   255, 0  ],
    }
else:   # grain
    NUM_CLASSES  = 1
    CLASS_VALUES = {
        'boundary': 255
    }
    OVERLAY_COLORS = {
        'boundary': [255, 255, 0]
    }
OVERLAY_ALPHA = 0.4

# IMPORTS
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import imageio
import cv2
import torch
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button
import segmentation_models_pytorch as smp

# DEVICE (run on GPU)
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print(f'Using device: {device}')

# MODEL LOADING
model = smp.Unet(
    encoder_name=ENCODER,
    encoder_weights=None,
    in_channels=3,
    classes=NUM_CLASSES,
    activation=None,
)

checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
if 'state_dict' in checkpoint:
    model.load_state_dict(checkpoint['state_dict'])
    print(f"Loaded checkpoint — epoch {checkpoint.get('epoch', '?')}  "
          f"val_loss={checkpoint.get('val_loss', 0):.4f}  "
          f"val_iou={checkpoint.get('val_iou', 0):.4f}")
else:
    model.load_state_dict(checkpoint)
    print('Loaded raw state dict.')

model = model.to(device)
model.eval()

preprocessing_fn = smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)

# INFERENCE HELPERS
def load_image(path: str) -> np.ndarray:
    img = imageio.imread(path)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[2] == 4:
        img = img[..., :3]
    return img.astype(np.uint8)

def preprocess_image(image: np.ndarray):
    H, W = image.shape[:2]
    pad_h = (32 - H % 32) % 32
    pad_w = (32 - W % 32) % 32
    if pad_h > 0 or pad_w > 0:
        image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    img = preprocessing_fn(image).transpose(2, 0, 1).astype('float32')
    return torch.from_numpy(img).unsqueeze(0), (pad_h, pad_w)

def run_inference(image: np.ndarray) -> np.ndarray:
    """Returns H×W×C float32 probability array (original image size)."""
    H_orig, W_orig = image.shape[:2]
    tensor, (pad_h, pad_w) = preprocess_image(image)
    tensor = tensor.to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.sigmoid(logits).squeeze(0).cpu().numpy()
    probs = probs[:, :H_orig, :W_orig]
    return probs.transpose(1, 2, 0)   # H×W×C

def pred_to_rgb(pred_probs: np.ndarray) -> np.ndarray:
    H, W, C = pred_probs.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    if MODE == 'grain':
        rgb[pred_probs[..., 0] > THRESHOLD] = [255, 255, 255]
    else:
        colors = list(CLASS_VALUES.values())
        above  = pred_probs.max(axis=-1) > THRESHOLD
        best   = np.argmax(pred_probs, axis=-1)
        for c, color in enumerate(colors):
            rgb[(best == c) & above] = color
    return rgb

def overlay_on_image(image: np.ndarray, pred_probs: np.ndarray) -> np.ndarray:
    out = image.copy().astype(np.float32)
    if MODE == 'grain':
        mask  = pred_probs[..., 0] > THRESHOLD
        color = OVERLAY_COLORS['boundary']
        for ch, val in enumerate(color):
            out[..., ch] = np.where(mask, out[..., ch] * (1 - OVERLAY_ALPHA) + val * OVERLAY_ALPHA, out[..., ch])
    else:
        for c, (name, color) in enumerate(CLASS_VALUES.items()):
            if OVERLAY_COLORS[name] is None:
                continue
            mask = pred_probs[..., c] > THRESHOLD
            for ch, val in enumerate(color):
                out[..., ch] = np.where(mask, out[..., ch] * (1 - OVERLAY_ALPHA) + val * OVERLAY_ALPHA, out[..., ch])
    return np.clip(out, 0, 255).astype(np.uint8)

def rgb_mask_to_onehot(mask_raw: np.ndarray) -> np.ndarray:
    H, W = mask_raw.shape[:2]
    if MODE == 'grain':
        gray   = mask_raw if mask_raw.ndim == 2 else mask_raw[..., 0]
        binary = (gray > 127).astype(np.uint8)
        return binary[..., np.newaxis]
    else:
        onehot = np.zeros((H, W, NUM_CLASSES), dtype=np.uint8)
        for c, color in enumerate(CLASS_VALUES.values()):
            onehot[..., c] = np.all(mask_raw == color, axis=-1)
        return onehot

def compute_iou(pred_probs: np.ndarray, gt_onehot: np.ndarray) -> dict:
    preds = pred_probs > THRESHOLD
    ious  = {}
    for c, name in enumerate(CLASS_VALUES.keys()):
        p = preds[..., c]
        g = gt_onehot[..., c].astype(bool)
        ious[name] = (p & g).sum() / ((p | g).sum() + 1e-6)
    ious['mean'] = float(np.mean(list(ious.values())))
    return ious

# PARTICLE/GRAIN MEASUREMENT
def feret_diameter(mask_single: np.ndarray) -> tuple[float, float]:
    """Return (min_feret, max_feret) in pixels for a binary mask."""
    pts = np.column_stack(np.where(mask_single))   # (N, 2) row,col
    if len(pts) < 2:
        return 0.0, 0.0
    pts_xy = pts[:, ::-1].astype(np.float32)       # (N, 2) x,y
    # convex hull
    hull = cv2.convexHull(pts_xy.reshape(-1, 1, 2))
    hull = hull[:, 0, :]                             # (M, 2)
    if len(hull) < 2:
        d = float(np.linalg.norm(pts_xy.max(0) - pts_xy.min(0)))
        return d, d
    # rotating calipers via brute-force over hull edges (fast enough for hull)
    max_d = 0.0
    min_d = float('inf')
    n = len(hull)
    # max feret = max distance between any two hull points
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(hull[i] - hull[j]))
            if d > max_d:
                max_d = d
    # min feret ≈ minimum width (project hull onto perpendicular to each edge)
    for i in range(n):
        p1 = hull[i]
        p2 = hull[(i + 1) % n]
        edge = p2 - p1
        length = np.linalg.norm(edge)
        if length < 1e-9:
            continue
        normal = np.array([-edge[1], edge[0]]) / length
        projections = hull @ normal
        width = projections.max() - projections.min()
        if width < min_d:
            min_d = width
    return float(min_d), float(max_d)

def measure_components(pred_probs: np.ndarray) -> dict:
    """
    Find connected components in the prediction and measure each one.
    Returns a dict keyed by class name, each containing a list of grain dicts.
    """
    H, W = pred_probs.shape[:2]
    border_margin = 1   # exclude touching-border components

    all_classes = {}

    if MODE == 'grain':
        # Invert: grain interiors are regions *between* boundaries
        boundary_mask = (pred_probs[..., 0] > THRESHOLD).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * DILATION_RADIUS + 1, 2 * DILATION_RADIUS + 1)
        )
        dilated = cv2.dilate(boundary_mask, kernel, iterations=1)
        grain_mask = cv2.bitwise_not(dilated)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            grain_mask, connectivity=8
        )
        grains = []
        for lid in range(1, num_labels):
            area = stats[lid, cv2.CC_STAT_AREA]
            if area < MIN_AREA_PX:
                continue
            x, y = stats[lid, cv2.CC_STAT_LEFT], stats[lid, cv2.CC_STAT_TOP]
            bw, bh = stats[lid, cv2.CC_STAT_WIDTH], stats[lid, cv2.CC_STAT_HEIGHT]
            if x <= border_margin or y <= border_margin or (x + bw) >= W - border_margin or (y + bh) >= H - border_margin:
                continue
            single = (labels == lid).astype(np.uint8)
            min_f, max_f = feret_diameter(single)
            entry = {
                'label':      lid,
                'class_name': 'grain',
                'area_px':    int(area),
                'centroid_x': float(centroids[lid][0]),
                'centroid_y': float(centroids[lid][1]),
                'feret_min':  min_f,
                'feret_max':  max_f,
                'aspect_ratio': (max_f / min_f) if min_f > 0 else 0,
            }
            if SCALE_UM_PER_PX is not None:
                s2 = SCALE_UM_PER_PX ** 2
                entry['area_um2']    = area * s2
                entry['feret_min_um'] = min_f * SCALE_UM_PER_PX
                entry['feret_max_um'] = max_f * SCALE_UM_PER_PX
            grains.append(entry)
        all_classes['grain'] = {'components': grains, 'labels': labels}

    else:   # phase
        best  = np.argmax(pred_probs, axis=-1)
        above = pred_probs.max(axis=-1) > THRESHOLD

        for c, name in enumerate(CLASS_VALUES.keys()):
            if OVERLAY_COLORS.get(name) is None:
                continue   # skip matrix
            class_mask = ((best == c) & above).astype(np.uint8) * 255
            # small morphological clean-up
            kernel = np.ones((3, 3), np.uint8)
            class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_OPEN, kernel)

            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                class_mask, connectivity=8
            )
            particles = []
            for lid in range(1, num_labels):
                area = stats[lid, cv2.CC_STAT_AREA]
                if area < MIN_AREA_PX:
                    continue
                x, y = stats[lid, cv2.CC_STAT_LEFT], stats[lid, cv2.CC_STAT_TOP]
                bw, bh = stats[lid, cv2.CC_STAT_WIDTH], stats[lid, cv2.CC_STAT_HEIGHT]
                # allow edge particles for phases (they can be cut by field of view)
                single = (labels == lid).astype(np.uint8)
                min_f, max_f = feret_diameter(single)
                entry = {
                    'label':       lid,
                    'class_name':  name,
                    'area_px':     int(area),
                    'centroid_x':  float(centroids[lid][0]),
                    'centroid_y':  float(centroids[lid][1]),
                    'feret_min':   min_f,
                    'feret_max':   max_f,
                    'aspect_ratio': (max_f / min_f) if min_f > 0 else 0,
                }
                if SCALE_UM_PER_PX is not None:
                    s2 = SCALE_UM_PER_PX ** 2
                    entry['area_um2']     = area * s2
                    entry['feret_min_um'] = min_f * SCALE_UM_PER_PX
                    entry['feret_max_um'] = max_f * SCALE_UM_PER_PX
                particles.append(entry)
            all_classes[name] = {'components': particles, 'labels': labels}

    return all_classes

# FILE LIST CONSTRUCTION
VALID_EXT = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')

def build_file_list():
    if IMAGE_DIR is not None:
        img_files  = sorted([f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(VALID_EXT)])
        img_paths  = [os.path.join(IMAGE_DIR, f) for f in img_files]
        mask_paths = []
        if MASK_DIR is not None:
            msk_files = sorted([f for f in os.listdir(MASK_DIR) if f.lower().endswith(VALID_EXT)])
            mask_paths = [os.path.join(MASK_DIR, f) for f in msk_files]
            assert len(mask_paths) == len(img_paths), \
                f'Image/mask count mismatch: {len(img_paths)} images vs {len(mask_paths)} masks'
        else:
            mask_paths = [None] * len(img_paths)
    else:
        img_paths  = [IMAGE_PATH]
        mask_paths = [MASK_PATH]

    return img_paths, mask_paths

# VIEWER SETTINGS
THEME = {
    'bg':          '#0d1117',
    'panel':       '#161b22',
    'accent':      '#58a6ff',
    'accent2':     '#3fb950',
    'warn':        '#f78166',
    'text':        '#e6edf3',
    'subtext':     '#8b949e',
    'tooltip_bg':  '#1c2128',
    'highlight':   '#ffa657',
    'btn_bg':      '#21262d',
    'btn_border':  '#30363d',
}
PHASE_PALETTE = {
    'Mg2Si':  '#ff6b6b',
    'AlFeSi': '#51cf66',
    'grain':  '#74c0fc',
}
# INTERACTIVE VIEWER
class SegmentationViewer:
    """
    Interactive matplotlib viewer.
    Left panel  : image with overlay; click to inspect a component.
    Right panels: stats sidebar + histogram.
    Buttons     : ◀  ▶  💾
    """

    def __init__(self, img_paths: list, mask_paths: list):
        self.img_paths  = img_paths
        self.mask_paths = mask_paths
        self.n          = len(img_paths)
        self.idx        = 0

        self._build_figure()
        self._load_current()
        plt.show()

    #Layout
    def _build_figure(self):
        matplotlib.rcParams['toolbar'] = 'None'
        self.fig = plt.figure(figsize=(18, 9), facecolor=THEME['bg'])
        self.fig.canvas.manager.set_window_title('Segmentation Viewer')

        # GridSpec: image | info panel | histogram
        from matplotlib.gridspec import GridSpec
        gs = GridSpec(3, 3, figure=self.fig,
                      left=0.02, right=0.98, top=0.92, bottom=0.10,
                      hspace=0.35, wspace=0.25,
                      width_ratios=[2.5, 1, 1],
                      height_ratios=[1, 1, 1])

        self.ax_img  = self.fig.add_subplot(gs[:, 0])   # full left column
        self.ax_info = self.fig.add_subplot(gs[0:2, 1])  # top-mid: stats text
        self.ax_hist = self.fig.add_subplot(gs[0:2, 2])  # top-right: histogram
        self.ax_sum  = self.fig.add_subplot(gs[2, 1:])   # bottom: summary table

        for ax in (self.ax_img, self.ax_info, self.ax_hist, self.ax_sum):
            ax.set_facecolor(THEME['panel'])
            for spine in ax.spines.values():
                spine.set_edgecolor(THEME['btn_border'])
            ax.tick_params(colors=THEME['subtext'], labelsize=8)
            ax.xaxis.label.set_color(THEME['subtext'])
            ax.yaxis.label.set_color(THEME['subtext'])
            ax.title.set_color(THEME['text'])

        self.ax_img.axis('off')
        self.ax_info.axis('off')
        self.ax_sum.axis('off')

        # Title
        self.title_txt = self.fig.text(
            0.5, 0.96, '', ha='center', va='top',
            color=THEME['text'], fontsize=13, fontweight='bold',
            fontfamily='monospace'
        )

        # Navigation buttons
        btn_style = dict(color=THEME['btn_bg'], hovercolor=THEME['panel'])
        ax_prev = self.fig.add_axes([0.30, 0.02, 0.08, 0.05])
        ax_next = self.fig.add_axes([0.60, 0.02, 0.08, 0.05])
        ax_save = self.fig.add_axes([0.45, 0.02, 0.08, 0.05])

        self.btn_prev = Button(ax_prev, '◀  Prev', **btn_style)
        self.btn_next = Button(ax_next, 'Next  ▶', **btn_style)
        self.btn_save = Button(ax_save, '💾  Save', **btn_style)

        for btn in (self.btn_prev, self.btn_next, self.btn_save):
            btn.label.set_color(THEME['text'])
            btn.label.set_fontsize(10)

        self.btn_prev.on_clicked(self._prev)
        self.btn_next.on_clicked(self._next)
        self.btn_save.on_clicked(self._save)

        # Counter label
        self.counter_txt = self.fig.text(
            0.5, 0.025, '', ha='center',
            color=THEME['subtext'], fontsize=9
        )

        # Annotation state
        self._ann_tooltip   = None
        self._ann_highlight = None
        self._ann_hist_vl   = None

        self.fig.canvas.mpl_connect('button_press_event', self._on_click)

    # Data loading/inference
    def _load_current(self):
        img_path  = self.img_paths[self.idx]
        mask_path = self.mask_paths[self.idx]

        print(f'\n[{self.idx + 1}/{self.n}] {os.path.basename(img_path)}')

        self.image     = load_image(img_path)
        self.img_path  = img_path

        print('  Running inference…')
        self.pred_probs = run_inference(self.image)
        self.overlay    = overlay_on_image(self.image, self.pred_probs)

        print('  Measuring components…')
        self.components = measure_components(self.pred_probs)

        # Ground truth (optional)
        self.iou_str = ''
        if mask_path is not None:
            gt_raw = imageio.imread(mask_path).astype(np.uint8)
            if gt_raw.ndim == 2:
                gt_raw = np.stack([gt_raw] * 3, axis=-1)
            if gt_raw.shape[2] == 4:
                gt_raw = gt_raw[..., :3]
            gt_onehot = rgb_mask_to_onehot(gt_raw)
            ious = compute_iou(self.pred_probs, gt_onehot)
            parts = [f"{k}: {v:.3f}" for k, v in ious.items()]
            self.iou_str = '  IoU → ' + '   '.join(parts)
            print(' ', self.iou_str)

        self._refresh_display()

    def _refresh_display(self):
        # Clear annotation state
        self._ann_tooltip   = None
        self._ann_highlight = None
        self._ann_hist_vl   = None

        self.ax_img.cla()
        self.ax_img.imshow(self.overlay)
        self.ax_img.axis('off')

        name = os.path.basename(self.img_path)
        self.title_txt.set_text(f'{name}   [{MODE.upper()} MODE]')
        self.counter_txt.set_text(f'Image {self.idx + 1} of {self.n}   {self.iou_str}')

        self._draw_legend()
        self._draw_info_panel(None)
        self._draw_histogram()
        self._draw_summary()

        self.fig.canvas.draw_idle()

    # Legend
    def _draw_legend(self):
        if MODE == 'phase':
            patches = [
                mpatches.Patch(color=[v / 255 for v in color], label=name)
                for name, color in CLASS_VALUES.items()
                if OVERLAY_COLORS.get(name) is not None
            ]
        else:
            patches = [mpatches.Patch(color=[v / 255 for v in OVERLAY_COLORS['boundary']], label='boundary')]

        self.ax_img.legend(
            handles=patches, loc='lower left',
            fontsize=8, framealpha=0.7,
            facecolor=THEME['tooltip_bg'], edgecolor=THEME['btn_border'],
            labelcolor=THEME['text']
        )

    # ── Info panel (right side)
    def _draw_info_panel(self, component: dict | None):
        self.ax_info.cla()
        self.ax_info.set_facecolor(THEME['panel'])
        self.ax_info.axis('off')
        self.ax_info.set_title('Component Info', color=THEME['text'], fontsize=10, pad=6)

        if component is None:
            self.ax_info.text(0.5, 0.5, 'Click a component\non the image',
                              ha='center', va='center',
                              color=THEME['subtext'], fontsize=10,
                              transform=self.ax_info.transAxes)
            return

        lines = []
        cname = component.get('class_name', '?')
        color = PHASE_PALETTE.get(cname, THEME['accent'])

        lines.append(('Class',        cname,                      color))
        lines.append(('Label',        str(component['label']),    THEME['text']))
        lines.append(('Area',         f"{component['area_px']:,} px²", THEME['text']))

        if 'area_um2' in component:
            lines.append(('',         f"{component['area_um2']:.2f} µm²", THEME['subtext']))

        lines.append(('Feret max',    f"{component['feret_max']:.1f} px",  THEME['text']))
        lines.append(('Feret min',    f"{component['feret_min']:.1f} px",  THEME['text']))

        if 'feret_max_um' in component:
            lines.append(('',         f"↑ {component['feret_max_um']:.2f} / {component['feret_min_um']:.2f} µm", THEME['subtext']))

        lines.append(('Aspect ratio', f"{component['aspect_ratio']:.2f}",  THEME['text']))
        lines.append(('Centroid',     f"({component['centroid_x']:.0f}, {component['centroid_y']:.0f})", THEME['subtext']))

        y = 0.93
        dy = 0.088
        for label, value, col in lines:
            if label:
                self.ax_info.text(0.05, y, f'{label}:', color=THEME['subtext'],
                                  fontsize=8.5, transform=self.ax_info.transAxes, va='top')
            self.ax_info.text(0.48, y, value, color=col,
                              fontsize=8.5, transform=self.ax_info.transAxes, va='top',
                              fontweight='bold' if label else 'normal')
            y -= dy

    # Histogram
    def _draw_histogram(self):
        self.ax_hist.cla()
        self.ax_hist.set_facecolor(THEME['panel'])
        for spine in self.ax_hist.spines.values():
            spine.set_edgecolor(THEME['btn_border'])
        self.ax_hist.tick_params(colors=THEME['subtext'], labelsize=7)
        self.ax_hist.set_title('Area distribution (px²)', color=THEME['text'], fontsize=9, pad=4)
        self.ax_hist.set_xlabel('Area (px²)', color=THEME['subtext'], fontsize=8)
        self.ax_hist.set_ylabel('Count',      color=THEME['subtext'], fontsize=8)

        # Collect all areas across classes
        all_areas = []
        for cname, cdata in self.components.items():
            color = PHASE_PALETTE.get(cname, THEME['accent'])
            areas = [g['area_px'] for g in cdata['components']]
            if areas:
                self.ax_hist.hist(areas, bins=25, color=color, alpha=0.65,
                                  edgecolor='none', label=cname)
                all_areas.extend(areas)

        if all_areas:
            mean_a = np.mean(all_areas)
            self.ax_hist.axvline(mean_a, color=THEME['warn'], lw=1.5,
                                 linestyle='--', label=f'mean {mean_a:.0f}')

        self.ax_hist.legend(fontsize=7, facecolor=THEME['tooltip_bg'],
                            edgecolor=THEME['btn_border'], labelcolor=THEME['text'])
        self._ann_hist_vl = None

    # Summary table
    def _draw_summary(self):
        self.ax_sum.cla()
        self.ax_sum.set_facecolor(THEME['panel'])
        self.ax_sum.axis('off')
        self.ax_sum.set_title('Dataset summary', color=THEME['text'], fontsize=9, pad=4)

        rows  = []
        cols  = ['Class', 'Count', 'Mean area (px²)', 'Median (px²)', 'Mean Feret max (px)']
        if SCALE_UM_PER_PX is not None:
            cols += ['Mean area (µm²)', 'Mean Feret max (µm)']

        for cname, cdata in self.components.items():
            comps = cdata['components']
            if not comps:
                continue
            areas  = np.array([g['area_px']   for g in comps])
            ferets = np.array([g['feret_max']  for g in comps])
            row = [cname, len(comps),
                   f'{areas.mean():.0f}',  f'{np.median(areas):.0f}',
                   f'{ferets.mean():.1f}']
            if SCALE_UM_PER_PX is not None:
                row += [f"{areas.mean() * SCALE_UM_PER_PX**2:.2f}",
                        f"{ferets.mean() * SCALE_UM_PER_PX:.2f}"]
            rows.append(row)

        if not rows:
            self.ax_sum.text(0.5, 0.5, 'No components found',
                             ha='center', va='center',
                             color=THEME['subtext'], fontsize=9,
                             transform=self.ax_sum.transAxes)
            return

        tbl = self.ax_sum.table(
            cellText=rows, colLabels=cols,
            loc='center', cellLoc='center'
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_facecolor(THEME['panel'] if r > 0 else THEME['btn_bg'])
            cell.set_edgecolor(THEME['btn_border'])
            cell.set_text_props(color=THEME['text'] if r > 0 else THEME['accent'])
        tbl.scale(1, 1.4)

    # Click handler
    def _on_click(self, event):
        if event.inaxes is not self.ax_img:
            return
        if event.xdata is None or event.ydata is None:
            return

        px = int(event.xdata + 0.5)
        py = int(event.ydata + 0.5)

        H, W = self.image.shape[:2]
        if not (0 <= py < H and 0 <= px < W):
            return

        # Find which component was clicked
        clicked = None
        for cname, cdata in self.components.items():
            labels = cdata['labels']
            if labels.shape[0] > py and labels.shape[1] > px:
                lid = labels[py, px]
                if lid == 0:
                    continue
                comp = next((g for g in cdata['components'] if g['label'] == lid), None)
                if comp is not None:
                    clicked = comp
                    clicked_labels = labels
                    break

        # Clear old annotations
        if self._ann_tooltip is not None:
            try:
                self._ann_tooltip.remove()
            except Exception:
                pass
            self._ann_tooltip = None

        if self._ann_highlight is not None:
            try:
                for ln in self._ann_highlight:
                    ln.remove()
            except Exception:
                pass
            self._ann_highlight = None

        if self._ann_hist_vl is not None:
            try:
                self._ann_hist_vl.remove()
            except Exception:
                pass
            self._ann_hist_vl = None

        self._draw_info_panel(clicked)

        if clicked is None:
            self.fig.canvas.draw_idle()
            return

        # Tooltip
        cname  = clicked['class_name']
        color  = PHASE_PALETTE.get(cname, THEME['highlight'])
        tip_lines = [
            f"#{clicked['label']}  {cname}",
            f"Area: {clicked['area_px']:,} px²",
        ]
        if 'area_um2' in clicked:
            tip_lines.append(f"       {clicked['area_um2']:.2f} µm²")
        tip_lines.append(f"Feret: {clicked['feret_max']:.1f} / {clicked['feret_min']:.1f} px")

        self._ann_tooltip = self.ax_img.annotate(
            '\n'.join(tip_lines),
            xy=(px, py), xytext=(18, -35), textcoords='offset points',
            color=THEME['text'], fontsize=8.5,
            fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.5', fc=THEME['tooltip_bg'],
                      alpha=0.88, ec=color, lw=1.5),
            arrowprops=dict(arrowstyle='->', color=color, lw=1.5),
        )

        # Contour highlight
        region = (clicked_labels == clicked['label']).astype(np.uint8) * 255
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lines = []
        for cnt in contours:
            pts = cnt[:, 0, :]
            ln, = self.ax_img.plot(pts[:, 0], pts[:, 1], color=color, lw=2.0)
            lines.append(ln)
        self._ann_highlight = lines

        # Histogram vertical line
        vl = self.ax_hist.axvline(clicked['area_px'], color=color, lw=1.5,
                                  linestyle='-', alpha=0.9)
        self._ann_hist_vl = vl

        self.fig.canvas.draw_idle()

    # Navigation
    def _prev(self, _event):
        if self.idx > 0:
            self.idx -= 1
            self._load_current()

    def _next(self, _event):
        if self.idx < self.n - 1:
            self.idx += 1
            self._load_current()

    # Save
    def _save(self, _event):
        os.makedirs(SAVE_DIR, exist_ok=True)
        basename = os.path.splitext(os.path.basename(self.img_path))[0]
        out_path = os.path.join(SAVE_DIR, f'{basename}_{MODE}_overlay.png')
        imageio.imwrite(out_path, self.overlay)

        pred_rgb  = pred_to_rgb(self.pred_probs)
        pred_path = os.path.join(SAVE_DIR, f'{basename}_{MODE}_prediction.png')
        imageio.imwrite(pred_path, pred_rgb)

        print(f'  Saved overlay   → {out_path}')
        print(f'  Saved prediction→ {pred_path}')

        self.title_txt.set_text(f'✓ Saved!   {os.path.basename(self.img_path)}')
        self.fig.canvas.draw_idle()
        import threading
        def _reset():
            import time; time.sleep(1.5)
            self.title_txt.set_text(
                f'{os.path.basename(self.img_path)}   [{MODE.upper()} MODE]')
            self.fig.canvas.draw_idle()
        threading.Thread(target=_reset, daemon=True).start()

# ENTRY POINT
if __name__ == '__main__':
    img_paths, mask_paths = build_file_list()
    print(f'\nFound {len(img_paths)} image(s) in {MODE} mode.')
    SegmentationViewer(img_paths, mask_paths)