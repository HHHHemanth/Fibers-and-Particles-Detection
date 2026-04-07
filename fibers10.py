import cv2
import numpy as np
import os
import math
from skimage.filters import frangi, sato
from tkinter import Tk, filedialog
from tifffile import TiffFile
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from datetime import datetime
from reportlab.platypus import Flowable
from collections import deque
import copy
import threading
import time
import heapq
# =====================================================
# USER CONTROLS
# =====================================================
# ----------------------------
# OUTPUT FOLDER FROM USER
# ----------------------------
while True:
    output_folder = input("Enter output folder name: ").strip()
    if not output_folder:
        print("❌ Cannot be empty")
        continue
    if os.path.exists(output_folder):
        print("❌ Already exists, try another name")
        continue
    os.makedirs(output_folder)
    break
CROP_BOTTOM_PIXELS = 40
MIN_FIBER_AREA = 20
EDGE_LENGTH_FRACTION = 8
MIN_ASPECT_RATIO = 1.2
MIN_PATH_LENGTH_PX = 8
# =====================================================

# -----------------------------------------------------
# Helpers
# -----------------------------------------------------

def iso_histogram_threshold(image):
    hist = cv2.calcHist([image], [0], None, [256], [0,256]).flatten()

    # smooth histogram
    hist_smooth = cv2.GaussianBlur(hist, (11,1), 0)

    # find peaks
    peaks = []
    for i in range(1, 255):
        if hist_smooth[i] > hist_smooth[i-1] and hist_smooth[i] > hist_smooth[i+1]:
            peaks.append(i)

    peaks = sorted(peaks, key=lambda x: hist_smooth[x], reverse=True)

    if len(peaks) >= 2:
        p1, p2 = peaks[:2]
        low, high = sorted([p1, p2])
        threshold = int((low + high) / 2)
    else:
        threshold = int(np.mean(image))

    return threshold

def get_neighbors(y, x, skel):
    nbrs = []
    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < skel.shape[0] and 0 <= nx < skel.shape[1]:
                if skel[ny, nx]:
                    nbrs.append((ny, nx))
    return nbrs
def interpolate_line(p1, p2):
    y1, x1 = p1
    y2, x2 = p2

    points = []
    steps = int(max(abs(y2 - y1), abs(x2 - x1)))

    for i in range(steps + 1):
        t = i / steps if steps != 0 else 0
        y = int(y1 + t * (y2 - y1))
        x = int(x1 + t * (x2 - x1))
        points.append((y, x))

    return points


def astar_trace(start, goal, mask):
    h, w = mask.shape

    def heuristic(a, b):
        return math.hypot(a[0]-b[0], a[1]-b[1])

    open_set = []
    heapq.heappush(open_set, (0, start))

    came_from = {}
    g_score = {start: 0}

    MAX_STEPS = 5000
    steps = 0

    while open_set:
        steps += 1
        if steps > MAX_STEPS:
            return []

        _, current = heapq.heappop(open_set)

        # stop near goal
        if abs(current[0]-goal[0]) < 2 and abs(current[1]-goal[1]) < 2:
            came_from[goal] = current
            break

        for dy in [-1,0,1]:
            for dx in [-1,0,1]:

                ny, nx = current[0]+dy, current[1]+dx

                if not (0 <= ny < h and 0 <= nx < w):
                    continue

                if mask[ny, nx] == 0:
                    continue  # only move on fiber

                neighbor = (ny, nx)

                tentative_g = g_score[current] + math.hypot(dy, dx)

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    g_score[neighbor] = tentative_g

                    f_score = tentative_g + heuristic(neighbor, goal)

                    heapq.heappush(open_set, (f_score, neighbor))
                    came_from[neighbor] = current

    # reconstruct path
    if goal not in came_from:
        return []

    path = []
    curr = goal
    while curr in came_from:
        path.append(curr)
        curr = came_from[curr]

    path.append(start)
    path.reverse()

    return path

def process_fiber(points, mask):
    global fibers_drawn

    full_path = []

    for i in range(len(points)-1):
        seg = astar_trace(points[i], points[i+1], mask)

        if len(seg) == 0:
            print("⚠️ A* failed → using straight line")
            seg = interpolate_line(points[i], points[i+1])

        full_path.extend(seg)
        print(f"Segment {i}: length = {len(seg)}")

    if len(full_path) > 2:
        fibers_drawn.append(full_path)
def angle_between(v1, v2):
    v1 = np.array(v1, float)
    v2 = np.array(v2, float)
    cosang = np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-6)
    return math.acos(np.clip(cosang, -1, 1))


# -----------------------------------------------------
# 1. Read image
# -----------------------------------------------------
# Open file dialog
root = Tk()
root.withdraw()
root.attributes('-topmost', True)

file_path = filedialog.askopenfilename(
    parent=root,
    filetypes=[("TIFF files", "*.tif *.tiff")]
)

root.destroy()

if not file_path:
    raise ValueError("No file selected")

# Read TIFF + metadata
with TiffFile(file_path) as tif:
    image = tif.asarray()
    
    # Try extracting pixel size
    tags = tif.pages[0].tags

    # Default fallback
    PIXEL_SIZE_UM = 1.0

    if "XResolution" in tags:
        x_res = tags["XResolution"].value
        # resolution is pixels per unit → convert to microns
        PIXEL_SIZE_UM = 1 / x_res[0]

# Convert to OpenCV format
orig = image.astype(np.uint8)

orig = orig[:-CROP_BOTTOM_PIXELS, :]
h, w = orig.shape
cv2.imwrite(f"{output_folder}/01_cropped.png", orig)

# -----------------------------------------------------
# 2. Denoise + edges
# -----------------------------------------------------
orig = cv2.normalize(orig, None, 0, 255, cv2.NORM_MINMAX)
clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8))
orig = clahe.apply(orig)
blur = cv2.GaussianBlur(orig, (5,5), 0)
# --- YOUR PREPROCESS MASK ---
gauss = cv2.GaussianBlur(orig, (9, 9), 0)
# 🔥 ISO HISTOGRAM THRESHOLD
th = iso_histogram_threshold(gauss)

_, threshold_mask = cv2.threshold(gauss, th, 255, cv2.THRESH_BINARY)
# 🔥 REMOVE SMALL NOISE BEFORE FRANGI
num, labels, stats, _ = cv2.connectedComponentsWithStats(threshold_mask, 8)

clean_mask = np.zeros_like(threshold_mask)

for i in range(1, num):
    if stats[i, cv2.CC_STAT_AREA] > 30:   # 🔧 tune (20–80)
        clean_mask[labels == i] = 255

threshold_mask = clean_mask
kernel = np.ones((3,3), np.uint8)
threshold_mask = cv2.morphologyEx(threshold_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
# =====================================================
# 🔥 CREATE CLEAN FIBER MASK (MOVE THIS UP)
# =====================================================

blur_float = blur.astype(np.float64) / 255.0

ridge_f = frangi(blur_float, sigmas=range(1, 4), alpha=0.5, beta=0.5, black_ridges=False)
ridge_s = sato(blur_float, sigmas=range(1, 4), black_ridges=False)

ridge = np.maximum(ridge_f, ridge_s)

# Apply mask
ridge = ridge * (threshold_mask / 255.0)

ridge_norm = cv2.normalize(ridge, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

edges = (ridge_norm > 15).astype(np.uint8) * 255

# Connected components → keep long fibers only
num, lbls, stats, _ = cv2.connectedComponentsWithStats(edges, 8)

fiber_edges = np.zeros_like(edges)

MIN_EDGE_LENGTH = min(h, w) // EDGE_LENGTH_FRACTION

for i in range(1, num):
    width = stats[i, cv2.CC_STAT_WIDTH]
    height = stats[i, cv2.CC_STAT_HEIGHT]

    x = stats[i, cv2.CC_STAT_LEFT]
    y = stats[i, cv2.CC_STAT_TOP]

    touches_border = (x <= 2 or y <= 2 or 
                      x + width >= w - 2 or 
                      y + height >= h - 2)

    area = stats[i, cv2.CC_STAT_AREA]

    if (max(width, height) >= MIN_EDGE_LENGTH or touches_border) and area > 10:
        fiber_edges[lbls == i] = 255

# Final binary mask
fiber_pixels = cv2.bitwise_and(orig, orig, mask=fiber_edges)

kernel = np.ones((3,3), np.uint8)
fiber_pixels = cv2.morphologyEx(fiber_pixels, cv2.MORPH_CLOSE, kernel, iterations=1)

_, binary = cv2.threshold(fiber_pixels, 10, 255, cv2.THRESH_BINARY)

kernel = np.ones((5,5), np.uint8)
binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

# 🔥 REMOVE SMALL PARTICLES (IMPORTANT)
num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)

clean = np.zeros_like(binary)

for i in range(1, num):
    area = stats[i, cv2.CC_STAT_AREA]
    if area > 80:
        clean[labels == i] = 255

binary = clean

cv2.imwrite(f"{output_folder}/04_fiber_mask.png", binary)
# =====================================================
# 🔥 STRONG BLUE OVERLAY WITH GLOW (REPLACE OLD BLOCK)
# =====================================================

# base image
display = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)

# 🔥 thicken the mask (for visibility)
kernel = np.ones((3,3), np.uint8)
thick = cv2.dilate(binary, kernel, iterations=1)

# 🔵 strong blue core (exact fiber)
display[binary > 0] = (252, 168, 0)

# 🔵 lighter glow around fiber (helps clicking)
display[(thick > 0) & (binary == 0)] = (200, 100, 0)

scale = 1.0
offset_x, offset_y = 0, 0

fibers_drawn = []
current_points = []
undo_stack = []
redo_stack = []
preview_path = []


def draw_label(img, text, x, y):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1

    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)

    # background rectangle
    cv2.rectangle(img,
                  (x, y - h - baseline),
                  (x + w, y + baseline),
                  (0, 0, 0),  # black box
                  -1)

    # text
    cv2.putText(img,
                text,
                (x, y),
                font,
                scale,
                (0, 255, 255),  # yellow text
                thickness,
                cv2.LINE_AA)

def get_image_coords(x, y):
    ix = int((x - offset_x) / scale)
    iy = int((y - offset_y) / scale)
    return iy, ix

def trace_between(p1, p2, img):

    visited = set()
    q = deque([p1])
    parent = {p1: None}

    MAX_STEPS = 800
    radius = 60
    step_count = 0

    while q:
        step_count += 1
        if step_count > MAX_STEPS:
            return []

        curr = q.popleft()

        # ✅ early stop
        if abs(curr[0] - p2[0]) < 2 and abs(curr[1] - p2[1]) < 2:
            parent[p2] = curr
            break

        for dy in [-1,0,1]:
            for dx in [-1,0,1]:

                ny, nx = curr[0]+dy, curr[1]+dx

                if 0 <= ny < img.shape[0] and 0 <= nx < img.shape[1]:

                    if (ny, nx) not in visited and img[ny, nx] >0:

                        visited.add((ny,nx))
                        parent[(ny,nx)] = curr
                        q.append((ny,nx))

    if p2 not in parent:
        return []

    path = []
    curr = p2
    while curr is not None:
        path.append(curr)
        curr = parent[curr]

    path.reverse()
    return path

def snap_to_fiber(point, mask, radius=10):
    y, x = point

    h, w = mask.shape

    best = None
    min_dist = float('inf')

    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):

            ny, nx = y + dy, x + dx

            if 0 <= ny < h and 0 <= nx < w:
                if mask[ny, nx] > 0:
                    d = dy*dy + dx*dx
                    if d < min_dist:
                        min_dist = d
                        best = (ny, nx)

    return best if best else point

def mouse_callback(event, x, y, flags, param):
    global current_points, preview_path

    if event == cv2.EVENT_LBUTTONDOWN:
        iy, ix = get_image_coords(x, y)
        snapped = snap_to_fiber((iy, ix), binary)
        current_points.append(snapped)

        # 🔥 generate preview when 2 points exist
        if len(current_points) == 2:
            p1 = current_points[-2]
            p2 = current_points[-1]

            preview_path = astar_trace(p1, p2, binary)

show_mask = True
def draw_all():
    if show_mask:
        canvas = display.copy()
    else:
        canvas = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)

    # draw completed fibers
    for f in fibers_drawn:
        for i in range(1, len(f)):
            cv2.line(canvas,
                    (f[i-1][1], f[i-1][0]),
                    (f[i][1], f[i][0]),
                    (0,255,0), 1)

    # draw current points
    for p in current_points:
        cv2.circle(canvas, (p[1], p[0]), 3, (0,0,255), -1)

    # 🔥 draw preview path
    if len(preview_path) > 1:
        for i in range(1, len(preview_path)):
            cv2.line(canvas,
                    (preview_path[i-1][1], preview_path[i-1][0]),
                    (preview_path[i][1], preview_path[i][0]),
                    (255, 0, 0), 1)  # BLUE preview

    return canvas

cv2.namedWindow("Draw Fibers")
cv2.setMouseCallback("Draw Fibers", mouse_callback)

print("\nControls:")
print("LEFT CLICK → add point")
print("ENTER → finalize fiber")
print("Z → undo")
print("Y → redo")
print("P → undo last fiber")
print("C → clear")
print("M → mask")
print("ESC → finish")

while True:
    canvas = draw_all()
    cv2.imshow("Draw Fibers", canvas)

    key = cv2.waitKey(1) & 0xFF

    if key in [10, 13]:
        if len(current_points) >= 2:
            print("⏳ Processing fiber...")

            pts_copy = current_points.copy()

            process_fiber(pts_copy, binary)

            print(f"✅ Fiber added! Total = {len(fibers_drawn)}")

            undo_stack.append(copy.deepcopy(fibers_drawn))
            current_points = []
            preview_path = []

    elif key == ord('z') and undo_stack:
        redo_stack.append(copy.deepcopy(fibers_drawn))
        fibers_drawn = undo_stack.pop()

    elif key == ord('y') and redo_stack:
        undo_stack.append(copy.deepcopy(fibers_drawn))
        fibers_drawn = redo_stack.pop()

    elif key == ord('c'):
        print("Clearing all fibers...")
        fibers_drawn = []
        current_points = []
        preview_path = []

    elif key == ord('p'):
        if len(fibers_drawn) > 0:
            removed = fibers_drawn.pop()
            print(f"↩Removed last fiber (length: {len(removed)} points)")
        else:
            print("No fibers to undo")

    elif key == ord('m'):
        show_mask = not show_mask
        print(f"Mask overlay: {'ON' if show_mask else 'OFF'}")

    elif key == 27:  # ESC
        print("\n🛑 ESC pressed - exiting drawing mode...")
        break
    # time.sleep(0.5)

cv2.destroyWindow("Draw Fibers")
print("\n✅ Drawing finished!")
print(f"🧵 Total fibers drawn: {len(fibers_drawn)}")
print("⏳ Processing fibers...\n")
blur_float = blur.astype(np.float64) / 255.0
# --- Combined ridge detection (Frangi + Sato) ---
# ridge_f = frangi(blur_float, sigmas=range(1, 4), alpha=0.5, beta=0.5, black_ridges=False)
# ridge_s = sato(blur_float, sigmas=range(1, 4), black_ridges=False)

# ridge = np.maximum(ridge_f, ridge_s)

# Apply your mask here
ridge = ridge * (threshold_mask / 255.0)

ridge_norm = cv2.normalize(ridge, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
edges = (ridge_norm > 15).astype(np.uint8) * 255
# edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE,
#                           cv2.getStructuringElement(cv2.MORPH_RECT, (5,5)),
#                           iterations=2)
cv2.imwrite(f"{output_folder}/02_edges.png", edges)

# -----------------------------------------------------
# 3. Keep long edges
# -----------------------------------------------------
num, lbls, stats, _ = cv2.connectedComponentsWithStats(edges, 8)
fiber_edges = np.zeros_like(edges)
MIN_EDGE_LENGTH = min(h, w) // EDGE_LENGTH_FRACTION
particle_edges = np.zeros_like(edges)
for i in range(1, num):
    width = stats[i, cv2.CC_STAT_WIDTH]
    height = stats[i, cv2.CC_STAT_HEIGHT]

    x = stats[i, cv2.CC_STAT_LEFT]
    y = stats[i, cv2.CC_STAT_TOP]
    touches_border = (x <= 2 or y <= 2 or 
                      x + width >= w - 2 or 
                      y + height >= h - 2)

    area = stats[i, cv2.CC_STAT_AREA]

    if (max(width, height) >= MIN_EDGE_LENGTH or touches_border) and area > 10:
        fiber_edges[lbls == i] = 255
    else:
        particle_edges[lbls == i] = 255

cv2.imwrite(f"{output_folder}/03_fiber_edges.png", fiber_edges)
cv2.imwrite(f"{output_folder}/particles_mask.png", particle_edges)
annotated_particles = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)
annotated_circles = annotated_particles.copy()
circle_results = []
num_p, lbls_p, stats_p, _ = cv2.connectedComponentsWithStats(particle_edges, 8)
def compute_feret_diameter(contour, pixel_size, angle_step=10):
    pts = contour[:, 0, :]  # Nx2

    max_feret = 0
    min_feret = float('inf')

    for angle in range(0, 180, angle_step):
        theta = np.deg2rad(angle)

        # Rotation matrix
        R = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])

        rotated = pts @ R.T

        x_coords = rotated[:, 0]

        feret = x_coords.max() - x_coords.min()

        max_feret = max(max_feret, feret)
        min_feret = min(min_feret, feret)

    return max_feret * pixel_size, min_feret * pixel_size

def compute_inscribed_circle(component, pixel_size):
    dist = cv2.distanceTransform(component, cv2.DIST_L2, 5)

    minVal, maxVal, minLoc, maxLoc = cv2.minMaxLoc(dist)

    radius_px = maxVal
    center = maxLoc

    diameter_um = 2 * radius_px * pixel_size

    return center, radius_px, diameter_um

particle_id = 1
particle_results = []

for i in range(1, num_p):

    area = stats_p[i, cv2.CC_STAT_AREA]
    if area < 80:
        continue

    x = stats_p[i, cv2.CC_STAT_LEFT]
    y = stats_p[i, cv2.CC_STAT_TOP]
    w_box = stats_p[i, cv2.CC_STAT_WIDTH]
    h_box = stats_p[i, cv2.CC_STAT_HEIGHT]

    aspect = max(w_box, h_box) / (min(w_box, h_box) + 1e-6)

    # ❌ Remove fiber-like or line noise
    if aspect > 8:
        continue

    # Extract particle mask
    component = (lbls_p == i).astype(np.uint8) * 255

    # Find contour
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        continue

    cnt = contours[0]

    # 🔥 CIRCULARITY FILTER (ADD HERE)
    area_cnt = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)

    circularity = 4 * np.pi * area_cnt / (perimeter**2 + 1e-6)
    # 🔵 INSCRIBED CIRCLE
    # keep only blob-like particles
    if circularity <0:
        continue
    # 🔵 SPHERICITY (reuse circularity)
    sphericity = circularity
    center, radius_px, diameter_um = compute_inscribed_circle(component, PIXEL_SIZE_UM)

    cx_c, cy_c = int(center[0]), int(center[1])

    # draw circle
    cv2.circle(annotated_circles, (cx_c, cy_c), int(radius_px), (255, 0, 0), 2)
    # 🟢 OUTER ENCLOSING CIRCLE (ADD HERE)
    (x_o, y_o), radius_outer = cv2.minEnclosingCircle(cnt)

    cx_o, cy_o = int(x_o), int(y_o)
    radius_outer = int(radius_outer)

    diameter_outer_um = 2 * radius_outer * PIXEL_SIZE_UM

    # draw outer circle (green)
    cv2.circle(annotated_circles, (cx_o, cy_o), radius_outer, (0, 255, 0), 2)



    # ----------------------------
    # Polygon approximation
    # ----------------------------
    epsilon = 0.02 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, epsilon, True)

    # ----------------------------
    # Length & Width
    # ----------------------------
    x = stats_p[i, cv2.CC_STAT_LEFT]
    y = stats_p[i, cv2.CC_STAT_TOP]
    w_box = stats_p[i, cv2.CC_STAT_WIDTH]
    h_box = stats_p[i, cv2.CC_STAT_HEIGHT]

    # ----------------------------
    # Min / Max width (better estimation)
    # ----------------------------
    dist_map = cv2.distanceTransform(component, cv2.DIST_L2, 5)

    ys, xs = np.where(component > 0)

    # width at each pixel = 2 * distance
    widths = 2 * dist_map[ys, xs] * PIXEL_SIZE_UM

    min_w = float(widths.min())
    max_w = float(widths.max())

    # Length (major dimension)
    length_um = max(w_box, h_box) * PIXEL_SIZE_UM

    # Aspect ratio
    aspect_ratio_min = length_um/ (max_w + 1e-6)
    aspect_ratio_max= length_um/ (min_w + 1e-6)
    # ----------------------------
    # Draw polygon
    # ----------------------------
    cv2.drawContours(annotated_particles, [approx], -1, (0, 0, 255), 2)

    # Label
    cx = int(np.mean(approx[:,0,0]))
    cy = int(np.mean(approx[:,0,1]))

    cv2.putText(annotated_particles, f"P{particle_id}",
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0,0,255), 2)

    # ----------------------------
    # Store results
    # ----------------------------
    # 🔥 Compute Feret
    feret_max, feret_min = compute_feret_diameter(cnt, PIXEL_SIZE_UM)

    particle_results.append((
        particle_id,
        length_um,
        min_w,
        max_w,
        aspect_ratio_min,
        aspect_ratio_max,
        len(approx),
        feret_max,
        feret_min,
        diameter_um,          # inner
        diameter_outer_um,    # 🔥 NEW outer
        sphericity
    ))

    circle_results.append((
        particle_id,
        diameter_um,
        sphericity
    ))

    particle_id += 1

# Save image
cv2.imwrite(f"{output_folder}/particles_polygon.png", annotated_particles)
cv2.imwrite(f"{output_folder}/particles_circles.png", annotated_circles)

# SORT by number of sides
particle_results = sorted(particle_results, key=lambda x: x[6])

print("\nParticle measurements:")
for pid, L, wmin, wmax, ar_max, ar_min, sides,  fmax, fmin, dia_in, dia_out, sph in particle_results:
    print(f"Particle {pid:02d} | L={L:.2f} µm | Wmin={wmin:.2f} µm | Wmax={wmax:.2f} µm | "
        f"AR_min={ar_min:.2f} | AR_max={ar_max:.2f} | "
        f"FeretMax={fmax:.2f} µm | FeretMin={fmin:.2f} µm | "
        f"InnerDia={dia_in:.2f} µm | OuterDia={dia_out:.2f} µm | "
        f"Sphericity={sph:.2f} | Sides={sides}")

kernel = np.ones((5,5), np.uint8)
binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
cv2.imwrite(f"{output_folder}/04_fiber_mask.png", binary)

# =====================================================
# 🔥 USE USER DRAWN FIBERS INSTEAD
# =====================================================
annotated = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)
results = []
fiber_id = 1
# width using distance transform
if binary is None:
    raise ValueError("Binary mask not found!")
dist_map = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

for path in fibers_drawn:

    if len(path) < 2:
        continue

    # ----------------------------
    # LENGTH
    # ----------------------------
    length_px = 0
    for i in range(1, len(path)):
        y1, x1 = path[i-1]
        y2, x2 = path[i]
        length_px += math.hypot(y2 - y1, x2 - x1)

    length_um = length_px * PIXEL_SIZE_UM

    # ----------------------------
    # WIDTH
    # ----------------------------
    ys = [p[0] for p in path]
    xs = [p[1] for p in path]

    widths = 2 * dist_map[ys, xs] * PIXEL_SIZE_UM
    min_w, max_w = float(widths.min()), float(widths.max())

    # ----------------------------
    # DRAW FIBER PATH
    # ----------------------------
    for (y, x) in path:
        cv2.circle(annotated, (x, y), 1, (0, 255, 0), -1)

    # ----------------------------
    # 🔥 LABEL (CENTER OF PATH)
    # ----------------------------
    mid_idx = len(path) // 2
    cy, cx = path[mid_idx]

    label = f"F{fiber_id}: {length_um:.1f}um"

    # shift slightly to avoid overlap
    draw_label(annotated, label, cx + 5, cy - 5)

    # ----------------------------
    # STORE RESULTS
    # ----------------------------
    results.append((fiber_id, length_um, min_w, max_w, 1.0, ""))

    fiber_id += 1


# -----------------------------------------------------
# 7. Save + report
# -----------------------------------------------------
cv2.imwrite(f"{output_folder}/05_fiber_graph_paths.png", annotated)
def add_header(canvas, doc):
    HEADER_PATH = "header.png"

    if os.path.exists(HEADER_PATH):
        img = ImageReader(HEADER_PATH)
        img_w, img_h = img.getSize()
        aspect = img_h / img_w

        page_width, page_height = A4
        draw_width = page_width
        draw_height = draw_width * aspect

        canvas.drawImage(
            img,
            0,   # 🔥 fixes right shift
            page_height - draw_height,
            width=draw_width,
            height=draw_height,
            preserveAspectRatio=True,
            mask='auto'
        )

def first_page(canvas, doc):
    HEADER_PATH = "header.png"

    if os.path.exists(HEADER_PATH):
        img = ImageReader(HEADER_PATH)
        img_w, img_h = img.getSize()
        aspect = img_h / img_w

        page_width, page_height = A4
        draw_width = page_width
        draw_height = draw_width * aspect

        canvas.drawImage(
            img,
            0,
            page_height - draw_height,
            width=draw_width,
            height=draw_height,
            preserveAspectRatio=True,
            mask='auto'
        )


def later_pages(canvas, doc):
    page_width, page_height = A4

    # Draw horizontal line
    y = page_height - 20
    canvas.setLineWidth(1)
    canvas.line(20, y, page_width - 20, y)

    # 🔥 SHIFT CONTENT DOWN ONLY FOR THIS PAGE
    canvas.translate(0, -40)   # increase value for more gap

def generate_pdf_report(output_folder, particle_results, fiber_results):
    pdf_path = os.path.join(output_folder, "fiber_report.pdf")

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=20
    )
    elements = []
    styles = getSampleStyleSheet()
        # =====================================================
    # IMAGES
    # =====================================================
    def add_image(title, filename):
        path = os.path.join(output_folder, filename)
        if os.path.exists(path):
            elements.append(Paragraph(f"<b>{title}</b>", styles['Heading3']))
            elements.append(Spacer(1, 5))
            img = Image(path, width=160*mm, height=100*mm)
            elements.append(img)
            elements.append(Spacer(1, 15))
    elements.append(Spacer(1, 80))  # adjust if needed
    # ---------------- HEADER IMAGE ----------------
    HEADER_PATH = "header.png"


    # ---------------- TITLE ----------------

    # ---------------- DATE ----------------
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    elements.append(Paragraph(f"Generated on: {now}", styles['Normal']))
    elements.append(Spacer(1, 20))

    # =====================================================
    # 1. PARTICLE POLYGON IMAGE FIRST
    # =====================================================
    add_image("Particle Polygon", "particles_polygon.png")
    add_image("Particle Inscribed Circles", "particles_circles.png")
    # =====================================================
    # 2. PARTICLE TABLE
    # =====================================================
    elements.append(Paragraph("<b>Particle Measurements</b>", styles['Heading2']))
    elements.append(Spacer(1, 10))

    particle_data = [
        ["ID", "Length", "MinW", "MaxW", "AR_min", "AR_max", "FeretMax", "FeretMin", "InnerDia", "OuterDia", "Sphericity", "Sides"]
    ]

    for pid, L, wmin, wmax, ar_min, ar_max, sides, fmax, fmin, dia_in, dia_out, sph in particle_results:
        particle_data.append([
            pid,
            f"{L:.2f}",
            f"{wmin:.2f}",
            f"{wmax:.2f}",
            f"{ar_min:.2f}",
            f"{ar_max:.2f}",
            f"{fmax:.2f}",
            f"{fmin:.2f}",
            f"{dia_in:.2f}",
            f"{dia_out:.2f}",
            f"{sph:.2f}",
            sides
        ])

    table = Table(particle_data)
    table.setStyle(TableStyle([
        ('GRID', (0,0), (-1,-1), 1, colors.black),
        ('BACKGROUND', (0,0), (-1,0), colors.grey),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
    ]))

    elements.append(table)
    elements.append(Spacer(1, 20))

    # =====================================================
    # 3 FIBER GRAPH IMAGE
    # =====================================================
    add_image("Fiber Graph Paths", "05_fiber_graph_paths.png")

    # =====================================================
    # 4. FIBER TABLE
    # =====================================================
    elements.append(Paragraph("<b>Fiber Measurements</b>", styles['Heading2']))
    elements.append(Spacer(1, 10))

    fiber_data = [
        ["ID", "Length (µm)", "Min Width", "Max Width", "Straightness"]
    ]

    for fid, L, wmin, wmax, straight, flag in fiber_results:
        fiber_data.append([
            fid,
            f"{L:.2f}",
            f"{wmin:.2f}",
            f"{wmax:.2f}",
            f"{straight:.2f}"
        ])

    table2 = Table(fiber_data)
    table2.setStyle(TableStyle([
        ('GRID', (0,0), (-1,-1), 1, colors.black),
        ('BACKGROUND', (0,0), (-1,0), colors.grey),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
    ]))

    elements.append(table2)
    elements.append(Spacer(1, 20))




    # BUILD PDF
    doc.build(elements, onFirstPage=first_page, onLaterPages=later_pages)
    print(f"\n📄 PDF saved at: {pdf_path}")


print("\nFiber measurements (micrometers):")
for fid, L, wmin, wmax, straight, flag in results:
    print(f"Fiber {fid:02d} | L={L:.2f} µm | Wmin={wmin:.2f} µm | Wmax={wmax:.2f} µm | Straightness={straight:.2f}{flag}")
print(f"\nTotal fibers detected: {len(results)}")
# Generate PDF report
generate_pdf_report(output_folder, particle_results, results)
