"""Integrated grayscale checkerboard, ROI, object detection and EBF prototype.

Mahi Koduri Senior Project for Object Detection and Tracking

Southern Methodist University ECE Department
Sponsored by Texas Instruments
Project Mentor: Vincent Tarzi

Team Members: James Ali, Karyn Dillon, Mahi Koduri, Amani Ikenye

Date : November 27, 2026

Run from the existing dlpc754x_EBF_Samples directory on Windows.
Select the internal checkerboard in the TI GUI before starting. EBF only dims objects.
Press X in an OpenCV window or in the terminal to stop.
"""
import json
import time
from pathlib import Path
import cv2 as cv
import numpy as np
try:
    import msvcrt
except ImportError:
    msvcrt = None
from geometry import create_mapping, screen_to_projector
import projector_control
from projector_control import ProjectorController
from segment_objects import segment_objects

# Use Line_Profiler to get runtime stas. 
# add @prifile before the funtion that needs to be profiled, or comment it out
# run time stats of the prifled funtion(s) are stored in profile_output.txt
# tells you witch lines of code in that function are taking howmuch time.
# find alternative ways to implement those lines more efficiently
from line_profiler import profile #

# ---------------- User-adjustable configuration ----------------
CAMERA_INDEX = 1
CAMERA_WIDTH, CAMERA_HEIGHT = 1920, 1080
EXPECTED_PROJECTOR_SIZE = (3840, 2160)
DIFFERENCE_THRESHOLD = 35
MINIMUM_OBJECT_AREA = 100
DIM_GAIN = 0.0
DIM_HOLD_SECONDS = 0.25  # this delay can be zero
CAMERA_SETTLE_SECONDS = 0.15 # 100 milliseconds or 0.1 seconds is enough
PREVIEW_WIDTH = 1100
OUTPUT_FOLDER = Path(__file__).resolve().parent / 'pictures' / 'integrated_run'
CAMERA_WINDOW = 'Camera calibration and detection'
WRITE_LOOP_PICTURES_TO_DISK = False

class OptimizedProjectorController(ProjectorController):
    """Cache successful EBF writes and transmit only changed full-width rows."""

    def __init__(self):
        super().__init__()
        self.last_applied_gains = None

    def create_checkerboard_gains(self):
        """Override the legacy controller's pattern generator.

        The internal DLP test pattern supplies the black and white pixels.
        EBF must leave that source unchanged until an object is detected.
        The parent class calls this method during connect() and stores its
        result in checkerboard_gains; dim_mask() also uses that baseline.
        """
        return np.ones((self.rows, self.columns), dtype=float)

    def restore_unmasked_source(self):
        """Remove the object mask without changing the DLP image source."""
        self.apply_gains(self.checkerboard_gains)

    def connect(self):
        # A new connection has unknown hardware gain state.
        self.last_applied_gains = None
        return super().connect()

    @profile
    def apply_gains(self, gains):
        """Apply a gain map, batching the continuous range of changed rows."""
        requested_gains = np.asarray(gains, dtype=float)
        if requested_gains.shape != (self.rows, self.columns):
            raise ValueError("Unexpected EBF gain map dimensions")
        if not np.all(np.isfinite(requested_gains)):
            raise ValueError("EBF gains must be finite")

        if self.last_applied_gains is None:
            first_changed_row = 0
            last_changed_row = self.rows - 1
        else:
            changed_rows = np.flatnonzero(
                np.any(requested_gains != self.last_applied_gains, axis=1)
            )
            if changed_rows.size == 0:
                return
            first_changed_row = int(changed_rows[0])
            last_changed_row = int(changed_rows[-1])

        try:
            for channel in (
                self.blend_map.GainRED,
                self.blend_map.GainGRN,
                self.blend_map.GainBLU,
            ):
                channel[:self.rows, :self.columns] = requested_gains

            successful = projector_control.hardware.luts.WriteBlendMapLUTs_Gain(
                self.blend_map,
                self.lookup_table,
                first_changed_row,
                last_changed_row,
                0,
                self.columns - 1,
                ApplyMap=True,
            )
            if not successful:
                raise RuntimeError("Failed to write/apply EBF gains")
        except BaseException:
            # A partial USB transfer leaves the actual hardware state unknown.
            self.last_applied_gains = None
            raise

        self.last_applied_gains = requested_gains.copy()

    def blank_output(self):
        # Never skip an exit blanking request based on cached state.
        self.last_applied_gains = None
        return super().blank_output()


class ExitRequested(Exception):
    pass


def poll_exit(delay_ms=1):
    """Poll both OpenCV and the Windows terminal without blocking."""
    key = cv.waitKey(delay_ms) & 0xff
    if key in (ord('x'), ord('X'), 27):
        raise ExitRequested
    if msvcrt and msvcrt.kbhit():
        terminal_key = msvcrt.getwch().lower()
        if terminal_key == 'x':
            raise ExitRequested
        if terminal_key in ('\r', '\n'):
            return 13
    return key


def open_camera():
    camera = cv.VideoCapture(CAMERA_INDEX, cv.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError('External camera could not be opened')
    camera.set(cv.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    return camera


def read_grayscale(camera):
    success, frame = camera.read()
    if not success or frame is None:
        raise RuntimeError('Camera frame capture failed')
    return frame if frame.ndim == 2 else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)


def preview(image):
    scale = min(1.0, PREVIEW_WIDTH/image.shape[1])
    return cv.resize(image, (round(image.shape[1]*scale), round(image.shape[0]*scale))), scale


def show_camera(image):
    display, _ = preview(image)
    cv.imshow(CAMERA_WINDOW, display)


def settle_camera(camera, seconds):
    """Continuously drain camera frames during exposure/display settling."""
    deadline = time.monotonic()+seconds
    while time.monotonic() < deadline:
        read_grayscale(camera)
        poll_exit(10)


def wait_for_enter(camera, message):
    print(message)
    while True:
        show_camera(read_grayscale(camera))
        if poll_exit(20) in (10, 13):
            return


def select_screen_corners(reference):
    """Manual, explicit corner correspondence avoids the previous bad contour."""
    display, scale = preview(reference)
    selected = []
    names = ['TL', 'TR', 'BR', 'BL']
    def mouse(event, x, y, flags, parameter):
        if event == cv.EVENT_LBUTTONDOWN and len(selected) < 4:
            selected.append((min(reference.shape[1]-1, x/scale), min(reference.shape[0]-1, y/scale)))
    cv.namedWindow(CAMERA_WINDOW, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(CAMERA_WINDOW, mouse)
    print('Click projector TL, TR, BR, BL in the camera image. R resets; Enter confirms.')
    try:
        while True:
            annotated = display.copy()
            for index, (x,y) in enumerate(selected):
                position = (round(x*scale), round(y*scale))
                cv.circle(annotated, position, 5, 255, -1)
                cv.putText(annotated, names[index], position, cv.FONT_HERSHEY_SIMPLEX, .6, 255, 2)
            if len(selected) >= 2:
                points = np.rint(np.asarray(selected)*scale).astype(np.int32)
                cv.polylines(annotated, [points], len(selected)==4, 255, 2)

            # Bc is the axis-aligned camera bounding box enclosing the four
            # keystone corners. Draw on the preview only; never modify the
            # reference image used for subtraction or the polygonal ROI.
            if len(selected) == 4:
                camera_corners = np.asarray(selected, dtype=np.float32)
                start_x = int(np.floor(camera_corners[:, 0].min()))
                start_y = int(np.floor(camera_corners[:, 1].min()))
                end_x = int(np.ceil(camera_corners[:, 0].max()))
                end_y = int(np.ceil(camera_corners[:, 1].max()))
                preview_start = (round(start_x * scale), round(start_y * scale))
                preview_end = (round(end_x * scale), round(end_y * scale))
                cv.rectangle(annotated, preview_start, preview_end, 160, 2)
                cv.putText(
                    annotated,
                    f"Bc: ({start_x}, {start_y}) to ({end_x}, {end_y})",
                    (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2
                )
            cv.imshow(CAMERA_WINDOW, annotated)
            key = poll_exit(20)
            if key in (ord('r'), ord('R')):
                selected.clear()
            if key in (10,13) and len(selected)==4:
                return np.float32(selected)
    finally:
        cv.setMouseCallback(CAMERA_WINDOW, lambda *args: None)


def save_gray(name, image):
    if not cv.imwrite(str(OUTPUT_FOLDER/name), image):
        raise OSError(f'Could not save {name}')


def capture_reference(camera):
    wait_for_enter(camera, 'Remove all objects. Verify the INTERNAL checkerboard is sharp and EBF affects it. Press Enter to capture the reference, or X to exit.')
    settle_camera(camera, CAMERA_SETTLE_SECONDS)
    return read_grayscale(camera)


def calibrate(camera, projector):
    reference = capture_reference(camera)
    corners = select_screen_corners(reference)
    forward, inverse, roi = create_mapping(corners, projector.width, projector.height, reference.shape)
    reference = cv.bitwise_and(reference, reference, mask=roi)
    save_gray('reference_picture.png', reference)
    save_gray('roi_mask.png', roi)
    calibration = {'camera_corners_TL_TR_BR_BL': corners.tolist(), 'projector_size': [projector.width, projector.height], 'camera_size': [reference.shape[1],reference.shape[0]], 'projector_to_screen': forward.tolist(), 'screen_to_projector': inverse.tolist()}
    (OUTPUT_FOLDER/'calibration.json').write_text(json.dumps(calibration, indent=2), encoding='utf-8')
    return reference, roi, inverse


def detect_objects(reference, live, roi, inverse):
    if reference.shape != live.shape:
        raise RuntimeError('Camera resolution changed after calibration')
    live = cv.bitwise_and(live, live, mask=roi)
    difference = cv.absdiff(reference, live)
    results, segmented, _ = segment_objects(difference, roi_mask=roi, threshold=DIFFERENCE_THRESHOLD, min_area=MINIMUM_OBJECT_AREA, make_annotated=False)
    annotated = live.copy()
    for item in results['objects']:
        left, top = item['start']
        right, bottom = item['end']
        camera_box = [[left,top],[right,top],[right,bottom],[left,bottom]]
        item['camera_box_corners'] = camera_box
        item['projector_box_corners'] = screen_to_projector(camera_box, inverse).tolist()
        item['projector_outlines'] = [screen_to_projector(outline, inverse).tolist() for outline in item['outlines'] if outline]
        cv.rectangle(annotated, (left,top), (right,bottom), 255, 2)
        cv.putText(annotated, str(item['object']), (left,max(15,top-5)), cv.FONT_HERSHEY_SIMPLEX,.6,255,2)
    return live, difference, results, segmented, annotated


def apply_detected_regions(projector, segmented, inverse):
    """Warp the actual segmented shapes, not just their bounding boxes."""
    projector_mask = cv.warpPerspective(segmented, inverse, (projector.width, projector.height), flags=cv.INTER_NEAREST, borderMode=cv.BORDER_CONSTANT, borderValue=0)
    projector.dim_mask(projector_mask, DIM_GAIN)
    return projector_mask


def save_cycle(live, difference, results, segmented, annotated, projector_mask):
    for name, image in [('live_picture.png',live),('absolute_difference.png',difference),('segmented_objects.png',segmented),('object_boxes.png',annotated),('requested_projector_mask.png',projector_mask)]:
        save_gray(name,image)
    (OUTPUT_FOLDER/'objects.json').write_text(json.dumps(results,indent=2),encoding='utf-8')

# Adjustable motion thresholds (initial, uncalibrated values).
BLOCKED_PIXEL_THRESHOLD = 25
BLOCKED_MIN_CHANGED_PERCENT = 0.5  # Percentage of ROI pixels (0.1 means 0.1%)
BLOCKED_CONFIRM_FRAMES = 1
BLOCKED_SETTLE_SECONDS = 0.15


@profile
def run_detection_loop(camera, projector, reference, roi, inverse):
    roi_pixels = cv.countNonZero(roi)
    if roi_pixels == 0:
        raise RuntimeError('The projection ROI is empty')
    wait_for_enter(camera, 'Place the external object in the projection. Press Enter to begin; X exits.')
    while True:
        projector.restore_unmasked_source()
        settle_camera(camera, CAMERA_SETTLE_SECONDS)
        live = read_grayscale(camera)
        live, difference, results, segmented, annotated = detect_objects(reference, live, roi, inverse)
        projector_mask = apply_detected_regions(projector, segmented, inverse)
        show_camera(annotated)

        # Wait for the projected mask and camera exposure to settle.
        settle_camera(camera, BLOCKED_SETTLE_SECONDS)
        blocked_live_picture = read_grayscale(camera)
        blocked_reference = cv.GaussianBlur(blocked_live_picture, (5, 5), 0)

        if WRITE_LOOP_PICTURES_TO_DISK:
            print(f"Detected {results['number_of_objects']} changed regions")
            save_cycle(live, difference, results, segmented, annotated, projector_mask)
            save_gray('blocked_live_picture.png', blocked_live_picture)

        consecutive_changes = 0
        # Keep the EBF mask unchanged until significant motion is confirmed.
        while True:
            current_picture = read_grayscale(camera)
            if current_picture.shape != blocked_live_picture.shape:
                raise RuntimeError('Camera resolution changed during monitoring')
            current_blurred = cv.GaussianBlur(current_picture, (5, 5), 0)
            blocked_difference = cv.absdiff(blocked_reference, current_blurred)
            _, changed = cv.threshold(blocked_difference, BLOCKED_PIXEL_THRESHOLD, 255, cv.THRESH_BINARY)
            changed = cv.bitwise_and(changed, roi)
            changed_pixels = cv.countNonZero(changed)
            changed_percent = 100.0 * changed_pixels / roi_pixels
            consecutive_changes = consecutive_changes + 1 if changed_percent >= BLOCKED_MIN_CHANGED_PERCENT else 0

            display = current_picture.copy()
            cv.putText(display, f'Blocked view: {changed_percent:.3f}% of ROI changed',
                       (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
            show_camera(display)
            poll_exit(1)
            if consecutive_changes >= BLOCKED_CONFIRM_FRAMES:
                print(f'Significant change: {changed_percent:.3f}% of ROI; updating mask')
                break  # Restart at projector.restore_unmasked_source().


def main():
    print("Before running: select Checkerboard / White / Black in the TI GUI, click Set, then close the GUI.")
    print("Verify EBF can dim this internal pattern using an inanimate target before relying on detection.")
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    projector = OptimizedProjectorController()
    camera = None
    try:
        projector.connect()
        if (projector.width,projector.height) != EXPECTED_PROJECTOR_SIZE:
            raise RuntimeError(f'Unexpected projector size: {projector.width}x{projector.height}')
        camera = open_camera()
        reference, roi, inverse = calibrate(camera,projector)
        run_detection_loop(camera,projector,reference,roi,inverse)
    except (ExitRequested, KeyboardInterrupt):
        print('Exit requested')
    finally:
        # Leave a zero-gain request on exit instead of restoring full light.
        try:
            if projector.blend_map is not None and projector.lookup_table is not None:
                projector.blank_output()
        finally:
            if camera is not None:
                camera.release()
            projector.disconnect()
            cv.destroyAllWindows()


if __name__ == '__main__':
    main()
