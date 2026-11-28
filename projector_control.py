"""Actual DLPC754x EBF control, using the project's working TI sample."""
import cv2 as cv
import numpy as np
import moving_black_stripe as hardware


class ProjectorController:
    def __init__(self):
        self.connected = False
        self.blend_map = None
        self.lookup_table = None
        self.width = self.height = None

    def connect(self):
        if not hardware.usb.Connect_USB():
            raise RuntimeError('DLP USB connection failed; no software-only fallback is used')
        self.connected = True
        summary, size = hardware.cmds.ReadDisplayImageSize()
        if not summary.Successful:
            raise RuntimeError('Cannot verify active projector resolution')
        self.width = int(size.DisplayAreaPixelsPerLine)
        self.height = int(size.DisplayAreaLinesPerFrame)
        self.blend_map = hardware.map_gen.BlendMap_c('ObjectOcclusion')
        self.blend_map.Initialize(self.width, self.height)
        self.lookup_table = hardware.luts.BlendMapLUT_c('ObjectOcclusionLUT')
        self.columns, self.rows, _, _ = hardware.map_gen.GetBlendMapConstants()
        if not hardware.luts.WriteBlendMapLUTs_Control_Points(self.blend_map, self.lookup_table, ApplyMap=False):
            raise RuntimeError('Failed to write EBF control points')
        self.checkerboard_gains = self.create_checkerboard_gains()
        self.restore_checkerboard()

    def apply_gains(self, gains):
        for channel in (self.blend_map.GainRED, self.blend_map.GainGRN, self.blend_map.GainBLU):
            channel[:self.rows, :self.columns] = gains
        if not hardware.luts.WriteBlendMapLUTs_Gain(self.blend_map, self.lookup_table, 0, self.rows-1, 0, self.columns-1, ApplyMap=True):
            raise RuntimeError('Failed to write/apply EBF gains')

    def restore_full_gain(self):
        self.apply_gains(np.ones((self.rows, self.columns), dtype=float))

    def create_checkerboard_gains(self):
        """Assign alternating 0/1 RGB gains to the actual EBF nodes."""
        horizontal_positions = np.asarray(self.blend_map.HorzCtrPoints[:self.columns], dtype=float)
        vertical_positions = np.asarray(self.blend_map.VertCtrPoints[:self.rows], dtype=float)
        checkerboard_columns = np.clip((horizontal_positions * 8 / self.width).astype(int), 0, 7)
        checkerboard_rows = np.clip((vertical_positions * 8 / self.height).astype(int), 0, 7)
        return ((checkerboard_rows[:, None] + checkerboard_columns[None, :]) % 2).astype(float)

    def restore_checkerboard(self):
        """Send the unmasked checkerboard to the projector over USB."""
        self.apply_gains(self.checkerboard_gains.copy())

    def blank_output(self):
        """Request zero EBF gain everywhere; not an optical safety shutdown."""
        self.apply_gains(np.zeros((self.rows, self.columns), dtype=float))

    def dim_mask(self, projector_mask, gain=0.0):
        """Zero nodes surrounding every grid cell touched by the mask.

        This intentionally overcovers boundaries. It is not an exact pixel mask.
        All objects are combined before the single hardware update.
        """
        if projector_mask.shape != (self.height, self.width):
            raise ValueError('Projector mask resolution mismatch')
        if not 0 <= gain <= 1:
            raise ValueError('Gain must be between zero and one')
        horizontal = np.asarray(self.blend_map.HorzCtrPoints[:self.columns], int)
        vertical = np.asarray(self.blend_map.VertCtrPoints[:self.rows], int)
        if np.any(np.diff(horizontal) <= 0) or np.any(np.diff(vertical) <= 0):
            raise RuntimeError('Unexpected EBF control-point ordering')
        gains = self.checkerboard_gains.copy()
        for row in range(self.rows-1):
            top, bottom = vertical[row:row+2]
            for column in range(self.columns-1):
                left, right = horizontal[column:column+2]
                if np.any(projector_mask[top:bottom+1, left:right+1]):
                    gains[row:row+2, column:column+2] = np.minimum(
                        gains[row:row+2, column:column+2], gain
                    )
        self.apply_gains(gains)
        return int(np.count_nonzero(gains != self.checkerboard_gains))

    def disconnect(self):
        if self.connected:
            hardware.usb.Disconnect_USB()
            self.connected = False
