import hashlib
import os
import random
import re
import threading

import torch
import numpy as np
import cv2


VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
VIDEO_SIZES = ("Large", "Medium", "Small")
VHS_INPUT_NAMES = (
    "force_rate",
    "custom_width",
    "custom_height",
    "frame_load_cap",
    "skip_first_frames",
    "select_every_nth",
)
VHS_INPUT_FALLBACKS = {
    "force_rate": ("FLOAT", {"default": 0, "min": 0, "max": 60, "step": 1, "disable": 0}),
    "custom_width": ("INT", {"default": 0, "min": 0, "max": 8192, "disable": 0}),
    "custom_height": ("INT", {"default": 0, "min": 0, "max": 8192, "disable": 0}),
    "frame_load_cap": ("INT", {"default": 0, "min": 0, "max": 2**53 - 1, "step": 1, "disable": 0}),
    "skip_first_frames": ("INT", {"default": 0, "min": 0, "max": 2**53 - 1, "step": 1}),
    "select_every_nth": ("INT", {"default": 1, "min": 1, "max": 2**53 - 1, "step": 1}),
}


def _natural_sort_key(filename):
    parts = tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", filename)
    )
    return parts, filename.casefold(), filename


def _video_files(folder, upper, size):
    if size not in VIDEO_SIZES:
        raise ValueError(f"Invalid video size: {size}")
    if not os.path.isdir(folder):
        raise ValueError(f"Folder does not exist or is not a directory: {folder}")

    files = []
    with os.scandir(folder) as groups:
        for group in groups:
            if not group.is_dir() or ("upper" in group.name.casefold()) != upper:
                continue

            size_folder = os.path.join(group.path, size)
            if not os.path.isdir(size_folder):
                continue
            with os.scandir(size_folder) as entries:
                for entry in entries:
                    name = entry.name.casefold()
                    if (entry.is_file()
                            and os.path.splitext(name)[1] in VIDEO_EXTENSIONS
                            and "video" in name
                            and "timeline" not in name):
                        files.append(entry.path)

    files.sort(key=lambda path: _natural_sort_key(os.path.relpath(path, folder)))
    return files


def _video_list_hash(folder, upper, size, files):
    content = "\0".join((os.path.abspath(folder), str(upper), size, *files))
    return hashlib.sha256(content.encode("utf-8", errors="surrogatepass")).hexdigest()


def _parse_prompt_list(prompt_text):
    prompt_text = "" if prompt_text is None else str(prompt_text).strip()
    if prompt_text.startswith("{") and prompt_text.endswith("}"):
        prompt_text = prompt_text[1:-1]
    return tuple(prompt.strip() for prompt in prompt_text.split("|") if prompt.strip())


_PROMPT_CYCLE_STATE = {}
_PROMPT_CYCLE_LOCK = threading.Lock()


class PromptListSelector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompts": ("STRING", {"default": "{ prompt 1 | prompt 2 | prompt 3 }", "multiline": True}),
                "mode": (["increment", "random"], {"default": "increment"}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "select_prompt"
    CATEGORY = "Very Special Nodes"

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        # Stateful selectors must run again even when their visible inputs are unchanged.
        return float("nan")

    def select_prompt(self, prompts, mode, unique_id=None):
        prompt_list = _parse_prompt_list(prompts)
        node_id = str(unique_id) if unique_id is not None else "default"
        mode = str(mode).lower()
        if mode not in ("increment", "random"):
            raise ValueError(f"Unsupported prompt selection mode: {mode}")

        with _PROMPT_CYCLE_LOCK:
            previous = _PROMPT_CYCLE_STATE.get(node_id)
            if not prompt_list:
                _PROMPT_CYCLE_STATE.pop(node_id, None)
                return ("",)

            if previous is None or previous[0] != prompt_list:
                index = 0
            elif mode == "increment":
                index = (previous[1] + 1) % len(prompt_list)
            elif len(prompt_list) == 1:
                index = 0
            else:
                index = random.randrange(len(prompt_list) - 1)
                if index >= previous[1]:
                    index += 1

            _PROMPT_CYCLE_STATE[node_id] = (prompt_list, index)
            return (prompt_list[index],)


class LoadVideoFolderSequential:
    @classmethod
    def INPUT_TYPES(cls):
        try:
            import nodes

            vhs_cls = nodes.NODE_CLASS_MAPPINGS.get("VHS_LoadVideoPath")
            vhs_inputs = vhs_cls.INPUT_TYPES()["required"] if vhs_cls else {}
        except (ImportError, AttributeError, KeyError):
            vhs_inputs = {}

        required = {
            "folder": ("STRING", {"default": ""}),
            "upper": ("BOOLEAN", {"default": False}),
            "size": (list(VIDEO_SIZES), {"default": "Large"}),
            "index": ("INT", {"default": 0, "min": 0, "step": 1, "control_after_generate": True}),
        }
        required.update({
            name: vhs_inputs.get(name, VHS_INPUT_FALLBACKS[name])
            for name in VHS_INPUT_NAMES
        })
        return {"required": required}

    RETURN_TYPES = ("IMAGE", "INT", "AUDIO", "VHS_VIDEOINFO", "STRING")
    RETURN_NAMES = ("IMAGE", "frame_count", "audio", "video_info", "video_name")
    FUNCTION = "load_video"
    CATEGORY = "Very Special Nodes"

    @classmethod
    def IS_CHANGED(cls, folder, upper, size, index, **kwargs):
        files = _video_files(folder, upper, size)
        digest = _video_list_hash(folder, upper, size, files)
        return f"{index}:{digest}"

    def load_video(self, folder, upper, size, index, **kwargs):
        import nodes

        vhs_cls = nodes.NODE_CLASS_MAPPINGS.get("VHS_LoadVideoPath")
        if vhs_cls is None:
            raise RuntimeError("ComfyUI-VideoHelperSuite must be installed")

        filenames = _video_files(folder, upper, size)
        if not filenames:
            group_type = "Upper" if upper else "normal"
            raise ValueError(f"No videos found in {folder} for {group_type}/{size}")
        if index < 0:
            raise ValueError("Index must be 0 or greater")
        if index >= len(filenames):
            raise ValueError(
                f"Index {index} is out of range, folder has {len(filenames)} videos (0-{len(filenames) - 1})"
            )

        video_path = filenames[index]
        video_name = os.path.splitext(os.path.basename(video_path))[0]

        result = getattr(vhs_cls(), vhs_cls.FUNCTION)(video=video_path, **kwargs)
        print(f"[LoadVideoFolder] {index + 1}/{len(filenames)}: {video_name}")
        return (*result, video_name)


class CountVideosInFolder:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder": ("STRING", {"default": ""}),
                "upper": ("BOOLEAN", {"default": False}),
                "size": (list(VIDEO_SIZES), {"default": "Large"}),
            }
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("count",)
    FUNCTION = "count_videos"
    CATEGORY = "Very Special Nodes"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, folder, upper, size):
        files = _video_files(folder, upper, size)
        return _video_list_hash(folder, upper, size, files)

    def count_videos(self, folder, upper, size):
        count = len(_video_files(folder, upper, size))
        return {"ui": {"text": (f"{count} videos found",)}, "result": (count,)}


class MaskDirectionalExpansion:
    """Directionally expand or shrink a mask (black & white video mask).

    Positive values expand the mask in that direction; negative values shrink it.
    The 'all' parameter adds to each direction equally.
    When 'use_all_only' is enabled, only the 'all' value is used and individual
    direction inputs are ignored.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "top": (
                    "INT",
                    {"default": 0, "min": -1000, "max": 1000, "step": 1},
                ),
                "bottom": (
                    "INT",
                    {"default": 0, "min": -1000, "max": 1000, "step": 1},
                ),
                "left": (
                    "INT",
                    {"default": 0, "min": -1000, "max": 1000, "step": 1},
                ),
                "right": (
                    "INT",
                    {"default": 0, "min": -1000, "max": 1000, "step": 1},
                ),
                "all": (
                    "INT",
                    {"default": 0, "min": -1000, "max": 1000, "step": 1},
                ),
                "use_all_only": (
                    "BOOLEAN",
                    {"default": False},
                ),
            }
        }

    RETURN_TYPES = ("MASK",)
    FUNCTION = "apply"
    CATEGORY = "Very Special Nodes"

    def apply(
        self,
        mask: torch.Tensor,
        top: int,
        bottom: int,
        left: int,
        right: int,
        all: int,
        use_all_only: bool,
    ):
        if use_all_only:
            top = bottom = left = right = all
        else:
            top += all
            bottom += all
            left += all
            right += all

        # No-op if all values are zero
        if top == 0 and bottom == 0 and left == 0 and right == 0:
            return (mask,)

        processed = []
        for frame in mask:
            arr = (frame.cpu().numpy() * 255.0).astype(np.uint8)
            arr = self._apply_directional(arr, top, bottom, left, right)
            tensor = torch.from_numpy(arr.astype(np.float32) / 255.0)
            processed.append(tensor)

        return (torch.stack(processed, dim=0),)

    @staticmethod
    def _apply_directional(
        arr: np.ndarray, top: int, bottom: int, left: int, right: int
    ) -> np.ndarray:
        """Apply directional dilation (positive) or erosion (negative) to a
        single uint8 mask frame."""

        # --- Top ---
        if top != 0:
            size = abs(top)
            kernel = np.ones((size + 1, 1), np.uint8)
            if top > 0:
                arr = cv2.dilate(arr, kernel, anchor=(0, 0))
            else:
                arr = cv2.erode(arr, kernel, anchor=(0, size))

        # --- Bottom ---
        if bottom != 0:
            size = abs(bottom)
            kernel = np.ones((size + 1, 1), np.uint8)
            if bottom > 0:
                arr = cv2.dilate(arr, kernel, anchor=(0, size))
            else:
                arr = cv2.erode(arr, kernel, anchor=(0, 0))

        # --- Left ---
        if left != 0:
            size = abs(left)
            kernel = np.ones((1, size + 1), np.uint8)
            if left > 0:
                # dilate leftward → anchor at the right of the kernel
                arr = cv2.dilate(arr, kernel, anchor=(size, 0))
            else:
                # erode from left → anchor at the left of the kernel
                arr = cv2.erode(arr, kernel, anchor=(0, 0))

        # --- Right ---
        if right != 0:
            size = abs(right)
            kernel = np.ones((1, size + 1), np.uint8)
            if right > 0:
                # dilate rightward → anchor at the left of the kernel
                arr = cv2.dilate(arr, kernel, anchor=(0, 0))
            else:
                # erode from right → anchor at the right of the kernel
                arr = cv2.erode(arr, kernel, anchor=(size, 0))

        return arr


# ComfyUI registration
NODE_CLASS_MAPPINGS = {
    "MaskDirectionalExpansion": MaskDirectionalExpansion,
    "LoadVideoFolderSequential": LoadVideoFolderSequential,
    "CountVideosInFolder": CountVideosInFolder,
    "PromptListSelector": PromptListSelector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskDirectionalExpansion": "Mask Directional Expansion",
    "LoadVideoFolderSequential": "Load Video (Folder, Sequential)",
    "CountVideosInFolder": "Count Videos in Folder",
    "PromptListSelector": "Prompt List Selector",
}
