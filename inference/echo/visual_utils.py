import io
import os
import torch
from PIL import Image
from qwen_vl_utils import fetch_image, fetch_video
from transformers import Qwen2VLImageProcessor


# PAD = "<|endoftext|>"

PAD_IMG = "<|image_pad|>"
PAD_VID = "<|video_pad|>"
WAIT = "<|text_wait|>"
# TEXT_BGN = "<|text_start|>"
# TEXT_END = "<|text_end|>"
IMG_START = "<|vision_start|>"
IMG_END = "<|vision_end|>"
VID_START = "<|vision_start|>"
VID_END = "<|vision_end|>"


def fetch_visual_by_item(item, res_root_path=None):
    if item is None:
        return None, None

    if item["type"] == "image":
        inpt = {
            "type": "image",
            "image": (
                item["data"]
                if item["format"] != "bytes"
                else Image.open(io.BytesIO(item["data"]["bytes"]))
            ),
            "max_pixels": 360 * 420,  # 151200
            "min_pixels": 3136,
        }
        if (
            item["format"] == "path"
            and isinstance(res_root_path, str)
            and res_root_path
        ):
            inpt["image"] = os.path.join(res_root_path, inpt["image"])
        return fetch_image(inpt), None

    elif item["type"] == "video":
        inpt = {
            "type": "video",
            "video": item["data"],
            "max_pixels": 360 * 420,  # 151200
            "fps": 2.0,
        }
        if (
            item["format"] == "path"
            and isinstance(res_root_path, str)
            and res_root_path
        ):
            inpt["video"] = os.path.join(res_root_path, inpt["video"])
        return None, fetch_video(inpt)

    return None, None


class EchoVProcessor:
    def __init__(self, args, text_tokenizer):
        self.args = args
        self.text_tokenizer = text_tokenizer
        self.PAD_IMG_ID = self.text_tokenizer.convert_tokens_to_ids(PAD_IMG)
        self.PAD_VID_ID = self.text_tokenizer.convert_tokens_to_ids(PAD_VID)
        self.IMG_START_ID = self.text_tokenizer.convert_tokens_to_ids(IMG_START)
        self.IMG_END_ID = self.text_tokenizer.convert_tokens_to_ids(IMG_END)
        self.VID_START_ID = self.text_tokenizer.convert_tokens_to_ids(VID_START)
        self.VID_END_ID = self.text_tokenizer.convert_tokens_to_ids(VID_END)
        self.WAIT_ID = self.text_tokenizer.convert_tokens_to_ids(WAIT)
        assert self.PAD_IMG_ID is not None, "PAD_IMG_ID should not be None!"
        assert self.PAD_VID_ID is not None, "PAD_VID_ID should not be None!"
        assert self.IMG_START_ID is not None, "IMG_START_ID should not be None!"
        assert self.IMG_END_ID is not None, "IMG_END_ID should not be None!"
        assert self.VID_START_ID is not None, "VID_START_ID should not be None!"
        assert self.VID_END_ID is not None, "VID_END_ID should not be None!"
        assert self.WAIT_ID is not None, "WAIT_ID should not be None!"
        self.visual_processor = Qwen2VLImageProcessor(
            image_mean=[0.48145466, 0.4578275, 0.40821073],
            image_std=[0.26862954, 0.26130258, 0.27577711],
            min_pixels=3136,
            max_pixels=360 * 420,  # 151200
            patch_size=14,
            temporal_patch_size=2,
            merge_size=2,
        )

    def __call__(self, visual_data, return_pt=True, dtype="float32"):
        """
        Args:
            visual_data (dict): A dictionary containing the prompt data. The dictionary should have the following structure:
            {
                "type": "image/video",
                "format": "path",
                "data": "path/to/visual/file"
            }
        """
        if return_pt:
            assert (
                dtype is not None
            ), "set dtype with torch.dtype when return_pt is True"
            assert dtype in ["bfloat16", "float16", "float32"]
            try:
                dtype = getattr(torch, dtype)
            except AttributeError:
                raise ValueError(f"Invalid dtype string: {dtype}")

        image, video = fetch_visual_by_item(visual_data)
        visual_type = visual_data["type"]
        image_inputs, videos_inputs = None, None
        if visual_type == "image":
            image_inputs = (
                self.visual_processor(images=image, videos=None)
                if image is not None
                else {}
            )
        elif visual_type == "video":
            videos_inputs = (
                self.visual_processor(images=None, videos=video)
                if video is not None
                else {}
            )
        else:
            raise ValueError("The visual type should be either 'image' or 'video'")
        # print(image_inputs)
        if visual_type == "image":
            num_visual_tokens = image_inputs["image_grid_thw"].prod() // (
                self.visual_processor.merge_size**2
            )
            visual_pad_token_id = self.PAD_IMG_ID
            vis_start_id, vis_end_id = self.IMG_START_ID, self.IMG_END_ID
        elif visual_type == "video":
            num_visual_tokens = videos_inputs["video_grid_thw"].prod() // (
                self.visual_processor.merge_size**2
            )
            visual_pad_token_id = self.PAD_VID_ID
            vis_start_id, vis_end_id = self.VID_START_ID, self.VID_END_ID

        final_text_ids = (
            [vis_start_id] + [visual_pad_token_id] * num_visual_tokens + [vis_end_id]
        )

        if return_pt:
            final_text_ids = torch.tensor(final_text_ids).unsqueeze(0)
        result = {
            "input_ids": final_text_ids,  # list with shape: (batch_size, total_len)
        }

        if image_inputs is not None:
            if return_pt:
                image_inputs["pixel_values"] = (
                    torch.tensor(image_inputs["pixel_values"]).to(dtype).unsqueeze(0)
                )
                image_inputs["image_grid_thw"] = torch.tensor(
                    image_inputs["image_grid_thw"]
                )
            else:
                image_inputs["pixel_values"] = image_inputs["pixel_values"].tolist()
                image_inputs["image_grid_thw"] = image_inputs["image_grid_thw"].tolist()
            image_inputs["pixel_values_images"] = image_inputs.pop("pixel_values")
            result.update(image_inputs)
        else:
            if return_pt:
                videos_inputs["pixel_values_videos"] = (
                    torch.tensor(videos_inputs["pixel_values_videos"])
                    .to(dtype)
                    .unsqueeze(0)
                )
                videos_inputs["video_grid_thw"] = torch.tensor(
                    videos_inputs["video_grid_thw"]
                )
            else:
                videos_inputs["pixel_values_videos"] = videos_inputs[
                    "pixel_values_videos"
                ].tolist()
                videos_inputs["video_grid_thw"] = videos_inputs[
                    "video_grid_thw"
                ].tolist()
            result.update(videos_inputs)

        return result
