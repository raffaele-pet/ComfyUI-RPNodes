import asyncio
import gc
import logging

import torch
from comfy import model_management as mm
from comfy_api.latest import io
from server import PromptServer


log = logging.getLogger(__name__)


def _free_vram_mib(device):
    if device.type == "cuda":
        try:
            return torch.cuda.mem_get_info(device)[0] // (1024 * 1024)
        except RuntimeError as error:
            log.warning("RP GPU Cleanup could not read VRAM on %s: %s", device, error)
    return None


def _after_prompt(_task):
    try:
        queue = PromptServer.instance.prompt_queue
        running, _ = queue.get_current_queue_volatile()
        if running:
            # Another prompt still owns the GPU. The worker consumes this flag
            # when idle. Setting free_memory as well would reset the node cache.
            queue.set_flag("unload_models", True)
            log.info("RP GPU Cleanup deferred until the worker is idle.")
            return

        device = mm.get_torch_device()
        mm.synchronize()
        before = _free_vram_mib(device)
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
        after = _free_vram_mib(device)
        if before is not None and after is not None:
            log.info("RP GPU Cleanup | %s free VRAM %d -> %d MiB (%+d MiB)",
                     device, before, after, after - before)
        else:
            log.info("RP GPU Cleanup finished on %s.", device)
    except Exception:
        log.exception("RP GPU Cleanup failed after execution.")


class RPGPUCleanup(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPGPUCleanup",
            display_name="RP GPU Cleanup",
            category="RP/workflow_utilities",
            description=(
                "Place once without wires. Unload models and release unused GPU memory "
                "after the whole workflow. Keep node results and previews. "
                "See the console for free VRAM before and after cleanup."
            ),
            is_output_node=True,
            inputs=[io.Boolean.Input("enabled", default=True, socketless=True,
                                     label_on="After workflow", label_off="Off")],
        )

    @classmethod
    def fingerprint_inputs(cls, enabled):
        # Only this output must run again when the rest of the graph is cached.
        return float("nan")

    @classmethod
    def execute(cls, enabled):
        if enabled:
            # Keep execute synchronous. ComfyUI runs synchronous nodes in the
            # prompt task, but gives async nodes a separate, shorter-lived task.
            task = asyncio.current_task()
            task.remove_done_callback(_after_prompt)
            task.add_done_callback(_after_prompt)
        return io.NodeOutput()
