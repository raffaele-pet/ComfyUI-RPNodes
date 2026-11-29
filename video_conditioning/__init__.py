from .save_transparent_video import RPSaveTransparentVideo
from .selective_video import RPSelectiveVideoGuides


NODE_CLASS_MAPPINGS = {
    "RPSelectiveVideoGuides": RPSelectiveVideoGuides,
    "RPSaveTransparentVideo": RPSaveTransparentVideo,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RPSelectiveVideoGuides": RPSelectiveVideoGuides.title,
    "RPSaveTransparentVideo": RPSaveTransparentVideo.title,
}
