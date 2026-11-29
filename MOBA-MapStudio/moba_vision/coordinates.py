"""Shared coordinate system for the canonical arena minimap."""

MAP_REFERENCE_WIDTH = 362
MAP_REFERENCE_HEIGHT = 355


def reference_scales(image_width: int, image_height: int) -> tuple[float, float]:
    return (
        MAP_REFERENCE_WIDTH / max(1, int(image_width)),
        MAP_REFERENCE_HEIGHT / max(1, int(image_height)),
    )
