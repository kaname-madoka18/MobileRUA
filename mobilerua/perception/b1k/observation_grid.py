"""One B1K image with explicit panel-local camera and BEV coordinates."""
import numpy as np
from PIL import Image


GRID_ROLES = ('head', 'semantic_map', 'left_wrist', 'right_wrist')
GRID_LAYOUT = (('head', 'semantic_map'), ('left_wrist', 'right_wrist'))
GRID_IMAGE_ROLE = 'observation_grid'


def compose_observation(images):
    """Keep the largest source at native resolution; fit other panels without cropping."""
    sources = {role: Image.fromarray(np.asarray(images[role], dtype=np.uint8)).convert('RGB') for role in GRID_ROLES}
    side = max(max(image.size) for image in sources.values())
    canvas = Image.new('RGB', (2 * side, 2 * side), (0, 0, 0))
    panels = {}
    for index, role in enumerate(GRID_ROLES):
        source = sources[role]
        scale = min(side / source.width, side / source.height)
        width, height = round(source.width * scale), round(source.height * scale)
        image = source if (width, height) == source.size else source.resize((width, height), Image.Resampling.LANCZOS)
        x = (index % 2) * side + (side - width) // 2
        y = (index // 2) * side + (side - height) // 2
        canvas.paste(image, (x, y))
        panels[role] = dict(origin_xy=[x, y], size_wh=[width, height],
                            source_size_wh=list(source.size), scale_xy=[width/source.width, height/source.height])
    layout = dict(schema='b1k_2x2_v1', size_wh=list(canvas.size), rows=[list(row) for row in GRID_LAYOUT],
                  panels=panels, tool_coordinates='original panel-local pixels; subtract origin_xy, then divide by scale_xy')
    return np.asarray(canvas).copy(), layout
