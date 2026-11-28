"""B1K joint adapter over shared device-resident geometry."""
from mobilerua.perception.mapping.common.torch_layered_bev import TorchGeometryHeightCircles
from mobilerua.perception.mapping.layered_bev import BodyHeightCircles

class TorchBodyHeightCircles(TorchGeometryHeightCircles):
    update = BodyHeightCircles.update
